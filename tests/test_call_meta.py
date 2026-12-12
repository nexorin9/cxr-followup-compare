"""M7 调用元数据落库与敏感信息脱敏（调用元数据 × 凭据/身份不外泄）。

本文件回答两个问题，各用**多条路径**验证，而不是只跑成功这一条：

1. **元数据行数与调用次数一致**——一次 ``describe_findings`` 恰好一行，
   无论成功、结构化拒收、5xx 重试、超时，还是 401 不重试。行数用服务端
   记录的出站次数交叉验证：``sum(attempts) == len(stub.received)``。
2. **全库与日志正则扫描无明文**——把 SQLite 文件与网关日志流按正则扫一遍，
   找不到 api_key 明文，也找不到 PatientID / PatientName / EMPI 记号；
   端点只落主机名，异常与重试文本走同一条脱敏通道。

端点是本机 HTTP 替身（测试数据层）；出站路径、请求头与报文体与真实部署一致。
"""

from __future__ import annotations

import logging
import re

import pytest

from cxrc.gateway import (
    ERROR_AUTH,
    ERROR_HTTP,
    ERROR_SCHEMA,
    ERROR_TIMEOUT,
    ModelGateway,
    endpoint_host_of,
    mask_secret,
    scrub_text,
)
from cxrc.state.db import ItemStore

from model_stub import STUB_TOKEN, ModelStub

NOW_B64 = "bm93LWZyYW1l"  # 占位图像字节，非真实影像
PRIOR_B64 = "cHJpb3ItZnJhbWU"

#: 扫库与扫日志用的正则：凭据原文、鉴权头、令牌、患者身份四类记号。
SECRET_PATTERNS = {
    "api_key_plaintext": re.compile(re.escape(STUB_TOKEN)),
    "authorization_header": re.compile(r"(?i)\bauthorization\s*[:=]\s*(?!\*\*\*|\[)[^\s]+"),
    "bearer_token": re.compile(r"(?i)\bbearer\s+(?!\*\*\*|\[)\S+"),
    "patient_id": re.compile(r"(?i)\bpatient_?id\b"),
    "patient_name": re.compile(r"(?i)\bpatient_?name\b"),
    "empi": re.compile(r"(?i)\b(?:DEMO-)?EMPI-\d{3,}\b"),
}


def _gateway(base_url: str, **kwargs) -> ModelGateway:
    kwargs.setdefault("sleep", lambda _seconds: None)  # 退避不真的睡
    kwargs.setdefault("backoff_base", 0.0)
    kwargs.setdefault("backoff_min", 0.0)
    kwargs.setdefault("backoff_max", 0.0)
    return ModelGateway(base_url, STUB_TOKEN, "stub-model", **kwargs)


def _describe(gateway: ModelGateway, *, item_id: str, idempotency_key: str):
    return gateway.describe_findings(
        now_image_b64=NOW_B64,
        prior_image_b64=PRIOR_B64,
        accession_no="EX-SAMPLE-0001",
        item_id=item_id,
        idempotency_key=idempotency_key,
    )


def _scan(text: str, label: str) -> list[str]:
    """按 :data:`SECRET_PATTERNS` 扫一段文本，返回命中说明列表。"""
    hits = [f"{label}:{name}" for name, pattern in SECRET_PATTERNS.items() if pattern.search(text)]
    return hits


def _host_only(host: str) -> bool:
    """端点落库形态断言：只有主机:端口，没有路径、查询串与内嵌凭据。"""
    return bool(host) and not set(host) & set("/?@")


# ---------------------------------------------------------------------------
# 1. 元数据行数 == 调用次数（成功 / 结构化拒收 / 5xx 重试 / 超时 / 401）
# ---------------------------------------------------------------------------


def test_metadata_rows_match_call_count_across_five_paths(tmp_db, caplog) -> None:
    """五条路径各调用一次：库里恰好五行，且出站次数等于 attempts 之和。"""
    cases = [
        ("ok", ModelStub, {}, "ok", 1),
        ("schema", ModelStub, {"mode": "missing"}, "error", 3),
        ("http_503", ModelStub, {"mode": "http_503"}, "error", 3),
        ("timeout", ModelStub, {"mode": "ok", "delay_seconds": 0.6}, "error", 3),
        ("auth", ModelStub, {"token": "wrong-key-on-purpose"}, "error", 1),
    ]
    expected_kind = {
        "ok": "",
        "schema": ERROR_SCHEMA,
        "http_503": ERROR_HTTP,
        "timeout": ERROR_TIMEOUT,
        "auth": ERROR_AUTH,
    }

    with caplog.at_level(logging.DEBUG, logger="cxrc.gateway.model"):
        with ItemStore(tmp_db) as store:
            for label, stub_cls, kwargs, expected_status, expected_attempts in cases:
                with stub_cls(**kwargs) as stub:
                    with _gateway(stub.base_url, timeout=0.25, store=store) as gateway:
                        result = _describe(gateway, item_id=f"item-{label}", idempotency_key=f"idem-{label}")
                outbound = len(stub.received)

                assert result.meta.status == expected_status, label
                assert result.meta.error_kind == expected_kind[label], label
                assert result.meta.attempts == expected_attempts, label
                # 出站次数由服务端记录：成功 1 次、可重试 3 次、401 只敲 1 次
                assert outbound == expected_attempts, label

            rows = store.list_model_calls()
            assert store.count_model_calls() == len(cases) == 5

    # 行数 == 调用次数（一次调用一行，重试不额外分行）
    assert len(rows) == 5
    assert [r["item_id"] for r in rows] == [f"item-{c[0]}" for c in cases]
    assert [r["status"] for r in rows] == [c[3] for c in cases]
    assert [r["attempts"] for r in rows] == [c[4] for c in cases]
    assert sum(r["attempts"] for r in rows) == 11  # 1+3+3+3+1
    assert all(r["duration_ms"] > 0.0 for r in rows)
    assert all(r["created_at"] for r in rows)
    assert len({r["call_id"] for r in rows}) == 5  # call_id 唯一，重放不撞行
    assert not _scan(str(rows), "rows")


def test_retry_exhausted_still_records_one_row_with_full_metadata(tmp_db) -> None:
    """重试耗尽也只留一行，但 usage/端点/幂等键都填满，失败不静默。"""
    with ItemStore(tmp_db) as store:
        with ModelStub(mode="http_503") as stub:
            with _gateway(stub.base_url, store=store) as gateway:
                result = _describe(gateway, item_id="item-503", idempotency_key="idem-503")
        assert len(stub.received) == 3
        assert store.count_model_calls() == 1

    row = store.list_model_calls(item_id="item-503")[0]
    meta = result.meta
    assert row["status"] == "error" and row["error_kind"] == ERROR_HTTP
    assert row["attempts"] == 3
    assert row["idempotency_key"] == "idem-503"
    assert row["endpoint_host"] == meta.endpoint_host
    assert _host_only(row["endpoint_host"])
    assert row["model_name"] == "stub-model" and row["protocol"] == "openai-compatible"
    assert row["prompt_tokens"] == row["completion_tokens"] == row["total_tokens"] == 0
    assert row["api_key_masked"] == mask_secret(STUB_TOKEN)


# ---------------------------------------------------------------------------
# 2. 落库前的闸：凭据明文键 / 患者身份键直接拒收
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_key",
    ["api_key", "access_token", "authorization", "patient_id", "patientname", "empi"],
)
def test_record_model_call_rejects_forbidden_keys(tmp_db, bad_key) -> None:
    with ItemStore(tmp_db) as store:
        payload = {
            "call_id": "call-bad",
            "item_id": "item-bad",
            "status": "ok",
            "created_at": "2026-01-01T09:00:00+00:00",
            bad_key: STUB_TOKEN,
        }
        with pytest.raises(ValueError, match="禁止字段"):
            store.record_model_call(payload)
        assert store.count_model_calls() == 0


# ---------------------------------------------------------------------------
# 3. 脱敏：掩码前缀、主机名、异常与重试文本
# ---------------------------------------------------------------------------


def test_endpoint_host_strips_path_query_and_embedded_credentials() -> None:
    assert endpoint_host_of("https://model.example.cn/v1?api_key=abc") == "model.example.cn"
    assert endpoint_host_of("http://127.0.0.1:8931") == "127.0.0.1:8931"
    assert endpoint_host_of("https://user:s3cr3t@model.example.cn/v1/chat/completions") == (
        "model.example.cn"
    )
    assert endpoint_host_of("") == ""


def test_scrub_text_masks_credentials_headers_identity_and_url_path() -> None:
    raw = (
        f"连接失败 Authorization: Bearer {STUB_TOKEN} "
        f"patient_id=DEMO-EMPI-0001 "
        "https://user:pw@model.example.cn/v1/chat/completions?access_token=abc123 "
        f"api_key={STUB_TOKEN}"
    )
    scrubbed = scrub_text(raw, secrets=[STUB_TOKEN])
    assert not _scan(scrubbed, "scrubbed")
    assert "model.example.cn" in scrubbed  # 主机名保留
    assert "/v1/chat/completions" not in scrubbed  # 路径与查询串裁掉


def test_error_text_and_retry_logs_are_masked(tmp_db, caplog) -> None:
    """异常/重试路径的 error 文本与日志都过脱敏：不含凭据原文与身份记号。"""
    with caplog.at_level(logging.DEBUG, logger="cxrc.gateway.model"):
        with ItemStore(tmp_db) as store:
            with ModelStub(mode="http_503") as stub:
                with _gateway(stub.base_url, store=store) as gateway:
                    result = _describe(gateway, item_id="item-log", idempotency_key="idem-log")
            rows = store.list_model_calls()

    assert result.error and not _scan(result.error, "error")
    log_text = caplog.text
    assert log_text.strip(), "网关应当留下调用与重试日志"
    assert not _scan(log_text, "log")
    assert mask_secret(STUB_TOKEN) in log_text  # 日志里只有掩码
    assert not _scan(str(rows), "rows")


# ---------------------------------------------------------------------------
# 4. 全库与日志文件正则扫描
# ---------------------------------------------------------------------------


def test_full_db_and_log_sweep_has_no_plaintext_secret(tmp_path) -> None:
    """跑满五条路径后，把整个 SQLite 文件与日志文件按正则扫一遍。"""
    db_path = str(tmp_path / "sweep.db")
    log_path = tmp_path / "gateway.log"
    handler = logging.FileHandler(log_path, encoding="utf-8")
    logger = logging.getLogger("cxrc.gateway.model")
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        with ItemStore(db_path) as store:
            with ModelStub() as stub:
                with _gateway(stub.base_url, store=store) as gateway:
                    _describe(gateway, item_id="item-ok", idempotency_key="idem-ok")
            with ModelStub(mode="http_503") as stub:
                with _gateway(stub.base_url, store=store) as gateway:
                    _describe(gateway, item_id="item-503", idempotency_key="idem-503")
            with ModelStub(token="wrong-key-on-purpose") as stub:
                with _gateway(stub.base_url, store=store) as gateway:
                    _describe(gateway, item_id="item-401", idempotency_key="idem-401")
            store.assert_no_patient_identity()
            rows = store.list_model_calls()
    finally:
        logger.removeHandler(handler)
        handler.close()

    assert len(rows) == 3
    # 整库文件逐字节扫
    db_bytes = open(db_path, "rb").read()
    assert not _scan(db_bytes.decode("utf-8", errors="ignore"), "db")
    assert b"model_call_audit" in db_bytes  # 确认扫的是有数据的库
    # 端点只留主机名
    assert all("/" not in r["endpoint_host"] for r in rows)
    # 日志文件逐行扫
    log_text = log_path.read_text(encoding="utf-8")
    assert log_text.strip() and not _scan(log_text, "logfile")