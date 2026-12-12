"""M7 单一 OpenAI-compatible ModelGateway 契约测试。

覆盖四件必须成立的事：

1. **正常结构化响应通过**——18 类概率原样解析回来，usage 三项进元数据；
2. **超时 / 不可达 / 结构化校验失败**都走有界重试（总尝试 3 次，
   ``stop_after_attempt`` 语义），最终**退回确定性结论**：条目状态停在
   「待医师确认」、不得写回、且**有审计记录**；
3. **凭据位问题不重试**——401 恰好 1 次出站，不拿错误凭据反复敲门；
4. **不泄漏**——审计表与元数据里没有 api_key 明文、没有患者身份列。

端点是本机 HTTP 替身（测试数据层）；产品代码走的是与真实部署完全相同的
出站路径、请求头与报文体。出站次数一律由服务端记录，不是客户端自报。
"""

from __future__ import annotations

import json

import httpx
import numpy as np

from cxrc.compare.delta import FINDING_KEYS, STATUS_PENDING_CONFIRMATION, build_item
from cxrc.compare.indeterminate import (
    VERDICT_INDETERMINATE,
    IndeterminateReason,
    evaluate_verdict,
)
from cxrc.dicomweb.wado import Window
from cxrc.gateway import (
    ERROR_AUTH,
    ERROR_HTTP,
    ERROR_SCHEMA,
    ERROR_TIMEOUT,
    ERROR_UNREACHABLE,
    ModelGateway,
    build_messages,
    mask_secret,
)
from cxrc.state.db import ItemStore

from model_stub import SAMPLE_PROBABILITIES, STUB_TOKEN, ModelStub

STUDY_UID = "1.2.826.0.1.3680043.10.100.1.20260101"
NOW_B64 = "bm93LWZyYW1l"  # 占位图像字节，非真实影像
PRIOR_B64 = "cHJpb3ItZnJhbWU"


def _gateway(base_url: str, **kwargs) -> ModelGateway:
    kwargs.setdefault("sleep", lambda _seconds: None)  # 退避不真的睡
    kwargs.setdefault("backoff_base", 0.0)
    kwargs.setdefault("backoff_min", 0.0)
    kwargs.setdefault("backoff_max", 0.0)
    return ModelGateway(base_url, STUB_TOKEN, "stub-model", **kwargs)


def _describe(gateway: ModelGateway, **kwargs):
    kwargs.setdefault("now_image_b64", NOW_B64)
    kwargs.setdefault("prior_image_b64", PRIOR_B64)
    kwargs.setdefault("accession_no", "EX-SAMPLE-0001")
    kwargs.setdefault("item_id", "item-sample-0001")
    kwargs.setdefault("idempotency_key", "idem-sample-0001")
    return gateway.describe_findings(**kwargs)


def _item() -> object:
    """构造一条确定性差异条目（走真实的 build_item，不手搓字段）。"""
    prior = np.full((64, 64), 30, dtype=np.uint16)
    now = prior.copy()
    now[20:40, 20:40] = 90
    return build_item(
        accession_no="EX-SAMPLE-0001",
        now_study_uid=STUDY_UID,
        now_series_uid=f"{STUDY_UID}.1",
        now_sop_uid=f"{STUDY_UID}.1.1",
        prior_study_uid=f"{STUDY_UID}.0",
        prior_series_uid=f"{STUDY_UID}.0",
        prior_sop_uid=f"{STUDY_UID}.0.1",
        window=Window(center=40.0, width=400.0),
        pixels_now=now,
        pixels_prior=prior,
        near_threshold=0.05,
        detection_threshold=0.20,
        created_at="2026-01-01T09:00:00+08:00",
    )


# ---------------------------------------------------------------------------
# 1. 正常结构化响应
# ---------------------------------------------------------------------------


def test_structured_response_parses_18_findings_and_usage() -> None:
    with ModelStub() as stub:
        with _gateway(stub.base_url, max_attempts=3) as gateway:
            result = _describe(gateway)

    assert result.ok is True
    assert result.error == ""
    assert tuple(result.probabilities) == FINDING_KEYS
    assert result.probabilities == SAMPLE_PROBABILITIES
    assert "右下肺纹理" in result.description

    meta = result.meta
    assert meta.status == "ok" and meta.error_kind == ""
    assert meta.attempts == 1  # 成功不重试
    assert (meta.prompt_tokens, meta.completion_tokens, meta.total_tokens) == (812, 143, 955)
    assert meta.duration_ms > 0.0 and meta.created_at
    assert meta.endpoint_host == stub.base_url.split("//", 1)[1]
    assert meta.protocol == "openai-compatible"
    assert len(stub.received) == 1  # 服务端实收次数


def test_request_carries_two_images_and_structured_response_format() -> None:
    with ModelStub() as stub:
        with _gateway(stub.base_url) as gateway:
            _describe(gateway, prior_conclusion="历史侧已入库结论样例")

    sent = stub.last_request()
    assert sent["authorized"] is True  # 凭据走 Authorization 头
    body = json.loads(sent["body"])
    assert body["model"] == "stub-model"
    assert body["response_format"] == {"type": "json_object"}
    assert body["temperature"] == 0.0

    parts = body["messages"][1]["content"]
    images = [p for p in parts if p["type"] == "image_url"]
    assert len(images) == 2
    assert images[0]["image_url"]["url"] == f"data:image/jpeg;base64,{NOW_B64}"
    assert images[1]["image_url"]["url"] == f"data:image/jpeg;base64,{PRIOR_B64}"
    assert "历史侧已入库结论样例" in json.dumps(body, ensure_ascii=False)

    # 请求体里没有任何患者身份键（PatientID / EMPI）
    text = sent["body"].decode("utf-8")
    for forbidden in ("patientid", "patient_id", "patientname", "empi"):
        assert forbidden not in text.lower()


def test_build_messages_requires_both_frames() -> None:
    messages = build_messages(now_image_b64=NOW_B64, prior_image_b64=PRIOR_B64)
    assert messages[0]["role"] == "system"
    # 18 类征象键逐个点名，防止模型漏项后靠默认值蒙混过关
    for key in FINDING_KEYS:
        assert key in messages[0]["content"]
    assert len([p for p in messages[1]["content"] if p["type"] == "image_url"]) == 2


# ---------------------------------------------------------------------------
# 2. 有界重试 + 指数退避
# ---------------------------------------------------------------------------


def test_backoff_is_exponential_and_bounded() -> None:
    """退避递增且封顶；第三次失败后不再等（有界）。"""
    slept: list[float] = []
    with ModelStub(mode="http_503") as stub:
        with _gateway(
            stub.base_url,
            max_attempts=3,
            sleep=slept.append,
            backoff_base=8.0,
            backoff_min=4.0,
            backoff_max=10.0,
        ) as gateway:
            result = _describe(gateway)

    assert result.ok is False
    assert result.meta.error_kind == ERROR_HTTP
    assert result.meta.attempts == 3
    assert len(stub.received) == 3  # 有界重试，不是无限重试
    # 第 n 次失败后等 min(max, max(min, base * 2**(n-1)))：8.0 → 16 封顶到 10.0
    assert slept == [8.0, 10.0]


def test_backoff_floor_matches_reference_min_wait() -> None:
    """默认档（base=1, min=4）下前两次都压在最小等待 4 秒上，与参考实现同形。"""
    slept: list[float] = []
    with ModelStub(mode="http_503") as stub:
        with _gateway(
            stub.base_url,
            max_attempts=3,
            sleep=slept.append,
            backoff_base=1.0,
            backoff_min=4.0,
            backoff_max=10.0,
        ) as gateway:
            _describe(gateway)
    assert slept == [4.0, 4.0]


def test_unreachable_endpoint_is_retried_then_fails() -> None:
    """传输层连不上（连接被拒 / DNS 失败）→ 归为 unreachable 并有界重试。

    这里用注入的 ``client`` 缝抛真的 ``httpx.ConnectError``：本机出网被代理
    接管，向已关闭端口发请求会变成 ReadTimeout（那是另一个分支，已由
    ``test_timeout_is_classified_and_retried`` 覆盖），拿不到稳定的拒连。
    分类与重试走的是产品代码里同一条 ``_attempt`` 路径。
    """

    class _RefusingClient:
        def __init__(self) -> None:
            self.calls = 0

        def post(self, path, json=None):  # noqa: A002 - 与 httpx 签名一致
            self.calls += 1
            raise httpx.ConnectError("Connection refused")

    client = _RefusingClient()
    with _gateway("http://127.0.0.1:1/v1", max_attempts=3, client=client) as gateway:
        result = _describe(gateway)

    assert result.ok is False
    assert result.meta.error_kind == ERROR_UNREACHABLE
    assert result.meta.attempts == 3
    assert client.calls == 3  # 有界：不多敲一次
    assert result.probabilities == {} and result.description == ""


def test_timeout_is_classified_and_retried() -> None:
    """推迟响应到超时之后：触发真的 httpx.ReadTimeout，不是 mock 异常。"""
    with ModelStub(delay_seconds=0.6) as stub:
        with _gateway(stub.base_url, max_attempts=2, timeout=0.15) as gateway:
            result = _describe(gateway)

    assert result.ok is False
    assert result.meta.error_kind == ERROR_TIMEOUT
    assert result.meta.attempts == 2
    assert len(stub.received) == 2


def test_schema_invalid_response_is_rejected_not_patched() -> None:
    """锚点缺 3 类征象：整体拒收，绝不静默补齐或截断。"""
    with ModelStub(mode="missing") as stub:
        with _gateway(stub.base_url, max_attempts=2) as gateway:
            result = _describe(gateway)

    assert result.ok is False
    assert result.meta.error_kind == ERROR_SCHEMA
    assert result.probabilities == {}
    assert "锚点不完整" in result.error
    assert len(stub.received) == 2  # 结构化校验失败属可重试


def test_auth_error_is_not_retried() -> None:
    """凭据位问题不重试：恰好一次出站，不拿错误凭据反复敲门。"""
    with ModelStub(token="another-key") as stub:
        with _gateway(stub.base_url, max_attempts=3) as gateway:
            result = _describe(gateway)

    assert result.ok is False
    assert result.meta.error_kind == ERROR_AUTH
    assert result.meta.attempts == 1
    assert len(stub.received) == 1


def test_auth_failure_does_not_poison_success() -> None:
    """401 之后条目仍留在待确认，换回正确凭据位可再次成功（凭据来自环境变量）。"""
    with ModelStub(token="another-key") as stub:
        with _gateway(stub.base_url) as gateway:
            denied = _describe(gateway)
    assert denied.ok is False

    with ModelStub() as stub:
        with _gateway(stub.base_url) as gateway:
            retried = _describe(gateway)
    assert retried.ok is True


# ---------------------------------------------------------------------------
# 3. 降级：退回确定性结论，状态停在待确认，且有审计
# ---------------------------------------------------------------------------


def test_failure_degrades_to_deterministic_conclusion_without_advancing_state(
    tmp_db,
) -> None:
    """结构化校验失败 → 判定「无法判定」+ 状态停在待确认 + 审计留痕。"""
    item = _item()
    with ItemStore(tmp_db) as store:
        store.insert_item(item)

        with ModelStub(mode="missing") as stub:
            with _gateway(stub.base_url, max_attempts=3, store=store) as gateway:
                result = _describe(gateway, item_id=item.item_id)

        assert result.ok is False

        # 调用方把失败接进判定：退回确定性结论，模型描述不参与
        outcome = evaluate_verdict(
            now_probabilities=result.probabilities or None,
            prior_probabilities=result.probabilities or None,
            prior_conclusion="",
            model_ok=False,
            model_error=result.meta.error_kind,
            model_description=result.description,
            deterministic_verdict="明显变化",
            deterministic_summary="像素路径检测到右下肺区显著增密。",
        )
        assert outcome.verdict == VERDICT_INDETERMINATE
        assert outcome.status == STATUS_PENDING_CONFIRMATION
        assert outcome.writeback_allowed is False
        assert outcome.requires_manual_write is True
        assert any(
            t.reason is IndeterminateReason.MODEL_UNAVAILABLE for t in outcome.triggers
        )
        assert outcome.deterministic_summary == "像素路径检测到右下肺区显著增密。"

        # 网关自身不改状态：条目仍是待确认，且没有任何状态跃迁日志
        row = store.get(item.item_id)
        assert row is not None
        assert row["status"] == STATUS_PENDING_CONFIRMATION
        assert store.count_transitions(item.item_id) == 0
        assert store.count_writebacks() == 0

        # 审计记录在场（成功与失败都记）
        calls = store.list_model_calls(item_id=item.item_id)
        assert len(calls) == 1
        audit = calls[0]
        assert audit["status"] == "error"
        assert audit["error_kind"] == ERROR_SCHEMA
        assert audit["attempts"] == 3
        assert audit["model_name"] == "stub-model"
        assert audit["protocol"] == "openai-compatible"


def test_success_also_leaves_audit_row(tmp_db) -> None:
    item = _item()
    with ItemStore(tmp_db) as store:
        store.insert_item(item)
        with ModelStub() as stub:
            with _gateway(stub.base_url, store=store) as gateway:
                result = _describe(gateway, item_id=item.item_id)

        assert result.ok is True
        assert store.count_model_calls() == 1
        audit = store.list_model_calls(item_id=item.item_id)[0]
        assert audit["status"] == "ok"
        assert audit["total_tokens"] == 955
        assert audit["duration_ms"] > 0.0


# ---------------------------------------------------------------------------
# 4. 不泄漏：凭据明文与患者身份
# ---------------------------------------------------------------------------


def test_audit_columns_hold_no_plaintext_key_and_no_identity() -> None:
    with ItemStore(tmp_path_db := ":memory:") as store:
        assert tmp_path_db == ":memory:"
        columns = {c.lower() for c in store.column_names("model_call_audit")}
        assert "api_key_masked" in columns
        assert "api_key" not in columns and "token" not in columns
        assert not columns & {"patientid", "patient_id", "empi", "patientname"}
        store.assert_no_patient_identity()  # 逐表扫，患者身份列一律不允许


def test_metadata_keeps_only_masked_credential_prefix(tmp_db) -> None:
    """元数据只留掩码前缀：明文既不进元数据，也不进数据库行。"""
    with ItemStore(tmp_db) as store:
        with ModelStub() as stub:
            with _gateway(stub.base_url, store=store) as gateway:
                result = _describe(gateway)

        masked = result.meta.api_key_masked
        assert masked == mask_secret(STUB_TOKEN)
        assert masked.startswith("stub")
        assert STUB_TOKEN not in masked
        assert "not-echoed" not in masked

        row = store.list_model_calls()[0]
        assert row["api_key_masked"] == masked
        assert STUB_TOKEN not in json.dumps(dict(row), ensure_ascii=False)
        # 端点只留主机名，不留路径
        assert "/" not in row["endpoint_host"]