"""M3 降级路径测试：模型不可达 / 超时 / 结构化校验失败。

覆盖三件事，与任务 steps 一一对应：

1. **失败信号 → 降级触发器**：网关返回的六类失败分类各自映射到一句中文原因，
   并触发「模型不可达或结构化校验失败」（④），**不误报**成「缺历史锚点」（⑤）。
2. **降级实现**：条目退回确定性工具结论并附「待人工补写」标记，原有结论
   不被覆盖；成功结果与空结论都被合同异常挡在降级之外。
3. **不自行推进**：全链路（网关 → 判定 → ItemStore）跑完后条目状态仍为
   「待医师确认」、零状态迁移、零写回记录，且**没有任何 STOW-RS 出站调用**。

模型端点是本机 HTTP 替身（``tests/model_stub.py``，测试数据层）：产品代码走
的是与真实部署完全相同的出站路径、请求头与报文体，本替身只是换端点。
出站次数由替身服务端 / 出站计数器记录，不是客户端自报。
"""

from __future__ import annotations

import httpx
import numpy as np
import pytest

from cxrc.compare.delta import (
    STATUS_PENDING_CONFIRMATION,
    VERDICT_INDETERMINATE,
    build_item,
)
from cxrc.compare.indeterminate import IndeterminateReason
from cxrc.dicomweb.stow import StowClient
from cxrc.dicomweb.wado import Window
from cxrc.gateway import (
    ERROR_PROTOCOL,
    ERROR_SCHEMA,
    ERROR_TIMEOUT,
    ERROR_UNREACHABLE,
    KIND_LABELS,
    MANUAL_WRITE_FLAG,
    DegradeContractError,
    ModelGateway,
    degrade_reason_text,
    verdict_from_model_result,
)
from cxrc.gateway.model import (
    ERROR_AUTH,
    ERROR_HTTP,
)
from cxrc.sr.tid1500 import encode_measurement_report
from cxrc.state.db import ItemStore

from model_stub import STUB_TOKEN, ModelStub

STUDY_UID = "1.2.826.0.1.3680043.10.100.1.20260101"
NOW_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
PRIOR_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="

#: 确定性工具（统一窗归一后的像素路径）已经得出的结论与描述
DETERMINISTIC_VERDICT = "轻微变化"
DETERMINISTIC_SUMMARY = "变化像素占比 0.1563，差异强度 0.41，落在近阈值 0.05 与检测阈值 0.20 之间"


# ---------------------------------------------------------------------------
# 构造件（沿用既有测试的写法：一律走真实的 build_item，不手搓字段）
# ---------------------------------------------------------------------------


def _item() -> object:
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
    kwargs.setdefault("item_id", "item-degrade-0001")
    kwargs.setdefault("idempotency_key", "idem-degrade-0001")
    return gateway.describe_findings(**kwargs)


def _degrade(result):
    return verdict_from_model_result(
        result,
        deterministic_verdict=DETERMINISTIC_VERDICT,
        deterministic_summary=DETERMINISTIC_SUMMARY,
    )


class _RefusingClient:
    """永远拒绝连接的出站客户端：真的抛 httpx.ConnectError。"""

    def __init__(self) -> None:
        self.calls = 0

    def post(self, path, json=None):  # noqa: A002 - 与 httpx 签名一致
        self.calls += 1
        raise httpx.ConnectError("Connection refused")


# ---------------------------------------------------------------------------
# ① 失败信号 → 降级触发器（三类场景：断网 / 超时 / 非法 JSON 与结构化校验失败）
# ---------------------------------------------------------------------------


def test_unreachable_gateway_degrades_to_pending_confirmation() -> None:
    """断网：连接被拒 → 有界重试后判无法判定，条目停在待确认。"""
    client = _RefusingClient()
    with _gateway("http://127.0.0.1:1/v1", max_attempts=3, client=client) as gateway:
        result = _describe(gateway)
        decision = _degrade(result)

    assert client.calls == 3  # 有界重试，不多敲一次，也不重试到成功
    assert result.ok is False
    assert result.meta.error_kind == ERROR_UNREACHABLE
    assert decision.error_kind == ERROR_UNREACHABLE
    assert decision.verdict == VERDICT_INDETERMINATE
    assert decision.status == STATUS_PENDING_CONFIRMATION
    assert decision.writeback_allowed is False
    assert decision.manual_write_required is True
    assert decision.model_unavailable is True


def test_timeout_gateway_degrades_to_pending_confirmation() -> None:
    """超时：替身把响应推迟到客户端超时之后，触发真的 httpx.ReadTimeout。"""
    with ModelStub(delay_seconds=0.6) as stub:
        with _gateway(stub.base_url, max_attempts=1, timeout=0.15) as gateway:
            result = _describe(gateway)
        decision = _degrade(result)

    assert result.meta.error_kind == ERROR_TIMEOUT
    assert result.meta.attempts == 1
    assert decision.error_kind == ERROR_TIMEOUT
    assert decision.status == STATUS_PENDING_CONFIRMATION
    assert decision.writeback_allowed is False


@pytest.mark.parametrize(
    ("stub_mode", "expected_kind"),
    [("schema", ERROR_PROTOCOL), ("missing", ERROR_SCHEMA)],
    ids=["illegal_json", "schema_invalid"],
)
def test_structured_failure_degrades_to_pending_confirmation(stub_mode, expected_kind) -> None:
    """非法 JSON 与锚点缺类：结构化校验拒收 → 同样降级，不猜值也不填 0。"""
    with ModelStub(mode=stub_mode) as stub:
        with _gateway(stub.base_url, max_attempts=1) as gateway:
            result = _describe(gateway)
        decision = _degrade(result)

    assert result.meta.error_kind == expected_kind
    assert result.probabilities == {} and result.description == ""
    assert decision.status == STATUS_PENDING_CONFIRMATION
    assert decision.verdict == VERDICT_INDETERMINATE


def test_degrade_does_not_misattribute_failure_to_missing_anchor() -> None:
    """模型挂了要说「模型不可用」，不能被优先级更高的 ⑤「缺历史锚点」盖住。"""
    with _gateway("http://127.0.0.1:1/v1", max_attempts=1, client=_RefusingClient()) as gateway:
        decision = _degrade(_describe(gateway))

    assert decision.error_kind == ERROR_UNREACHABLE
    assert decision.triggers == (IndeterminateReason.MODEL_UNAVAILABLE.value,)
    assert IndeterminateReason.MISSING_PRIOR_ANCHOR.value not in decision.triggers


# ---------------------------------------------------------------------------
# ② 降级实现：退回确定性结论 + 「待人工补写」标记，且不覆盖原结论
# ---------------------------------------------------------------------------


def test_degrade_keeps_deterministic_conclusion_and_flags_manual_write() -> None:
    with _gateway("http://127.0.0.1:1/v1", max_attempts=1, client=_RefusingClient()) as gateway:
        decision = _degrade(_describe(gateway))

    assert decision.deterministic_verdict == DETERMINISTIC_VERDICT
    assert decision.deterministic_summary == DETERMINISTIC_SUMMARY
    assert decision.summary.startswith(DETERMINISTIC_SUMMARY)  # 确定性结论不被覆盖
    assert MANUAL_WRITE_FLAG in decision.summary
    assert ERROR_UNREACHABLE in decision.summary  # 机器可读分类码原样带出
    assert "未经确认不写回" in decision.summary


def test_degrade_reason_text_reports_kind_and_attempts() -> None:
    text = degrade_reason_text(ERROR_TIMEOUT, attempts=3, error="ReadTimeout")
    assert KIND_LABELS[ERROR_TIMEOUT] in text
    assert "分类 timeout" in text and "3 次" in text and "ReadTimeout" in text

    unknown = degrade_reason_text("some_new_kind")
    assert "some_new_kind" in unknown and "分类未登记" in unknown


def test_kind_labels_cover_every_error_kind() -> None:
    """分类码与展示文案必须同步登记，否则展示成「分类未登记」。"""
    kinds = (ERROR_UNREACHABLE, ERROR_TIMEOUT, ERROR_HTTP, ERROR_AUTH, ERROR_PROTOCOL, ERROR_SCHEMA)
    for kind in kinds:
        assert KIND_LABELS.get(kind), f"{kind} 缺少中文说明"
    assert set(KIND_LABELS) == set(kinds)


def test_successful_result_cannot_enter_degrade_path() -> None:
    """成功结果走降级是调用方的错：宁可炸掉，也不无声降级一条本可确认的条目。"""
    with ModelStub() as stub:
        with _gateway(stub.base_url, max_attempts=1) as gateway:
            result = _describe(gateway)
    assert result.ok is True

    with pytest.raises(DegradeContractError, match="不得走降级"):
        _degrade(result)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"deterministic_verdict": "", "deterministic_summary": DETERMINISTIC_SUMMARY},
        {"deterministic_verdict": DETERMINISTIC_VERDICT, "deterministic_summary": "  "},
        {"deterministic_verdict": "", "deterministic_summary": ""},
    ],
    ids=["no_verdict", "blank_summary", "no_conclusion_at_all"],
)
def test_empty_deterministic_conclusion_is_rejected(kwargs) -> None:
    """降级不是丢弃理由：没有兜底结论就不该让条目停在待确认等一个空描述。"""
    with _gateway("http://127.0.0.1:1/v1", max_attempts=1, client=_RefusingClient()) as gateway:
        result = _describe(gateway)
    with pytest.raises(DegradeContractError, match="不得静默丢弃条目"):
        verdict_from_model_result(result, **kwargs)


# ---------------------------------------------------------------------------
# ③ 不自行推进：不写状态迁移、不写回、不发出站写回调用
# ---------------------------------------------------------------------------


def test_degrade_does_not_advance_item_state_or_record_writeback(tmp_db) -> None:
    """全链路：条目入库 → 模型不可达 → 降级。状态不动、零迁移、零写回。"""
    item = _item()
    with ItemStore(tmp_db) as store:
        assert store.insert_item(item) is True
        with _gateway(
            "http://127.0.0.1:1/v1",
            max_attempts=2,
            client=_RefusingClient(),
            store=store,
        ) as gateway:
            decision = _degrade(
                _describe(gateway, item_id=item.item_id, idempotency_key=item.idempotency_key)
            )

        row = store.get(item.item_id)
        assert row is not None
        assert row["status"] == STATUS_PENDING_CONFIRMATION  # 没被推到已回写
        assert row["verdict"] == item.verdict  # 原结论未被覆盖
        assert store.count_transitions() == 0  # 不自行推进
        assert store.count_writebacks() == 0  # 未确认不得写回
        assert store.count_confirmations() == 0  # 也没有伪造医师确认

        # 失败事实仍然可审计：模型调用留痕，分类码与尝试次数都在
        calls = store.list_model_calls(item_id=item.item_id)
        assert len(calls) == 1
        assert calls[0]["error_kind"] == ERROR_UNREACHABLE
        assert calls[0]["status"] != "ok"
        assert decision.status == STATUS_PENDING_CONFIRMATION


def test_degrade_path_emits_no_stow_request() -> None:
    """降级不得产生任何 STOW-RS 出站调用；先做非空洞的自检再断言零调用。"""
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(200, json={})

    recorder = httpx.Client(
        base_url="http://127.0.0.1:1/dicom-web",
        transport=httpx.MockTransport(handler),
    )
    stow = StowClient("http://127.0.0.1:1/dicom-web", STUB_TOKEN, client=recorder, sleep=lambda _s: None)

    # 自检：同一个计数器在真的写回一次时确实会记下来（避免零调用断言空洞）
    sr = encode_measurement_report(_item(), description="自检用报告。")
    stow.store_report(STUDY_UID, sr)
    assert len(seen) == 1 and seen[0].endswith(f"/studies/{STUDY_UID}")

    seen.clear()
    with _gateway("http://127.0.0.1:1/v1", max_attempts=1, client=_RefusingClient()) as gateway:
        decision = _degrade(_describe(gateway))
    assert decision.writeback_allowed is False
    assert seen == []  # 降级路径零出站写回
    recorder.close()
