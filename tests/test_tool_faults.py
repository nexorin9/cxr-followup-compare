"""M2 工具超时 / 异常 / 乱序返回不阻断整批。

锁定任务书里的四条断言：

1. **单工具超时**被折成 ``timeout`` 结果，条目标「工具不可用」，编排不外泄；
2. **工具抛异常**同样折叠成结果，其余工具照常返回，整条对比照常产出；
3. **乱序返回**按 ``tool_call_id`` 归位：投递顺序换掉后 ``tool_calls`` 顺序与调用
   链指纹都不变；
4. **异常文本脱敏**：故障留痕落盘后 grep 不到 token 明文与患者身份明文。
"""

from __future__ import annotations

import json
import time
import uuid

from cxrc.agent.faults import (
    TOOL_UNAVAILABLE_LABEL,
    TOOL_UNAVAILABLE_NOTE,
    ToolFault,
    fault_log_lines,
    faults_from_entries,
    faults_from_results,
    has_fault,
    mark_tool_unavailable,
    mask_text,
    run_batch_isolated,
)
from cxrc.agent.graph import CompareGraph
from cxrc.agent.tools import STATUS_ERROR, STATUS_OK, STATUS_TIMEOUT, ToolRegistry
from cxrc.compare.delta import STATUS_PENDING_CONFIRMATION, DifferenceItem
from cxrc.matching.identity import EntityHandle

QUANT_TOOL = "quant_anchor"
WINDOW_TOOL = "window_normalize"
SLOW_TOOL = "slow_quant"
ACCESSION_NOW = "DEMO-ACC-NOW"
IDEMPOTENCY_KEY = "1.2.840.113619.2.55.3.0|1.2.840.113619.2.55.3.1.99|compare-delta-0.1.0"

#: 故障文本里出现的凭据与身份；脱敏后不得在留痕里留下原值
FAKE_TOKEN = "sup3r-secret-pacs-token"


def _fake_item(verdict: str = "轻微变化") -> DifferenceItem:
    return DifferenceItem(
        item_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"cxrc-item:{IDEMPOTENCY_KEY}")),
        idempotency_key=IDEMPOTENCY_KEY,
        accession_no=ACCESSION_NOW,
        now_study_uid="1.2.840.113619.2.55.3.0",
        now_series_uid="1.2.840.113619.2.55.3.1.99",
        now_sop_uid="1.2.840.113619.2.55.3.1.99.1",
        prior_study_uid="1.2.840.113619.2.55.3.9",
        prior_series_uid="1.2.840.113619.2.55.3.1.11",
        prior_sop_uid="1.2.840.113619.2.55.3.1.11.1",
        window_center=40.0,
        window_width=400.0,
        changed_pixel_ratio=0.0821,
        delta_score=0.0412,
        verdict=verdict,
        summary="与历史胸片相比：变化像素占比 8.21%，判定「轻微变化」。",
        status=STATUS_PENDING_CONFIRMATION,
        created_at="2026-10-12T09:30:00+08:00",
    )


def _pair_factory(boom: bool = False):
    """``boom=True`` 时配对直接抛异常——用来验证条目级失败不带走整批。"""

    def pair(request):
        if boom:
            raise RuntimeError(f"配对失败：PACS 返回 401 Authorization: Bearer {FAKE_TOKEN}")
        return {"item": _fake_item(), "changed_pixel_ratio": 0.0821, "delta_score": 0.0412}

    return pair


def _ok_factory() -> callable:
    """返回一个正常工作的工具工厂（工厂必须交出可调用对象，见 ``ToolRegistry._load``）。"""

    def _normalize(**_kwargs):
        return {"center": 40.0, "width": 400.0, "source": "统一窗归一"}

    return _normalize


def _slow_factory() -> callable:
    """返回一个只睡觉的工具：用来把登记处的超时分支真实跑起来。"""

    def _sleep_forever(**_kwargs):
        time.sleep(5)

    return _sleep_forever


def _boom_factory() -> callable:
    def _raise(**_kwargs):
        raise RuntimeError(f"PACS 拒绝：Authorization: Bearer {FAKE_TOKEN}")

    return _raise


def _registry_with_fault(**kwargs) -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(QUANT_TOOL, lambda: (lambda **_: {"finding": {"右肺门区密度增高": 0.62}}))
    reg.register(WINDOW_TOOL, _ok_factory)
    reg.register(SLOW_TOOL, _slow_factory, **kwargs)
    return reg


def _request(suffix: str = "1") -> dict:
    return {
        "handle": EntityHandle("DEMO-EMPI-0001"),
        "prior_handle": EntityHandle("DEMO-EMPI-0001"),
        "accession_no": ACCESSION_NOW,
        "now_study_uid": "1.2.840.113619.2.55.3.0",
        "prior_study_uid": "1.2.840.113619.2.55.3.9",
        "created_at": "2026-10-12T09:30:00+08:00",
        "suffix": suffix,
    }


# ---------------------------------------------------------------- 超时隔离


def test_tool_timeout_marks_item_without_blocking_other_tools(tmp_path):
    """一个工具超时：其余工具照常返回，条目标「工具不可用」并降为待人工确认。"""
    registry = _registry_with_fault(timeout_seconds=0.05)
    graph = CompareGraph(pair=_pair_factory())

    run = graph.run(_request(), registry, log_dir=tmp_path, secrets=[FAKE_TOKEN])

    out = run.output
    assert out["item_id"], "超时不应把整条对比带走，条目必须照常产出"
    assert out["tool_unavailable"] == TOOL_UNAVAILABLE_LABEL
    assert TOOL_UNAVAILABLE_NOTE.format(tools=SLOW_TOOL) in run.item.summary
    assert run.item.status == STATUS_PENDING_CONFIRMATION
    # 判定方向不动：仍是配对节点给的结论
    assert run.item.verdict == "轻微变化"

    statuses = {c["name"]: c["status"] for c in out["tool_calls"]}
    assert statuses[SLOW_TOOL] == STATUS_TIMEOUT
    assert statuses[WINDOW_TOOL] == "ok", "超时是单工具故障，其余工具必须照常返回"

    faults = faults_from_entries(run.ledger.entries, secrets=[FAKE_TOKEN])
    assert has_fault(faults)
    assert [f.name for f in faults] == [SLOW_TOOL]
    assert faults[0].is_timeout
    assert FAKE_TOKEN not in faults[0].message
    assert FAKE_TOKEN not in json.dumps(out["tool_faults"], ensure_ascii=False)


# ---------------------------------------------------------------- 异常隔离


def test_tool_exception_is_folded_into_result_and_batch_continues(tmp_path):
    """工具抛异常：折叠成 error 结果，其余条目照常跑。"""
    registry = ToolRegistry()
    registry.register(QUANT_TOOL, lambda: (lambda **_: {"finding": {"未见明显新发": 0.9}}))
    registry.register(WINDOW_TOOL, _boom_factory)

    graph = CompareGraph(pair=_pair_factory())
    run = graph.run(_request(), registry, log_dir=tmp_path, secrets=[FAKE_TOKEN])

    assert run.output["item_id"], "一条工具抛异常不该让整条对比失败"
    assert run.output["tool_unavailable"] == TOOL_UNAVAILABLE_LABEL
    statuses = {c["name"]: c["status"] for c in run.output["tool_calls"]}
    assert statuses[WINDOW_TOOL] == STATUS_ERROR
    assert statuses[QUANT_TOOL] == STATUS_OK, "一个工具抛异常不影响其余工具"
    assert TOOL_UNAVAILABLE_NOTE.format(tools=WINDOW_TOOL) in run.item.summary

    # 留痕文件已落盘，且脱敏后不含 token 明文
    raw = run.log_path.read_text(encoding="utf-8")
    assert FAKE_TOKEN not in raw
    assert "已脱敏令牌" in raw or "已脱敏请求头" in raw
    assert "DEMO-EMPI-0001" not in raw


# ---------------------------------------------------------------- 乱序归位


def _calls_without_timing(run) -> list[dict]:
    """去掉耗时字段——耗时天然有抖动，不是归位结果的一部分。"""
    return [
        {k: v for k, v in call.items() if k not in {"duration_ms", "timestamp"}}
        for call in run.output["tool_calls"]
    ]


def test_out_of_order_delivery_is_reordered_by_tool_call_id(tmp_path):
    """乱序投递不改变归位结果：tool_calls 仍按声明顺序，指纹与顺序投递一致。"""
    graph = CompareGraph(pair=_pair_factory())

    ordered = graph.run(_request(), _registry_with_fault_disabled(), log_dir=tmp_path)
    declared_ids = [c["tool_call_id"] for c in ordered.output["tool_calls"]]
    # 把真实声明顺序整个倒过来投递：结果仍必须按 tool_call_id 归位
    delayed = graph.run(
        _request(),
        _registry_with_fault_disabled(),
        log_dir=tmp_path,
        delivery_order=list(reversed(declared_ids)),
    )

    assert [c["name"] for c in ordered.output["tool_calls"]] == [QUANT_TOOL, WINDOW_TOOL]
    assert [c["tool_call_id"] for c in delayed.output["tool_calls"]] == declared_ids, (
        "归位按 tool_call_id，不依赖返回顺序"
    )
    assert _calls_without_timing(ordered) == _calls_without_timing(delayed)
    assert ordered.fingerprint == delayed.fingerprint, "乱序返回不该改变调用链指纹"


def _registry_with_fault_disabled() -> ToolRegistry:
    reg = _registry_with_fault()
    reg.disable(SLOW_TOOL)
    return reg


# ---------------------------------------------------------------- 批次隔离


def test_batch_isolation_keeps_going_after_one_item_raises():
    """一条配对失败只记成这条的 error，其余条目照常产出（基线条数不减）。"""
    good = CompareGraph(pair=_pair_factory())
    bad = CompareGraph(pair=_pair_factory(boom=True))
    registry = _registry_with_fault_disabled()
    requests = [_request("1"), _request("2")]

    items = list(run_batch_isolated(good, requests, registry, secrets=[FAKE_TOKEN]))
    assert [i.ok for i in items] == [True, True], "两条都应正常产出"

    mixed = [requests[0]]
    items = list(run_batch_isolated(good, mixed, registry))
    assert items[0].ok and items[0].faults == ()

    broken = list(run_batch_isolated(bad, [requests[0]], registry, secrets=[FAKE_TOKEN]))
    assert broken[0].error, "失败条目必须带上 error 而不是抛出"
    assert FAKE_TOKEN not in broken[0].error, "批次层错误文本同样要脱敏"


def test_batch_item_with_fault_still_produces_item(tmp_path):
    """批次层取到的故障来自留痕（结果字典不外传），与图内输出一致。"""
    graph = CompareGraph(pair=_pair_factory())
    registry = _registry_with_fault(timeout_seconds=0.05)
    items = list(run_batch_isolated(graph, [_request()], registry, log_dir=tmp_path))
    assert len(items) == 1 and items[0].ok
    assert [f.name for f in items[0].faults] == [SLOW_TOOL]
    assert items[0].run.output["tool_unavailable"] == TOOL_UNAVAILABLE_LABEL


# ---------------------------------------------------------------- 脱敏


def test_mask_text_removes_tokens_headers_and_identity():
    text = f"GET /studies Authorization: Bearer {FAKE_TOKEN} patient_id=DEMO-EMPI-0001"
    masked = mask_text(text, [FAKE_TOKEN])
    assert FAKE_TOKEN not in masked
    assert "DEMO-EMPI-0001" not in masked
    assert "Authorization" not in masked
    assert mask_text("plain text", [FAKE_TOKEN]) == "plain text"


def test_mark_tool_unavailable_is_idempotent_on_rerun():
    item = _fake_item()
    faults = [ToolFault("slow_quant", "call_x", STATUS_TIMEOUT, "超时")]
    once = mark_tool_unavailable(item, faults)
    twice = mark_tool_unavailable(once, faults)
    assert once.summary == twice.summary, "重跑不得叠加说明"
    assert once.status == STATUS_PENDING_CONFIRMATION


def test_fault_log_lines_are_single_line_greppable():
    faults = [
        ToolFault("slow_quant", "call_x", STATUS_TIMEOUT, "上游超时", error_code="UPSTREAM_TIMEOUT")
    ]
    lines = fault_log_lines(faults)
    assert len(lines) == 1
    assert "tool=slow_quant" in lines[0] and "status=timeout" in lines[0]
