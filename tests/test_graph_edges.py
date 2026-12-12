"""M2 条件边双分支与终止条件。

锁死三条产品级不变量：

1. **条件边两分支各自只走一次**（有后续工具回推理、无后续工具进编码）；
2. **超轮次上限安全终止**：条目标「推理失败」并写明原因，编排不无限重跑；
3. **推理失败是终态**：编码节点不得再把条目压回「待医师确认」。
"""

from __future__ import annotations

import json
import uuid

import pytest

from cxrc.agent.graph import (
    EDGE_TERMINATED,
    EDGE_TO_ENCODE,
    EDGE_TO_REASON,
    TERMINATION_NO_PENDING,
    TERMINATION_ROUND_LIMIT,
    CompareGraph,
    CompareState,
    ToolResult,
    make_tool_call_id,
    mark_inference_failed,
)
from cxrc.agent.toolcall_log import ToolCallLedger
from cxrc.agent.tools import STATUS_OK, ToolRegistry
from cxrc.compare.delta import STATUS_PENDING_CONFIRMATION, DifferenceItem
from cxrc.dicomweb.stow import STATUS_STOW_FAILED

IDEMPOTENCY_KEY = "1.2.840.113619.2.55.3.0|1.2.840.113619.2.55.3.1.99|compare-delta-0.1.0"
QUANT_TOOL = "quant_anchor"
WINDOW_TOOL = "window_normalize"


def _item() -> DifferenceItem:
    return DifferenceItem(
        item_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"cxrc-item:{IDEMPOTENCY_KEY}")),
        idempotency_key=IDEMPOTENCY_KEY,
        accession_no="DEMO-ACC-NOW",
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
        verdict="轻微变化",
        summary="与历史胸片相比：变化像素占比 8.21%，判定「轻微变化」。",
        status=STATUS_PENDING_CONFIRMATION,
        created_at="2026-10-12T09:30:00+08:00",
    )


def _pair():
    def pair(request):
        return {"item": _item(), "changed_pixel_ratio": 0.0821, "delta_score": 0.0412}

    return pair


def _registry(*names: str) -> ToolRegistry:
    reg = ToolRegistry()
    for name in names:
        reg.register(name, lambda **_kw: {"center": 40.0, "width": 400.0})
    return reg


class _EndlessRegistry:
    """每被问一次「有哪些已启用工具」就多报一个新名字：条件边永远有下一步。

    用来逼编排撞上轮次上限。``quant_anchor`` 恒不可用，顺带覆盖
    「超限时不得把条目压回待医师确认」这条不变量。
    """

    def __init__(self) -> None:
        self._extra = 0
        self.invocations: list[str] = []

    def names(self) -> tuple[str, ...]:
        return (QUANT_TOOL,) + tuple(f"probe_{i}" for i in range(self._extra))

    def enabled_names(self) -> tuple[str, ...]:
        return self.names()

    def disabled_names(self) -> tuple[str, ...]:
        return ()

    def is_enabled(self, name: str) -> bool:
        return True

    def disable(self, name: str) -> None:  # pragma: no cover - 本用例不该触发
        raise AssertionError(f"超限用例不应停用工具：{name}")

    def has_load_failure(self, name: str) -> bool:
        return False

    def load_failure(self, name: str) -> str:
        return ""

    def is_available(self, name: str) -> bool:
        return False

    def invoke(self, name, args, *, idempotency_key, round_index):
        self.invocations.append(name)
        self._extra += 1
        return ToolResult(
            tool_call_id=make_tool_call_id(idempotency_key, name, round_index=round_index),
            name=name,
            args=dict(args),
            content=json.dumps({"seen": name}, ensure_ascii=False),
            status=STATUS_OK,
        )


def _state(registry) -> CompareState:
    return CompareState(
        idempotency_key=IDEMPOTENCY_KEY,
        request={"idempotency_key": IDEMPOTENCY_KEY},
        registry=registry,
        ledger=ToolCallLedger(IDEMPOTENCY_KEY),
    )


# ------------------------------------------------------------ 分支一：还有待办工具


def test_branch_with_pending_calls_returns_to_reason_then_goes_to_encode():
    """有后续工具：条件边先回推理（1 次），执行完再进编码（1 次），两分支各走一次。"""
    run = CompareGraph(pair=_pair()).run(
        request={"idempotency_key": IDEMPOTENCY_KEY},
        registry=_registry(QUANT_TOOL, WINDOW_TOOL),
    )

    assert run.edge_counts == {EDGE_TO_REASON: 1, EDGE_TO_ENCODE: 1}, run.edge_counts
    assert run.termination_reason == TERMINATION_NO_PENDING
    assert run.inference_failed is False
    assert run.output["edge_counts"] == run.edge_counts
    assert [c["name"] for c in run.output["tool_calls"]] == [QUANT_TOOL, WINDOW_TOOL]
    assert run.item.status == STATUS_PENDING_CONFIRMATION, "正常收敛不该动条目状态"


def test_branch_without_pending_calls_goes_straight_to_encode():
    """无任何可用工具：条件边一次都不回推理，直接进编码。"""
    run = CompareGraph(pair=_pair()).run(
        request={"idempotency_key": IDEMPOTENCY_KEY},
        registry=_registry(),
    )

    assert run.edge_counts == {EDGE_TO_ENCODE: 1}, run.edge_counts
    assert run.output["tool_calls"] == []
    assert run.rounds == 1, "无待办工具时推理节点仍只进入一次"


def test_route_edge_counts_each_branch_once():
    """直接点条件边判定：两次判定各记一次，去向分别是推理与编码。"""
    graph = CompareGraph(pair=_pair())
    state = _state(_registry())
    state.calls = [object()]  # 造一个待办调用，只看条件边判定
    assert graph.has_pending_calls(state) is True
    assert graph.route_edge(state) == "reason"
    state.calls = []
    assert graph.has_pending_calls(state) is False
    assert graph.route_edge(state) == "encode"
    assert state.edge_counts == {"to_reason": 1, "to_encode": 1}
    assert state.termination_reason == TERMINATION_NO_PENDING


# ------------------------------------------------------------ 终止：轮次上限


def test_round_limit_terminates_and_marks_inference_failed():
    """条件边一直有下一步：到上限即停，条目标推理失败并写明原因，不无限重跑。"""
    registry = _EndlessRegistry()
    graph = CompareGraph(pair=_pair(), max_rounds=2)

    run = graph.run(request={"idempotency_key": IDEMPOTENCY_KEY}, registry=registry)

    assert run.termination_reason == TERMINATION_ROUND_LIMIT
    assert run.inference_failed is True
    assert run.max_rounds == 2
    assert run.rounds == 3, "推理节点进入 max_rounds + 1 次即终止"
    assert len(registry.invocations) == 2, f"只允许 {2} 轮工具调用"
    assert run.edge_counts.get(EDGE_TERMINATED) == 1
    assert EDGE_TO_ENCODE not in run.edge_counts, "超限不是自然收敛，不许记成条件边的编码分支"
    assert run.edge_counts[EDGE_TO_REASON] == 2

    assert run.item.status == STATUS_STOW_FAILED
    assert "推理失败" in run.item.summary
    assert str(run.max_rounds) in run.termination_detail
    assert run.output["termination_detail"] == run.termination_detail
    assert run.output["status"] == STATUS_STOW_FAILED


def test_inference_failed_item_is_not_pushed_back_to_pending_confirmation():
    """推理失败是终态：即便定量锚点缺失，编码节点也不得压回「待医师确认」。"""
    run = CompareGraph(pair=_pair(), max_rounds=1).run(
        request={"idempotency_key": IDEMPOTENCY_KEY},
        registry=_EndlessRegistry(),
    )

    assert run.inference_failed is True
    assert run.item.status == STATUS_STOW_FAILED
    assert run.output["anchor_label"], "产出里仍写明定量锚点缺席的依据"
    assert not any("降为待人工确认" in line for line in run.trace)


def test_mark_inference_failed_requires_reason():
    """空原因不许把条目推进终态：否则复核时只剩一条凭空消失的条目。"""
    with pytest.raises(ValueError):
        mark_inference_failed(_item(), reason="   ")


def test_mark_inference_failed_is_idempotent_on_summary():
    """重跑不叠加原因说明。"""
    once = mark_inference_failed(_item(), reason="工具编排达到轮次上限 6")
    twice = mark_inference_failed(once, reason="工具编排达到轮次上限 6")
    assert once.summary == twice.summary
    assert twice.status == STATUS_STOW_FAILED


def test_encode_output_carries_termination_fields():
    """编码节点产出的字段名固定，调用方按字段判断成败。"""
    run = CompareGraph(pair=_pair()).run(
        request={"idempotency_key": IDEMPOTENCY_KEY},
        registry=_registry(WINDOW_TOOL),
    )
    for key in ("termination_reason", "termination_detail", "inference_failed", "rounds", "max_rounds"):
        assert key in run.output
    assert run.output["termination_reason"] == TERMINATION_NO_PENDING
    assert run.output["max_rounds"] == run.max_rounds
