"""五类「无法判定」触发的**统一判定入口**（M3）。

问题在哪：五类触发散在四处——概率锚点校验、可比性六层的降级原因码、模型
网关的降级记录、灰区判定分支。调用方若自己拼这四个来源，必然出现「有的路径
忘了查模型不可达」「有的路径把降级码当成了拒绝配对」这类漏判，而漏判的方向
恰恰是**把无法判定当成有结论**，是不安全的方向。

本模块把四路信号收进一个入口 :func:`judge_entry`：

    signals（锚点 / 可比性 / 模型 / 灰区）──▶ collect_triggers ──▶ merge_triggers
                                                                  │
                                              judge_entry ◀────────┘
                                                   │
                              VerdictOutcome（判定 + 原因码列表 + 降级标记）
                                                   │
                                       attach_reason_codes ──▶ 条目 / 台账 / 界面

不变式（与 :func:`cxrc.compare.indeterminate.evaluate_verdict` 同源，这里再兜一层）：

* **任一触发即判「无法判定」**——多触发并存时不做「挑一个更轻的」这种加法，
  合并只影响**展示顺序**，不影响判定；
* **合并去重按安全性优先**：同一触发器只留一条，明细用「；」并接（不丢信息），
  顺序按 :data:`INDETERMINATE_REASON_ORDER`（先说底子不可靠，再说模型，最后数值灰区）；
* ``status`` 恒为「待医师确认」、``writeback_allowed`` 恒 ``False``：入口不推进业务状态；
* 原因码只落**条目 id、检查号、判定、原因码**——**不含**任何患者身份字段。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from ..matching.comparability import ReasonCode
from .delta import (
    STATUS_PENDING_CONFIRMATION,
    VERDICT_INDETERMINATE,
    DifferenceItem,
    VerdictThresholds,
)
from .indeterminate import (
    INDETERMINATE_REASON_ORDER,
    IndeterminateReason,
    Trigger,
    VerdictOutcome,
    evaluate_verdict,
)

if TYPE_CHECKING:  # pragma: no cover - 仅供类型检查，避免运行时引入仓储依赖
    from ..state.db import ItemStore

#: 原因码（机器可读）→ 枚举。真源是 :class:`IndeterminateReason`，这里只把
#: 枚举**名**作为对外稳定标识：中文说法会随文案调整，名字不会。
REASON_CODE_BY_REASON: dict[IndeterminateReason, str] = {
    reason: reason.name for reason in IndeterminateReason
}

#: 展示顺序 → 原因码。界面与台账按这个顺序渲染，不另造一套排序。
REASON_CODE_ORDER: tuple[str, ...] = tuple(
    REASON_CODE_BY_REASON[reason] for reason in INDETERMINATE_REASON_ORDER
)


@dataclass(frozen=True)
class VerdictSignals:
    """四路触发信号的唯一入参。

    每个字段对应一个来源，**都不传就是「没触发」**：调用方只填自己知道的那些，
    入口负责剩下的合并与去重。这样新增来源时不用改判定分支，只需加一个字段。
    """

    #: ① 数值灰区由入口自行判断，这里只给两侧 18 类概率向量
    now_probabilities: Mapping[str, float] | None = None
    prior_probabilities: Mapping[str, float] | None = None
    #: ⑤ 历史侧已入库结论文本；为空即触发「缺历史结论或概率锚点」
    prior_conclusion: str = ""
    #: ②③ 可比性六层的降级原因码（拒配码走另一条路径，不在此列）
    comparability_codes: tuple[ReasonCode, ...] = ()
    #: ④ 模型可用性与失败原因
    model_ok: bool = True
    model_error: str = ""
    #: 模型写的描述文本：**只落库展示，不参与也不得改变判定**
    model_description: str = ""
    #: 确定性工具（像素路径等）已得的结论，模型不可用时随结果保留
    deterministic_verdict: str = ""
    deterministic_summary: str = ""
    degraded: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "prior_conclusion_present": bool(str(self.prior_conclusion).strip()),
            "comparability_codes": [c.value for c in self.comparability_codes],
            "model_ok": self.model_ok,
            "degraded": self.degraded,
        }


def merge_triggers(triggers: Iterable[Trigger]) -> tuple[Trigger, ...]:
    """多触发并存时的优先级合并 + 去重。

    与 :func:`cxrc.compare.indeterminate._ordered` 的区别只在**明细**：这里把同一
    触发器的多条明细用「；」并接（界面上「显示条件不满足」可能同时来自窗宽窗位
    与体位两张片子，丢掉一条等于让医师少看到一个理由），其余行为一致。
    """
    merged: dict[IndeterminateReason, list[str]] = {}
    layers: dict[IndeterminateReason, str] = {}
    for trigger in triggers:
        merged.setdefault(trigger.reason, [])
        layers.setdefault(trigger.reason, trigger.layer)
        detail = trigger.detail.strip()
        if detail and detail not in merged[trigger.reason]:
            merged[trigger.reason].append(detail)
    rank = {reason: index for index, reason in enumerate(INDETERMINATE_REASON_ORDER)}
    return tuple(
        Trigger(
            reason=reason,
            detail="；".join(merged[reason]),
            layer=layers[reason],
        )
        for reason in sorted(merged, key=lambda r: rank.get(r, len(rank)))
    )


def judge_entry(
    signals: VerdictSignals, *, thresholds: VerdictThresholds | None = None
) -> VerdictOutcome:
    """**统一判定入口**：收齐四路信号，给出最终判定与原因码列表。

    这是产品内唯一允许产出「无法判定」的路径。判定本身仍由确定性代码给出
    （:func:`cxrc.compare.indeterminate.evaluate_verdict`），模型写的描述文本
    在任何分支下都改不了 ``verdict``——这是本入口存在的全部理由。
    """
    outcome = evaluate_verdict(
        now_probabilities=signals.now_probabilities,
        prior_probabilities=signals.prior_probabilities,
        thresholds=thresholds,
        prior_conclusion=signals.prior_conclusion,
        comparability_codes=signals.comparability_codes,
        model_ok=signals.model_ok,
        model_error=signals.model_error,
        model_description=signals.model_description,
        deterministic_verdict=signals.deterministic_verdict,
        deterministic_summary=signals.deterministic_summary,
        degraded=signals.degraded,
        # 模型不可达时概率向量压根没给出来，补一条⑤只会把归因指错
        skip_anchor_trigger=not signals.model_ok,
    )
    merged = merge_triggers(outcome.triggers)
    if merged == outcome.triggers:
        return outcome
    return replace(outcome, triggers=merged)


def collect_triggers(
    signals: VerdictSignals, *, thresholds: VerdictThresholds | None = None
) -> tuple[Trigger, ...]:
    """只取触发器、不取判定结果（排障与台账对账用）。"""
    return judge_entry(signals, thresholds=thresholds).triggers


def reason_codes(outcome: VerdictOutcome) -> tuple[str, ...]:
    """按展示优先级给出机器可读原因码（界面高亮、台账导出、回写载荷共用）。"""
    return tuple(REASON_CODE_BY_REASON[t.reason] for t in outcome.triggers)


def reason_code_text(code: str) -> str:
    """原因码 → 中文说法（给界面与台账直接显示，不让前端另造映射表）。"""
    try:
        return IndeterminateReason[code].value
    except KeyError:
        return ""


def reason_summary_line(outcome: VerdictOutcome) -> str:
    """台账/导出用的一行原因说明；无触发时返回空串（不写「无」占位）。"""
    if not outcome.triggers:
        return ""
    return "；".join(
        f"[{REASON_CODE_BY_REASON[t.reason]}] {t.label}"
        + (f"（{t.detail}）" if t.detail else "")
        for t in outcome.triggers
    )


def entry_record(item: DifferenceItem, outcome: VerdictOutcome) -> dict[str, Any]:
    """条目 + 判定的**对外视图**：界面卡片、台账导出、SSE 载荷共用同一份。

    只取条目 id、检查号、序列 UID 与判定相关字段，**不含**患者身份；
    ``reason_codes`` 恒为列表（无触发时为空列表，不给 ``None``），
    前端因此可以无判空地渲染。
    """
    return {
        "item_id": item.item_id,
        "accession_no": item.accession_no,
        "now_series_uid": item.now_series_uid,
        "prior_series_uid": item.prior_series_uid,
        "verdict": outcome.verdict,
        "deterministic_verdict": outcome.deterministic_verdict or outcome.verdict,
        "status": outcome.status,
        "indeterminate": outcome.indeterminate,
        "degraded": outcome.degraded,
        "degraded_label": outcome.degraded_label,
        "reason_codes": list(reason_codes(outcome)),
        "reason_labels": [reason_code_text(c) for c in reason_codes(outcome)],
        "reason_text": reason_summary_line(outcome),
        "requires_manual_write": outcome.requires_manual_write,
        "writeback_allowed": outcome.writeback_allowed,
        "model_description": outcome.model_description,
    }


@dataclass(frozen=True)
class ItemVerdictNote:
    """写回条目上的原因码视图（条目本身是冻结对象，这里是附加层）。"""

    item_id: str
    verdict: str
    reason_codes: tuple[str, ...] = ()
    reason_labels: tuple[str, ...] = ()
    reason_text: str = ""
    degraded_label: str = ""
    status: str = STATUS_PENDING_CONFIRMATION

    @property
    def indeterminate(self) -> bool:
        return self.verdict == VERDICT_INDETERMINATE

    def as_dict(self) -> dict[str, object]:
        return {
            "item_id": self.item_id,
            "verdict": self.verdict,
            "indeterminate": self.indeterminate,
            "reason_codes": list(self.reason_codes),
            "reason_labels": list(self.reason_labels),
            "reason_text": self.reason_text,
            "degraded_label": self.degraded_label,
            "status": self.status,
        }


def attach_reason_codes(
    item: DifferenceItem,
    outcome: VerdictOutcome,
    *,
    store: "ItemStore | None" = None,
) -> tuple[DifferenceItem, ItemVerdictNote]:
    """把原因码写到条目上：内存对象 + （可选）台账落库。

    返回 ``(带原因码的条目, 原因码视图)``。``store`` 给出时同步写台账，
    界面读库就能看到原因码；没给时只在内存里挂上，供同一次调用内直接渲染。
    写库失败**不吞**——原因码丢失等于台账对不上账，宁可让调用方看到异常。
    """
    codes = reason_codes(outcome)
    labels = tuple(reason_code_text(c) for c in codes)
    text = reason_summary_line(outcome)
    stamped = replace(item, reason_codes=",".join(codes), reason_text=text)
    if store is not None:
        store.update_item_reasons(stamped.item_id, stamped.reason_codes, text)
    return stamped, ItemVerdictNote(
        item_id=item.item_id,
        verdict=outcome.verdict,
        reason_codes=codes,
        reason_labels=labels,
        reason_text=text,
        degraded_label=outcome.degraded_label,
        status=outcome.status,
    )


__all__ = [
    "ItemVerdictNote",
    "REASON_CODE_BY_REASON",
    "REASON_CODE_ORDER",
    "VerdictSignals",
    "attach_reason_codes",
    "collect_triggers",
    "entry_record",
    "judge_entry",
    "merge_triggers",
    "reason_code_text",
    "reason_codes",
    "reason_summary_line",
]