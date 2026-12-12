"""五类「无法判定」触发器与统一结果对象。

判定方向始终由确定性代码给出（见 :mod:`cxrc.compare.delta`）；模型只写
描述文本，**没有**把「无法判定」翻成四档中任何一档的权限。以下五类触发
任一即整体判「无法判定」（安全等级），且**状态不自行推进**：

    ① 概率落在检测阈值灰区
    ② 显示条件不满足
    ③ 几何越界但条目仍产出（标「不可比-已降级」，条目照出）
    ④ 模型不可达 / 超时 / 结构化校验失败
    ⑤ 缺历史结论或概率锚点

②③ 的信号来自可比性六层判据的降级原因码（:mod:`cxrc.matching.comparability`），
本模块只做「原因码 → 触发器」的映射，不重复判几何与显示条件。

本对象**刻意不含** PatientID / 患者化名：患者标识只在内存中的
``EntityHandle`` 里参与四键绑定，不进入结论与导出内容。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum

from ..matching.comparability import DEGRADED_LABEL, ReasonCode
from .anchor import ANCHOR_PROBLEM_MISSING_PRIOR
from .delta import (
    FINDING_LABELS_ZH,
    STATUS_PENDING_CONFIRMATION,
    VERDICT_INDETERMINATE,
    ProbabilityVectorError,
    VerdictThresholds,
    judge_probability_delta,
)

#: 触发器 → 可比性六层的原因码映射（只取影响判定的降级码，拒配码不在本路径）
DISPLAY_CODES = (ReasonCode.DISPLAY_CONDITION_UNMET,)
GEOMETRY_CODES = (ReasonCode.GEOMETRY_OUT_OF_TOLERANCE, ReasonCode.GEOMETRY_FIELD_MISSING)


class IndeterminateReason(str, Enum):
    """五类「无法判定」触发器。枚举值即展示给医师的中文说法。"""

    GRAY_ZONE = "概率落在检测阈值灰区"
    DISPLAY_CONDITION_UNMET = "显示条件不满足"
    GEOMETRY_OUT_OF_TOLERANCE = "几何越界但条目仍产出"
    MODEL_UNAVAILABLE = "模型不可达或结构化校验失败"
    MISSING_PRIOR_ANCHOR = "缺历史结论或概率锚点"


#: 合并多条触发器时的展示优先级：先说不可靠的底子，再说模型，最后说数值灰区
INDETERMINATE_REASON_ORDER: tuple[IndeterminateReason, ...] = (
    IndeterminateReason.MISSING_PRIOR_ANCHOR,
    IndeterminateReason.MODEL_UNAVAILABLE,
    IndeterminateReason.GEOMETRY_OUT_OF_TOLERANCE,
    IndeterminateReason.DISPLAY_CONDITION_UNMET,
    IndeterminateReason.GRAY_ZONE,
)


@dataclass(frozen=True)
class Trigger:
    """一条触发器记录：为什么判「无法判定」、卡在可比性哪一层。"""

    reason: IndeterminateReason
    detail: str = ""
    layer: str = ""

    @property
    def label(self) -> str:
        return self.reason.value

    def as_dict(self) -> dict[str, str]:
        return {"reason": self.reason.value, "detail": self.detail, "layer": self.layer}


@dataclass(frozen=True)
class VerdictOutcome:
    """五值判定 + 「无法判定」触发器的统一结果。

    不变式：

    * ``verdict`` 只由确定性代码给出，``model_description`` 无论写什么都改不了它；
    * ``status`` 恒为「待医师确认」——模型不可达也不会自行推进到已回写；
    * ``writeback_allowed`` 恒为 ``False``：未经医师确认不得回写。
    """

    verdict: str
    delta: float = 0.0
    dominant_finding: str = ""
    dominant_label: str = ""
    deltas: dict[str, float] = field(default_factory=dict)
    triggers: tuple[Trigger, ...] = ()
    thresholds: VerdictThresholds = field(default_factory=VerdictThresholds)
    status: str = STATUS_PENDING_CONFIRMATION
    degraded: bool = False
    degraded_label: str = ""
    requires_manual_write: bool = True
    writeback_allowed: bool = False
    model_description: str = ""
    deterministic_verdict: str = ""
    deterministic_summary: str = ""

    @property
    def indeterminate(self) -> bool:
        return self.verdict == VERDICT_INDETERMINATE

    @property
    def reasons(self) -> tuple[str, ...]:
        return tuple(trigger.reason.value for trigger in self.triggers)

    def trigger_text(self) -> str:
        if not self.triggers:
            return ""
        return "；".join(
            f"{t.label}（{t.detail}）" if t.detail else t.label for t in self.triggers
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "verdict": self.verdict,
            "delta": self.delta,
            "dominant_finding": self.dominant_finding,
            "dominant_label": self.dominant_label,
            "deltas": dict(self.deltas),
            "indeterminate": self.indeterminate,
            "triggers": [t.as_dict() for t in self.triggers],
            "reasons": list(self.reasons),
            "thresholds": self.thresholds.as_dict(),
            "status": self.status,
            "degraded": self.degraded,
            "degraded_label": self.degraded_label,
            "requires_manual_write": self.requires_manual_write,
            "writeback_allowed": self.writeback_allowed,
            "model_description": self.model_description,
            "deterministic_verdict": self.deterministic_verdict,
            "deterministic_summary": self.deterministic_summary,
        }


def _ordered(triggers: Iterable[Trigger]) -> tuple[Trigger, ...]:
    """按展示优先级排序并去重（同一触发器只留首条，保留最早的明细）。"""
    seen: set[IndeterminateReason] = set()
    unique: list[Trigger] = []
    for trigger in triggers:
        if trigger.reason in seen:
            continue
        seen.add(trigger.reason)
        unique.append(trigger)
    rank = {reason: index for index, reason in enumerate(INDETERMINATE_REASON_ORDER)}
    return tuple(sorted(unique, key=lambda t: rank.get(t.reason, len(rank))))


def _reason_of(code: ReasonCode) -> IndeterminateReason | None:
    if code in DISPLAY_CODES:
        return IndeterminateReason.DISPLAY_CONDITION_UNMET
    if code in GEOMETRY_CODES:
        return IndeterminateReason.GEOMETRY_OUT_OF_TOLERANCE
    return None


def evaluate_verdict(
    *,
    now_probabilities: Mapping[str, float] | None,
    prior_probabilities: Mapping[str, float] | None,
    thresholds: VerdictThresholds | None = None,
    prior_conclusion: str = "",
    comparability_codes: Sequence[ReasonCode] = (),
    model_ok: bool = True,
    model_error: str = "",
    model_description: str = "",
    deterministic_verdict: str = "",
    deterministic_summary: str = "",
    degraded: bool = False,
    skip_anchor_trigger: bool = False,
) -> VerdictOutcome:
    """跑五类触发器，返回统一结果对象。

    参数
    ----
    now_probabilities / prior_probabilities
        两次检查各自的 18 类 ``{征象: 概率}`` 结构化输出。
    prior_conclusion
        历史侧已入库的结论文本；为空即触发 ⑤。
    comparability_codes
        可比性六层判据的降级原因码；本模块只消费其中的显示条件与几何两类。
    model_ok / model_error
        模型是否可用（可达、超时或结构化校验通过）。不可用时触发 ④，
        此时**退回确定性结论**并标「待人工补写」，``verdict`` 仍为「无法判定」，
        ``status`` 仍停在「待医师确认」。
    deterministic_verdict / deterministic_summary
        像素路径等确定性工具已得出的结论与描述文本，模型不可用时随结果保留。
    model_description
        模型写的描述文本。**只落库展示，不参与也不得改变 ``verdict``**。
    skip_anchor_trigger
        仅供降级路径（模型不可达 / 超时 / 结构化校验失败）使用：此时概率向量
        根本不是「取不到锚点」而是「模型侧压根没给出」，④ 已经把原因说清了，
        再补一条 ⑤ 只会把归因指错（优先级更高的 ⑤ 会盖住模型故障的事实）。
        置 ``True`` 时**只抑制 ⑤**，其余四类触发器一条不少。
    """
    limits = thresholds or VerdictThresholds()
    triggers: list[Trigger] = []
    deltas: dict[str, float] = {}
    dominant_finding = ""
    dominant_delta = 0.0
    base_verdict = VERDICT_INDETERMINATE
    is_degraded = bool(degraded)

    # ⑤ 概率锚点 / 历史结论：缺哪一侧都判无法判定，不猜、不填 0。
    if not model_ok:
        triggers.append(
            Trigger(
                IndeterminateReason.MODEL_UNAVAILABLE,
                model_error or "模型不可达、超时或结构化校验未通过",
                layer="模型",
            )
        )
    try:
        delta = judge_probability_delta(now_probabilities, prior_probabilities)
    except ProbabilityVectorError as exc:
        if not skip_anchor_trigger:
            triggers.append(
                Trigger(
                    IndeterminateReason.MISSING_PRIOR_ANCHOR,
                    f"{exc.problem}：{exc}",
                    layer="概率锚点",
                )
            )
    else:
        deltas = delta.deltas
        dominant_finding = delta.dominant_finding
        dominant_delta = delta.dominant_delta
        base_verdict = delta.verdict(limits)
        if not str(prior_conclusion).strip():
            triggers.append(
                Trigger(
                    IndeterminateReason.MISSING_PRIOR_ANCHOR,
                    "历史侧无已入库结论",
                    layer="概率锚点",
                )
            )

    # ②③ 可比性降级原因码 → 触发器（几何越界仍出条目，只标降级）。
    for code in comparability_codes:
        reason = _reason_of(code)
        if reason is None:
            continue
        if reason is IndeterminateReason.GEOMETRY_OUT_OF_TOLERANCE:
            is_degraded = True
        triggers.append(Trigger(reason, detail=code.value, layer=code.layer))

    merged = _ordered(triggers)

    # ① 灰区：只有锚点可信且没有更硬的触发器时才算，避免重复报同一个原因。
    if not merged and base_verdict == VERDICT_INDETERMINATE:
        merged = _ordered(
            [
                Trigger(
                    IndeterminateReason.GRAY_ZONE,
                    f"|Δ|={abs(dominant_delta):.4f} 落在检测阈值 {limits.detection} "
                    f"± {float(limits.grey_band):.4f} 灰区内",
                    layer="概率锚点",
                )
            ]
        )

    verdict = VERDICT_INDETERMINATE if merged else base_verdict
    return VerdictOutcome(
        verdict=verdict,
        delta=round(dominant_delta, 6),
        dominant_finding=dominant_finding,
        dominant_label=FINDING_LABELS_ZH.get(dominant_finding, dominant_finding),
        deltas=deltas,
        triggers=merged,
        thresholds=limits,
        degraded=is_degraded,
        degraded_label=DEGRADED_LABEL if is_degraded else "",
        model_description=model_description,
        deterministic_verdict=deterministic_verdict,
        deterministic_summary=deterministic_summary,
    )


def missing_anchor_outcome(
    error: ProbabilityVectorError | BaseException,
    *,
    thresholds: VerdictThresholds | None = None,
) -> VerdictOutcome:
    """锚点校验失败时的统一出口：直接产出「无法判定」结果对象。

    与 :func:`evaluate_verdict` 内部那条触发分支同源，保证「锚点不可信」只有
    一条路径：判「无法判定」、状态停在「待医师确认」、``writeback_allowed``
    恒 ``False``，**不猜值、不填 0、不静默丢类**。
    """
    limits = thresholds or VerdictThresholds()
    problem = str(getattr(error, "problem", "") or ANCHOR_PROBLEM_MISSING_PRIOR)
    detail = f"{problem}：{error}"
    return VerdictOutcome(
        verdict=VERDICT_INDETERMINATE,
        deltas={},
        triggers=(
            Trigger(IndeterminateReason.MISSING_PRIOR_ANCHOR, detail, layer="概率锚点"),
        ),
        thresholds=limits,
    )


__all__ = [
    "DEGRADED_LABEL",
    "DISPLAY_CODES",
    "GEOMETRY_CODES",
    "INDETERMINATE_REASON_ORDER",
    "IndeterminateReason",
    "Trigger",
    "VerdictOutcome",
    "evaluate_verdict",
    "missing_anchor_outcome",
]