"""条目级一致性对账：概率向量 / 描述文本 / 判定结果三方核对（M2）。

问题在哪：判定方向由确定性代码给出（:mod:`cxrc.compare.delta`），模型只负责
改写描述文本。这条不变式靠**三处**约定维持，而约定本身没有落地点：

1. 模型输出的 18 类概率向量与代码读到的向量**未必同维**（多类、少类、拼错键名）；
2. 模型在描述文本里引用的征象**未必在锚点字典内**（自由措辞、自造简称）；
3. 模型文本里常出现**方向措辞**（"较前增多"/"较前减轻"），与代码判定的方向
   冲突时，医师看到的是文本，而不是代码——两头对不上，等于没有结论。

任一条对不上，这份条目就不该带着结论往下走。本模块把三方对账做成**确定性
关口**，返回**可枚举的不符原因码**（:class:`ReconcileCode`），任一不符即：

- 判定降级为 ``无法判定``（不猜、不填、不挑一个更轻的）；
- 描述文本替换为安全兜底文案，**原文完整保留在审计记录里**供内审回看；
- ``status`` 恒为「待医师确认」、``writeback_allowed`` 恒 ``False``——对账失败
  **不推进**条目状态，也不解锁回写。

与 :mod:`cxrc.sr.guardrails` 的分工：护栏管「文本里有没有诊断/治疗越界措辞」，
对账管「文本与向量、与判定是否自洽」；两者都只影响**能不能进报告**，都**不改**
判定方向，都走「一条决策一条审计记录」的口径。
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum

from ..compare.anchor import FINDING_KEYS, FINDING_LABELS_ZH
from ..compare.delta import (
    STATUS_PENDING_CONFIRMATION,
    VERDICT_CLEAR,
    VERDICT_CLEAR_REGRESSION,
    VERDICT_INDETERMINATE,
    VERDICT_NO_CHANGE,
    VERDICT_SLIGHT,
    VERDICT_SLIGHT_REGRESSION,
    VerdictThresholds,
    verdict_from_delta,
)

#: 对账不通过时替换描述文本的兜底文案（不含任何结论指向）
RECONCILE_FALLBACK_TEXT = "本次对比结论因条目一致性对账未通过不予给出，需放射科医师人工复核。"


class ReconcileCode(str, Enum):
    """条目级三方对账的不符原因码。枚举值即展示给医师的中文说法。"""

    MISSING_VECTORS = "概率向量缺失"
    DIMENSION_MISMATCH = "概率向量维度与锚点字典不符"
    UNKNOWN_FINDING = "描述文本引用了字典外征象"
    DOMINANT_NOT_REFERENCED = "描述文本未引用主导征象"
    VERDICT_CATEGORY_MISMATCH = "判定类别与概率差值档位不符"
    DIRECTION_CONFLICT = "文本方向与代码判定方向冲突"


#: 机器可读原因码（界面高亮、台账导出与审计落库共用这一份枚举，不写字面量）
RECONCILE_CODE_ORDER: tuple[str, ...] = tuple(code.name for code in ReconcileCode)

#: 判定类别 → 方向。三类方向口径互斥，文本方向与它冲突即报 ``DIRECTION_CONFLICT``。
_VERDICT_DIRECTION: dict[str, str] = {
    VERDICT_NO_CHANGE: "none",
    VERDICT_SLIGHT: "advance",
    VERDICT_CLEAR: "advance",
    VERDICT_SLIGHT_REGRESSION: "regress",
    VERDICT_CLEAR_REGRESSION: "regress",
}

#: 文本中的进展方向措辞。顺序即审计展示顺序，先命中先记录。
ADVANCE_MARKERS: tuple[str, ...] = (
    "新出现",
    "新增",
    "较前增多",
    "较前增加",
    "较前增大",
    "出现",
    "增大",
    "增加",
    "扩大",
    "增多",
    "加重",
    "进展",
)

#: 文本中的回退方向措辞
REGRESS_MARKERS: tuple[str, ...] = (
    "较前减少",
    "较前减轻",
    "较前缩小",
    "较前消失",
    "较前好转",
    "好转",
    "改善",
    "减轻",
    "缩小",
    "减少",
    "消失",
    "消退",
    "吸收",
)


def reconcile_code_text(code: str) -> str:
    """原因码 → 中文说法（给界面与台账直接显示，前端不另造映射表）。"""
    try:
        return ReconcileCode[code].value
    except KeyError:
        return ""


@dataclass(frozen=True)
class ReconcileFinding:
    """一条不符记录：哪个原因码、哪个字段、明细是什么。

    ``field`` 指向**出问题的那一侧**，内审按它回看：``deltas`` 是向量侧问题，
    ``description`` 是文本侧问题，``verdict`` 是判定侧问题。
    """

    code: ReconcileCode
    field: str
    detail: str

    @property
    def label(self) -> str:
        return self.code.value

    def as_dict(self) -> dict[str, str]:
        return {"code": self.code.name, "label": self.code.value, "field": self.field, "detail": self.detail}


@dataclass(frozen=True)
class ReconcileAuditRecord:
    """一次对账不通过的审计记录（一条决策一条记录）。

    ``original_description`` 保留**模型原文**，供内审回看模型到底写了什么；
    :data:`RECONCILE_FALLBACK_TEXT` 只用于对外展示，两者不混写。
    """

    audit_id: str
    item_id: str
    code_names: tuple[str, ...]
    code_labels: tuple[str, ...]
    details: tuple[str, ...]
    original_verdict: str
    fallback_verdict: str
    original_description: str
    final_description: str
    dominant_finding: str
    delta: float
    created_at: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "audit_id": self.audit_id,
            "item_id": self.item_id,
            "code_names": list(self.code_names),
            "code_labels": list(self.code_labels),
            "details": list(self.details),
            "original_verdict": self.original_verdict,
            "fallback_verdict": self.fallback_verdict,
            "original_description": self.original_description,
            "final_description": self.final_description,
            "dominant_finding": self.dominant_finding,
            "delta": self.delta,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class ReconcileOutcome:
    """对账结果。

    不变式：

    * ``verdict`` 在对账通过时等于确定性判定，在不通过时为 ``无法判定``；
    * ``status`` **恒**为「待医师确认」，``writeback_allowed`` **恒** ``False``；
    * ``description`` 只在对账通过时等于模型原文，否则为兜底文案，原文在审计里。
    """

    verdict: str
    status: str = STATUS_PENDING_CONFIRMATION
    description: str = ""
    original_description: str = ""
    original_verdict: str = ""
    findings: tuple[ReconcileFinding, ...] = ()
    audited: bool = False
    delta: float = 0.0
    dominant_finding: str = ""
    thresholds: VerdictThresholds = field(default_factory=VerdictThresholds)

    @property
    def consistent(self) -> bool:
        return not self.findings

    @property
    def indeterminate(self) -> bool:
        return self.verdict == VERDICT_INDETERMINATE

    @property
    def code_names(self) -> tuple[str, ...]:
        return tuple(f.code.name for f in self.findings)

    @property
    def reason_codes(self) -> tuple[str, ...]:
        """按 :data:`RECONCILE_CODE_ORDER` 排序的原因码（展示顺序稳定）。"""
        rank = {name: index for index, name in enumerate(RECONCILE_CODE_ORDER)}
        return tuple(sorted({f.code.name for f in self.findings}, key=lambda name: rank.get(name, len(rank))))

    @property
    def reason_text(self) -> str:
        if not self.findings:
            return ""
        return "；".join(f"[{f.code.name}] {f.label}（{f.detail}）" for f in self.findings)

    #: 对账失败**不解锁**回写；与 :class:`cxrc.compare.indeterminate.VerdictOutcome` 同口径
    writeback_allowed: bool = False
    requires_manual_write: bool = True

    def as_dict(self) -> dict[str, object]:
        return {
            "verdict": self.verdict,
            "status": self.status,
            "consistent": self.consistent,
            "indeterminate": self.indeterminate,
            "description": self.description,
            "original_verdict": self.original_verdict,
            "reason_codes": list(self.reason_codes),
            "reason_labels": [reconcile_code_text(c) for c in self.reason_codes],
            "reason_text": self.reason_text,
            "findings": [f.as_dict() for f in self.findings],
            "audited": self.audited,
            "delta": self.delta,
            "dominant_finding": self.dominant_finding,
            "writeback_allowed": self.writeback_allowed,
            "requires_manual_write": self.requires_manual_write,
        }


@dataclass(frozen=True)
class ReconcileInput:
    """一次对账的输入：向量侧、判定侧、文本侧三样，缺一不可。"""

    item_id: str = ""
    #: 18 类 Δ（键与 :data:`cxrc.compare.anchor.FINDING_KEYS` 同集合）
    deltas: Mapping[str, float] = field(default_factory=dict)
    #: 主导征象（|Δ| 最大的一类）
    dominant_finding: str = ""
    #: 带符号的主导 Δ
    delta: float = 0.0
    #: 确定性代码给出的判定（模型文本改不了它）
    verdict: str = ""
    #: 模型写的描述文本
    description: str = ""
    #: 模型文本引用到的征象键；为空串列表时不做「是否引用主导征象」的检查
    referenced_findings: Sequence[str] = ()
    thresholds: VerdictThresholds = field(default_factory=VerdictThresholds)


def _marker_hits(text: str, markers: Iterable[str]) -> tuple[str, ...]:
    return tuple(marker for marker in markers if marker in text)


def text_direction(text: str) -> tuple[str, ...]:
    """从描述文本里抽取它断言的方向。

    返回 ``()`` / ``("advance",)`` / ``("regress",)`` / 两者都有。
    两者都有不是「无法判断」，而是**文本自相矛盾**——照样按方向冲突处理。
    """
    if not text:
        return ()
    directions: list[str] = []
    if _marker_hits(text, ADVANCE_MARKERS):
        directions.append("advance")
    if _marker_hits(text, REGRESS_MARKERS):
        directions.append("regress")
    return tuple(directions)


def _check_dimensions(payload: ReconcileInput) -> ReconcileFinding | None:
    if not payload.deltas:
        return ReconcileFinding(
            ReconcileCode.MISSING_VECTORS, "deltas", "未提供 18 类概率差值向量，无法与判定对账"
        )
    provided = set(payload.deltas)
    expected = set(FINDING_KEYS)
    missing = sorted(expected - provided)
    unknown = sorted(provided - expected)
    if not missing and not unknown:
        return None
    parts: list[str] = []
    if missing:
        parts.append(f"缺 {len(missing)} 类：{'、'.join(missing[:3])}")
    if unknown:
        parts.append(f"多 {len(unknown)} 类：{'、'.join(unknown[:3])}")
    return ReconcileFinding(
        ReconcileCode.DIMENSION_MISMATCH,
        "deltas",
        f"期望 {len(expected)} 类（锚点字典），实际 {len(provided)} 类；" + "；".join(parts),
    )


def _check_referenced_findings(payload: ReconcileInput) -> list[ReconcileFinding]:
    findings: list[ReconcileFinding] = []
    referenced = tuple(payload.referenced_findings or ())
    unknown = [key for key in referenced if key not in FINDING_LABELS_ZH]
    if unknown:
        findings.append(
            ReconcileFinding(
                ReconcileCode.UNKNOWN_FINDING,
                "description",
                f"文本引用了锚点字典外的征象：{'、'.join(unknown[:3])}",
            )
        )
    # 模型明确列了引用集合却没提主导征象，说明文本与向量讲的不是同一件事
    if referenced and payload.dominant_finding and payload.dominant_finding not in referenced:
        label = FINDING_LABELS_ZH.get(payload.dominant_finding, payload.dominant_finding)
        findings.append(
            ReconcileFinding(
                ReconcileCode.DOMINANT_NOT_REFERENCED,
                "description",
                f"主导征象为「{label}」，文本引用集合中未出现",
            )
        )
    return findings


def _check_verdict_category(payload: ReconcileInput) -> ReconcileFinding | None:
    """判定类别必须与 |Δ| 落档一致。

    只在判定是**确定值**时校验：条目已经判「无法判定」时（如触发了灰区或
    锚点缺失），它本来就不等于 ``verdict_from_delta``，拿档位去比是比错的。
    """
    if payload.verdict not in _VERDICT_DIRECTION:
        return None
    if payload.verdict == VERDICT_INDETERMINATE:
        return None
    recomputed = verdict_from_delta(payload.delta, thresholds=payload.thresholds)
    if recomputed == payload.verdict:
        return None
    return ReconcileFinding(
        ReconcileCode.VERDICT_CATEGORY_MISMATCH,
        "verdict",
        f"|Δ|={abs(payload.delta):.4f} 按阈值 {payload.thresholds.near}/"
        f"{payload.thresholds.detection} 应判「{recomputed}」，实际标注「{payload.verdict}」",
    )


def _check_direction(payload: ReconcileInput) -> ReconcileFinding | None:
    """文本方向与代码判定方向是否冲突。

    判定已判「无法判定」时，文本**不得**再断言方向——那等于把「不给结论」
    又说成了结论，只是不写在判定列里。
    """
    directions = text_direction(payload.description)
    if not directions:
        return None
    expected = _VERDICT_DIRECTION.get(payload.verdict, "indeterminate")
    if len(directions) > 1:
        return ReconcileFinding(
            ReconcileCode.DIRECTION_CONFLICT,
            "description",
            "描述文本同时出现进展与回退措辞（"
            + "、".join(directions)
            + "），文本自相矛盾",
        )
    asserted = directions[0]
    if asserted != expected:
        label = "无明显变化" if expected == "none" else ("无法判定" if expected == "indeterminate" else expected)
        return ReconcileFinding(
            ReconcileCode.DIRECTION_CONFLICT,
            "description",
            f"代码判定「{payload.verdict}」不应有方向，文本却断言「{asserted}」"
            if expected in ("none", "indeterminate")
            else f"代码判定方向为「{label}」，文本却断言「{asserted}」",
        )
    return None


def reconcile_item(
    payload: ReconcileInput,
    *,
    audit_recorder: Callable[[ReconcileAuditRecord], None] | None = None,
    created_at: str = "",
    audit_id: str = "",
) -> ReconcileOutcome:
    """三方对账主入口。

    通过 → 原样保留确定性判定与模型文本；不通过 → 判定降级 ``无法判定``、
    文本换兜底文案、原文进审计。**任何分支都不推进条目状态**：
    ``status`` 恒为「待医师确认」，``writeback_allowed`` 恒 ``False``。
    """
    findings: list[ReconcileFinding] = []
    dimension = _check_dimensions(payload)
    if dimension is not None:
        findings.append(dimension)
    findings.extend(_check_referenced_findings(payload))
    category = _check_verdict_category(payload)
    if category is not None:
        findings.append(category)
    direction = _check_direction(payload)
    if direction is not None:
        findings.append(direction)

    ordered = tuple(sorted(findings, key=lambda f: RECONCILE_CODE_ORDER.index(f.code.name)))

    if not ordered:
        return ReconcileOutcome(
            verdict=payload.verdict,
            description=payload.description,
            original_description=payload.description,
            original_verdict=payload.verdict,
            delta=payload.delta,
            dominant_finding=payload.dominant_finding,
            thresholds=payload.thresholds,
        )

    record = ReconcileAuditRecord(
        audit_id=audit_id,
        item_id=payload.item_id,
        code_names=tuple(f.code.name for f in ordered),
        code_labels=tuple(f.code.value for f in ordered),
        details=tuple(f.detail for f in ordered),
        original_verdict=payload.verdict,
        fallback_verdict=VERDICT_INDETERMINATE,
        original_description=payload.description,
        final_description=RECONCILE_FALLBACK_TEXT,
        dominant_finding=payload.dominant_finding,
        delta=payload.delta,
        created_at=created_at,
    )
    if audit_recorder is not None:
        audit_recorder(record)

    return ReconcileOutcome(
        verdict=VERDICT_INDETERMINATE,
        description=RECONCILE_FALLBACK_TEXT,
        original_description=payload.description,
        original_verdict=payload.verdict,
        findings=ordered,
        audited=audit_recorder is not None,
        delta=payload.delta,
        dominant_finding=payload.dominant_finding,
        thresholds=payload.thresholds,
    )


def reconcile_batch(
    payloads: Iterable[ReconcileInput],
    *,
    audit_recorder: Callable[[ReconcileAuditRecord], None] | None = None,
    created_at: str = "",
) -> tuple[ReconcileOutcome, ...]:
    """批量对账（一个检查多帧多征象时用），逐条独立判定，不做加法。"""
    return tuple(
        reconcile_item(payload, audit_recorder=audit_recorder, created_at=created_at)
        for payload in payloads
    )


_CODE_PATTERN = re.compile(r"^" + "|".join(code.value for code in ReconcileCode) + "$")


def is_reconcile_code(value: str) -> bool:
    """原因码字面量校验（接口 / 界面下拉入参用，不接受表外的值）。"""
    return bool(_CODE_PATTERN.match(value))


__all__ = [
    "ADVANCE_MARKERS",
    "RECONCILE_CODE_ORDER",
    "RECONCILE_FALLBACK_TEXT",
    "REGRESS_MARKERS",
    "ReconcileAuditRecord",
    "ReconcileCode",
    "ReconcileFinding",
    "ReconcileInput",
    "ReconcileOutcome",
    "is_reconcile_code",
    "reconcile_batch",
    "reconcile_code_text",
    "reconcile_item",
    "text_direction",
]