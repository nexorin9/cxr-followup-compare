"""差异条目构造（确定性路径）。

两条判定路径，都由**确定性代码**定方向，模型只负责改写描述文本，
**无权改方向**：

A. 像素路径（本任务最小集，保留）：统一窗下前后两帧做像素差

    |delta| < near        → 无明显变化
    near ≤ |delta| < det  → 轻微变化
    |delta| ≥ det         → 明确变化

B. 概率锚点路径：18 类概率向量 → Δ = p_now − p_prior → 五值判定

    |Δ| < near                   → 无明显变化
    落在检测阈值灰区内            → 无法判定（安全等级）
    near ≤ |Δ| < det             → 轻微变化 / 轻微回退（按符号定方向）
    |Δ| ≥ det                    → 明确变化 / 明确回退

阈值取自环境变量 `COMPARE_NEAR_THRESHOLD` / `COMPARE_DETECTION_THRESHOLD`；
灰区半宽取 `COMPARE_GREY_BAND`，未配置时按 `COMPARE_GREY_BAND_RATIO`
（默认 0.10）乘检测阈值推导。三者配错一律在配置加载时报错，不会带着错阈值出结论。
五类「无法判定」触发器见 :mod:`cxrc.compare.indeterminate`。
"""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass

import numpy as np

from ..dicomweb.wado import Window
from .anchor import (
    ANCHOR_PROBLEM_INCOMPLETE,
    ANCHOR_PROBLEM_MISSING_PRIOR,
    ANCHOR_PROBLEM_NON_NUMERIC,
    ANCHOR_PROBLEM_OUT_OF_RANGE,
    ANCHOR_PROBLEM_UNKNOWN_FINDING,
    FINDING_KEYS,
    FINDING_LABELS_ZH,
    AnchorValidationError,
    validate_anchor,
)

#: 灰阶差视为「真的变了」的最小台阶（uint8 刻度上的 0-255）
PIXEL_DELTA_FLOOR = 24

#: 当前状态机：条目产出后一律停在「待医师确认」，未确认不写回
STATUS_PENDING_CONFIRMATION = "待医师确认"

VERDICT_NO_CHANGE = "无明显变化"
VERDICT_SLIGHT = "轻微变化"
VERDICT_CLEAR = "明确变化"


@dataclass(frozen=True)
class DifferenceItem:
    """一条结构化差异条目。字段与后续 SR TID 1500 编码一一对应。"""

    item_id: str
    idempotency_key: str
    accession_no: str
    now_study_uid: str
    now_series_uid: str
    now_sop_uid: str
    prior_study_uid: str
    prior_series_uid: str
    prior_sop_uid: str
    window_center: float
    window_width: float
    changed_pixel_ratio: float
    delta_score: float
    verdict: str
    summary: str
    status: str
    created_at: str
    #: 判「无法判定」的原因码（逗号分隔的机器可读码，见
    #: :data:`cxrc.compare.entry.REASON_CODE_BY_REASON`）；无触发时为空串。
    #: 与台账列一一对应，因此**不得**只在内存里加字段——加了不落库，
    #: 回放与台账对账就会丢原因码。
    reason_codes: str = ""
    #: 原因码的中文一行说明，与 ``reason_codes`` 同源同事务写入
    reason_text: str = ""

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def compute_delta(pixels_now: np.ndarray, pixels_prior: np.ndarray) -> tuple[float, float]:
    """返回 (变化像素占比, 归一化差异强度)。

    两侧必须同形（否则视为不可比，由调用方标「不可比-已降级」）。
    """
    if pixels_now.shape != pixels_prior.shape:
        raise ValueError(
            f"统一窗下两帧尺寸不一致，无法逐像素比较：{pixels_now.shape} vs {pixels_prior.shape}"
        )
    diff = np.abs(pixels_now.astype(np.int16) - pixels_prior.astype(np.int16))
    changed_ratio = float(np.count_nonzero(diff >= PIXEL_DELTA_FLOOR) / diff.size)
    intensity = float(diff.mean() / 255.0)
    return changed_ratio, intensity


def classify(delta_score: float, *, near: float, detection: float) -> str:
    """按阈值定方向（绝对值口径；回退方向由后续任务按概率向量符号判定）。"""
    score = abs(delta_score)
    if score < near:
        return VERDICT_NO_CHANGE
    if score < detection:
        return VERDICT_SLIGHT
    return VERDICT_CLEAR


def build_item(
    *,
    accession_no: str,
    now_study_uid: str,
    now_series_uid: str,
    now_sop_uid: str,
    prior_study_uid: str,
    prior_series_uid: str,
    prior_sop_uid: str,
    window: Window,
    pixels_now: np.ndarray,
    pixels_prior: np.ndarray,
    near_threshold: float,
    detection_threshold: float,
    tool_version: str = "compare-delta-0.1.0",
    created_at: str = "",
) -> DifferenceItem:
    """由两帧构造一条差异条目（确定性，不调模型）。"""
    changed_ratio, delta_score = compute_delta(pixels_now, pixels_prior)
    verdict = classify(delta_score, near=near_threshold, detection=detection_threshold)

    idempotency_key = "|".join(
        [now_study_uid, now_series_uid, tool_version]
    )
    item_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"cxrc-item:{idempotency_key}"))

    summary = (
        f"与历史胸片相比：变化像素占比 {changed_ratio * 100:.2f}%，"
        f"归一化差异强度 {delta_score:.4f}（阈值 轻微={near_threshold} 明确={detection_threshold}），"
        f"判定「{verdict}」。该结论为结构化差异提示，不含诊断或治疗建议，"
        f"须放射科医师核对前后两帧后确认。"
    )
    return DifferenceItem(
        item_id=item_id,
        idempotency_key=idempotency_key,
        accession_no=accession_no,
        now_study_uid=now_study_uid,
        now_series_uid=now_series_uid,
        now_sop_uid=now_sop_uid,
        prior_study_uid=prior_study_uid,
        prior_series_uid=prior_series_uid,
        prior_sop_uid=prior_sop_uid,
        window_center=round(window.center, 2),
        window_width=round(window.width, 2),
        changed_pixel_ratio=round(changed_ratio, 6),
        delta_score=round(delta_score, 6),
        verdict=verdict,
        summary=summary,
        status=STATUS_PENDING_CONFIRMATION,
        created_at=created_at,
    )


def fingerprint(item: DifferenceItem) -> str:
    """条目指纹：供「同一幂等键重跑得到同一结论」校验。"""
    payload = "|".join(
        [
            item.accession_no,
            item.now_series_uid,
            item.prior_series_uid,
            f"{item.delta_score:.6f}",
            item.verdict,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# 概率锚点路径：18 类概率向量 → Δ → 五值判定
# ---------------------------------------------------------------------------

#: 18 类征象字典与锚点校验的真源在 :mod:`cxrc.compare.anchor`；本模块只做
#: Δ 与五值判定，字典常量在此转出以保持既有调用方（模型网关、界面层）不变。

#: 五值判定取值（第四、五项为「回退」方向，即 Δ 为负）
VERDICT_SLIGHT_REGRESSION = "轻微回退"
VERDICT_CLEAR_REGRESSION = "明确回退"

#: 安全等级：触发任一「无法判定」触发器即落到该取值
VERDICT_INDETERMINATE = "无法判定"

#: 灰区半宽 = 检测阈值 × 该比例；默认 0.20 → 0.02
GREY_BAND_RATIO = 0.10

#: 灰区边界比较的容差。灰区含边界，而 0.20-0.02 在二进制浮点下是
#: 0.020000000000000018，不留容差会把边界值判到区外——安全等级不可反向。
GREY_ZONE_EPSILON = 1e-9

#: 锚点不可用的具体问题（供「无法判定」入口附原因），真源见
#: :mod:`cxrc.compare.anchor` 的可枚举原因码表。


#: 锚点校验异常的历史名称保留为别名（同一类异常，上层 ``except`` 无需改动）。
ProbabilityVectorError = AnchorValidationError


@dataclass(frozen=True)
class VerdictThresholds:
    """五值判定阈值。全部可配，不写死在判定分支里。"""

    near: float = 0.05
    detection: float = 0.20
    #: 检测阈值两侧的灰区半宽；``None`` 时按 ``detection * GREY_BAND_RATIO`` 推导
    grey_band: float | None = None

    def __post_init__(self) -> None:
        if not (0.0 <= self.near < self.detection):
            raise ValueError(f"阈值须满足 0 ≤ near < detection，收到 near={self.near} detection={self.detection}")
        if self.grey_band is None:
            object.__setattr__(self, "grey_band", round(self.detection * GREY_BAND_RATIO, 6))
        elif self.grey_band < 0:
            raise ValueError(f"灰区半宽不得为负，收到 {self.grey_band}")
        elif self.grey_band >= self.detection:
            raise ValueError(f"灰区半宽须小于检测阈值，收到 {self.grey_band} / {self.detection}")

    @classmethod
    def from_config(cls, config) -> "VerdictThresholds":
        """从 :class:`cxrc.config.Config` 取近端/检测阈值与灰区半宽。

        灰区优先取显式配置的 ``COMPARE_GREY_BAND``；未配置时按
        ``COMPARE_GREY_BAND_RATIO × 检测阈值`` 推导。两条路径都不合法时
        退回默认比例——配置层已在启动时校验过，这里只做防御。
        """
        detection = float(getattr(config, "compare_detection_threshold", 0.20))
        ratio = float(getattr(config, "compare_grey_band_ratio", GREY_BAND_RATIO))
        grey_band = getattr(config, "compare_grey_band", None)
        if grey_band is None:
            grey_band = round(detection * (ratio if 0.0 <= ratio < 1.0 else GREY_BAND_RATIO), 6)
        return cls(
            near=float(getattr(config, "compare_near_threshold", 0.05)),
            detection=detection,
            grey_band=float(grey_band),
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "near": self.near,
            "detection": self.detection,
            "grey_band": float(self.grey_band),
        }


def in_grey_zone(delta: float, *, thresholds: VerdictThresholds) -> bool:
    """Δ 是否落在检测阈值灰区内（含两侧边界）。

    灰区内 |Δ| 与检测阈值只差半个灰区宽，「轻微」与「明确」一念之差，
    属安全等级，必须判「无法判定」而不是硬选一档。
    """
    return abs(abs(delta) - thresholds.detection) <= float(thresholds.grey_band or 0.0) + GREY_ZONE_EPSILON


def verdict_from_delta(delta: float, *, thresholds: VerdictThresholds) -> str:
    """五值判定：方向由 Δ 的符号与绝对值档位共同决定，纯确定性。

    模型的描述文本**不能**改变本函数的返回值。
    """
    score = abs(delta)
    if score < thresholds.near:
        return VERDICT_NO_CHANGE
    if in_grey_zone(delta, thresholds=thresholds):
        return VERDICT_INDETERMINATE
    if score < thresholds.detection:
        return VERDICT_SLIGHT if delta >= 0 else VERDICT_SLIGHT_REGRESSION
    return VERDICT_CLEAR if delta >= 0 else VERDICT_CLEAR_REGRESSION


def _as_vector(raw: object, *, side: str) -> dict[str, float]:
    """校验并归一化一侧的 18 类概率向量。

    校验真源在 :func:`cxrc.compare.anchor.validate_anchor`（定长、取值域、
    缺类、重复类、未知征象），本函数只取回 ``{征象: 概率}`` 供 Δ 计算。
    """
    return validate_anchor(raw, side=side).as_mapping()


def probability_delta(
    now_probabilities: Mapping[str, float] | None,
    prior_probabilities: Mapping[str, float] | None,
) -> dict[str, float]:
    """Δ = p_now − p_prior（18 类逐项差值，保留符号）。"""
    now = _as_vector(now_probabilities, side="本次")
    prior = _as_vector(prior_probabilities, side="历史")
    return {key: round(now[key] - prior[key], 6) for key in FINDING_KEYS}


def dominant_delta(deltas: Mapping[str, float]) -> tuple[str, float]:
    """取绝对差值最大的那一类作为判定依据；并列时按规范顺序取靠前者。"""
    best_key = FINDING_KEYS[0]
    best_value = 0.0
    for key in FINDING_KEYS:
        value = float(deltas.get(key, 0.0))
        if abs(value) > abs(best_value) or (abs(value) == abs(best_value) and key < best_key):
            best_key, best_value = key, value
    return best_key, best_value


@dataclass(frozen=True)
class ProbabilityDelta:
    """一次 18 类概率差值的结果。判定方向只由 :meth:`verdict` 给出。"""

    deltas: dict[str, float]
    dominant_finding: str
    dominant_delta: float

    @property
    def dominant_label(self) -> str:
        return FINDING_LABELS_ZH.get(self.dominant_finding, self.dominant_finding)

    def verdict(self, thresholds: VerdictThresholds) -> str:
        return verdict_from_delta(self.dominant_delta, thresholds=thresholds)

    def as_dict(self) -> dict[str, object]:
        return {
            "deltas": dict(self.deltas),
            "dominant_finding": self.dominant_finding,
            "dominant_label": self.dominant_label,
            "dominant_delta": self.dominant_delta,
        }


def judge_probability_delta(
    now_probabilities: Mapping[str, float] | None,
    prior_probabilities: Mapping[str, float] | None,
) -> ProbabilityDelta:
    """把两次检查的 18 类概率向量压成「一类主导 + 一个带符号 Δ」。"""
    deltas = probability_delta(now_probabilities, prior_probabilities)
    key, value = dominant_delta(deltas)
    return ProbabilityDelta(deltas=deltas, dominant_finding=key, dominant_delta=value)


__all__ = [
    "DifferenceItem",
    "build_item",
    "classify",
    "compute_delta",
    "fingerprint",
    "STATUS_PENDING_CONFIRMATION",
    "VERDICT_CLEAR",
    "VERDICT_SLIGHT",
    "VERDICT_NO_CHANGE",
    "VERDICT_CLEAR_REGRESSION",
    "VERDICT_SLIGHT_REGRESSION",
    "VERDICT_INDETERMINATE",
    "PIXEL_DELTA_FLOOR",
    "FINDING_KEYS",
    "FINDING_LABELS_ZH",
    "GREY_BAND_RATIO",
    "GREY_ZONE_EPSILON",
    "ANCHOR_PROBLEM_MISSING_PRIOR",
    "ANCHOR_PROBLEM_UNKNOWN_FINDING",
    "ANCHOR_PROBLEM_INCOMPLETE",
    "ANCHOR_PROBLEM_OUT_OF_RANGE",
    "ANCHOR_PROBLEM_NON_NUMERIC",
    "ProbabilityVectorError",
    "ProbabilityDelta",
    "VerdictThresholds",
    "dominant_delta",
    "in_grey_zone",
    "judge_probability_delta",
    "probability_delta",
    "verdict_from_delta",
]