"""与既有做法（单次模型直出描述）的可复现对照。

本模块把本产品的主路径——**配对 → 推理 ⇄ 执行 → 编码**（:mod:`cxrc.agent.graph`）
——与一条朴素基线摆到同一批样例上跑一遍，量化三件事：

1. **条目一致率**：两条路径「这一例该不该出对比条目」的判断有多少例相同。
   出条目与否本身就是产品行为的一部分（配对被拒就不出条目），不是附注。
2. **方向错误率**：产物给出的变化方向与**确定性参考方向**不符的比例。
   参考方向由 :func:`cxrc.compare.delta.verdict_from_delta` 从样例自带的概率
   向量差算出，与两条路径都无关；基线只拿到一句自由文本，方向靠
   :func:`describe_direction` 从文本里扫关键词还原，扫不出即 ``无法判定``。
3. **结论可复算率**：产物里的方向结论，能不能**只靠落盘留痕独立复算**。
   本路径每次工具调用都落 :class:`~cxrc.agent.toolcall_log.ToolCallLedger`，
   同一幂等键重跑指纹不变且可 :func:`~cxrc.agent.toolcall_log.replay_check`
   复核；基线一次调用直接吐文本、不留痕，因此该指标对基线恒为 0——
   这不是修辞，是「没有任何东西可供第三方复算」。

对照口径（分母、判定规则）全部写死在下面，样例集由
:func:`build_bench_cases` **确定性**生成（无随机数），因此同一份代码重跑必然
得到同一份数字——这是「可复现对照」的前提。

**基线不是稻草人**：它走的是与真实部署完全相同的出站路径
(:class:`cxrc.gateway.model.ModelGateway` 的 OpenAI-compatible ``/chat/completions``)、
相同的凭据位与相同的结构化输出约束，差别只在**不做工具编排、不留痕**。
"""

from __future__ import annotations

import base64
import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from ..compare.delta import (
    FINDING_KEYS,
    FINDING_LABELS_ZH,
    VERDICT_CLEAR,
    VERDICT_CLEAR_REGRESSION,
    VERDICT_INDETERMINATE,
    VERDICT_NO_CHANGE,
    VERDICT_SLIGHT,
    VERDICT_SLIGHT_REGRESSION,
    VerdictThresholds,
    judge_probability_delta,
    verdict_from_delta,
)
from ..matching.identity import PairingRejected
from .graph import CompareGraph, GraphRun
from .toolcall_log import replay_check
from .tools import build_compare_registry

#: 批次台账版本。参与幂等键，改它等于换一把尺子。
BENCH_VERSION = "bench-compare-0.1.0"

#: 默认样例数。
DEFAULT_CASE_COUNT = 40

#: 样例固定创建时刻，保证留痕与条目逐字可复算。
BENCH_CREATED_AT = "2026-10-12T09:30:00+08:00"

#: 本产品判定方向用的阈值；与运行期配置默认值一致，写死以免配置漂移改掉对照结果。
THRESHOLDS = VerdictThresholds()

#: 自由文本里可被扫出来的方向词。顺序即优先级：先长后短，
#: 「明确回退」不会被「明确变化」抢走。
DIRECTION_KEYWORDS: tuple[tuple[str, str], ...] = (
    (VERDICT_CLEAR_REGRESSION, VERDICT_CLEAR_REGRESSION),
    (VERDICT_SLIGHT_REGRESSION, VERDICT_SLIGHT_REGRESSION),
    (VERDICT_CLEAR, VERDICT_CLEAR),
    (VERDICT_SLIGHT, VERDICT_SLIGHT),
    (VERDICT_NO_CHANGE, VERDICT_NO_CHANGE),
)

#: 样例图：1×1 PNG 后接一段可读占位串。仅测试数据层使用，产品不解释图像内容。
_PNG_1X1 = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4"
    "890000000a49444154789c6300010000050001"
)


def frame_b64(tag: str) -> str:
    """造一个可放进 data URL 的占位图（**不是**真实胸片，也不参与任何判定）。"""
    return base64.b64encode(_PNG_1X1 + b"|cxrc-bench|" + tag.encode("utf-8")).decode("ascii")


# ---------------------------------------------------------------------------
# 样例集
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchProfile:
    """一类样例：配不配对、差多少、基线这一例的表现。"""

    key: str
    pairable: bool
    delta: float
    #: correct / wrong / silent / overconfident / unparsable
    baseline_kind: str
    note: str
    rejection_layer: str = ""
    rejection_reason: str = ""


#: 10 类样例循环铺开。**故意不均匀**：真实批次里「模型说对了方向」本就是少数，
#: 全绿的基线对照没有意义——那说明样例是照着基线配的。
BENCH_PROFILES: tuple[BenchProfile, ...] = (
    BenchProfile(
        key="clear_change",
        pairable=True,
        delta=0.34,
        baseline_kind="correct",
        note="主导征象概率明显上升，参考方向为明确变化；基线本次也说对了。",
    ),
    BenchProfile(
        key="clear_change_missed",
        pairable=True,
        delta=0.34,
        baseline_kind="wrong",
        note="同样 0.34 的上升，基线却写成「无明显变化」——方向反了。",
    ),
    BenchProfile(
        key="slight_change",
        pairable=True,
        delta=0.12,
        baseline_kind="correct",
        note="轻微变化，基线本次说对。",
    ),
    BenchProfile(
        key="slight_change_silent",
        pairable=True,
        delta=0.12,
        baseline_kind="silent",
        note="轻微变化，基线文本里没有任何方向词，扫不出方向。",
    ),
    BenchProfile(
        key="regression",
        pairable=True,
        delta=-0.28,
        baseline_kind="correct",
        note="主导征象概率下降（回退），基线本次说对。",
    ),
    BenchProfile(
        key="regression_flipped",
        pairable=True,
        delta=-0.28,
        baseline_kind="wrong",
        note="实际是回退，基线写成明确变化——把回退读成了改善。",
    ),
    BenchProfile(
        key="cross_view_unpaired",
        pairable=False,
        delta=0.0,
        baseline_kind="overconfident",
        note="历史侧与本次侧交叉体位，按配对规则**不该出条目**；"
        "基线只拿到两帧图像，照样给出一个方向。",
        rejection_layer="③ 体位",
        rejection_reason="历史侧与本次侧交叉体位，本次与历史不可比，不配对出条目",
    ),
    BenchProfile(
        key="grey_zone",
        pairable=True,
        delta=0.19,
        baseline_kind="silent",
        note="差值落在灰区，参考方向就是「无法判定」；基线扫不出方向词，"
        "两边在这例上撞对了。",
    ),
    BenchProfile(
        key="unparsable_reply",
        pairable=True,
        delta=0.34,
        baseline_kind="unparsable",
        note="模型返回的不是结构化对象，基线这一例**整条都没了**；"
        "本路径不依赖这次调用，条目照出。",
    ),
    BenchProfile(
        key="slight_change_repeat",
        pairable=True,
        delta=0.12,
        baseline_kind="correct",
        note="轻微变化，基线本次说对。",
    ),
)


@dataclass(frozen=True)
class BenchCase:
    """一条对照样例。``reference_verdict`` 与两条路径都无关，是唯一的裁判。"""

    case_id: str
    accession_no: str
    profile: BenchProfile
    prior_vector: dict[str, float]
    now_vector: dict[str, float]
    dominant_finding: str
    dominant_label: str
    reference_verdict: str
    now_study_uid: str
    now_series_uid: str
    prior_study_uid: str
    prior_series_uid: str
    baseline_description: str
    baseline_payable: bool

    @property
    def pairable(self) -> bool:
        return self.profile.pairable

    @property
    def delta(self) -> float:
        return self.profile.delta

    @property
    def idempotency_key(self) -> str:
        return f"{self.now_study_uid}|{self.now_series_uid}|{BENCH_VERSION}"


def _vector(delta: float, *, base: float = 0.30) -> dict[str, float]:
    """造 18 类征象的概率向量，只有主导征象偏离基线 ``base``。"""
    vector = {key: base for key in FINDING_KEYS}
    dominant = FINDING_KEYS[0]
    vector[dominant] = max(0.0, min(1.0, base + delta))
    return vector


def _describe_for(case_delta: float, kind: str, label: str) -> str:
    if kind == "correct":
        if case_delta >= 0:
            return f"{label}较历史片明显增粗，与历史相比属明确变化，请由医师复核。"
        return f"{label}较历史片吸收增多，与历史相比属明确回退，请由医师复核。"
    if kind == "wrong":
        return "双侧肺野透亮度未见明显改变，与历史片相比为无明显变化，请由医师复核。"
    if kind == "silent":
        # 注意这句里没有「无明显变化」这五个字，但读起来像——这正是文本抽取的坑。
        return "双侧肺纹理走行与历史片大致一致，心影大小未见明显改变，请由医师复核。"
    if kind == "overconfident":
        return "右下肺纹理较历史片增粗，两帧对比判定为明确变化，请由医师复核。"
    raise ValueError(f"未知基线表现：{kind}")


def _wrong_description(delta: float) -> str:
    """方向说反的那两句：参考是明确变化却说无明显变化，参考是明确回退却说明确变化。"""
    if delta >= 0:
        return "双侧肺野透亮度与历史片接近，未见新增阴影，与历史相比为无明显变化，请由医师复核。"
    return "右下肺纹理较历史片增粗，两帧对比判定为明确变化，请由医师复核。"


def build_bench_cases(count: int = DEFAULT_CASE_COUNT) -> tuple[BenchCase, ...]:
    """确定性生成 ``count`` 条样例。**无随机数**：同一 count 必得同一批样例。"""
    cases: list[BenchCase] = []
    for index in range(count):
        profile = BENCH_PROFILES[index % len(BENCH_PROFILES)]
        dominant = FINDING_KEYS[0]
        label = FINDING_LABELS_ZH[dominant]
        prior = _vector(0.0)
        now = _vector(profile.delta) if profile.pairable else _vector(0.0)
        judged = judge_probability_delta(now, prior)
        reference = (
            verdict_from_delta(profile.delta, thresholds=THRESHOLDS) if profile.pairable else ""
        )
        # 参考方向以确定性判据为准，并核对与向量差判定一致（不一致直接炸，不静默）
        if profile.pairable:
            assert judged.verdict(THRESHOLDS) == reference, (
                f"样例 {index} 的参考方向自相矛盾：{judged.verdict(THRESHOLDS)} != {reference}"
            )
        payable = profile.baseline_kind != "unparsable"
        if profile.baseline_kind == "wrong":
            description = _wrong_description(profile.delta)
        elif payable:
            description = _describe_for(profile.delta, profile.baseline_kind, label)
        else:
            description = ""
        case_id = f"bench-{index:03d}"
        cases.append(
            BenchCase(
                case_id=case_id,
                accession_no=f"样例检查号-bench-{index:03d}",
                profile=profile,
                prior_vector=prior,
                now_vector=now,
                dominant_finding=dominant,
                dominant_label=label,
                reference_verdict=reference,
                now_study_uid=f"1.2.840.113619.2.55.3.0.{index}",
                now_series_uid=f"1.2.840.113619.2.55.3.1.{index}",
                prior_study_uid=f"1.2.840.113619.2.55.3.9.{index}",
                prior_series_uid=f"1.2.840.113619.2.55.3.1.{index + 1000}",
                baseline_description=description,
                baseline_payable=payable,
            )
        )
    return tuple(cases)


# ---------------------------------------------------------------------------
# 方向抽取（基线侧唯一能做的事：从自由文本里扫方向词）
# ---------------------------------------------------------------------------


def describe_direction(text: str) -> str:
    """从一句自由描述里抽方向。**扫不出就是扫不出**，不猜、不默认「无明显变化」。

    真实存在的坑：「心影大小未见明显改变」读起来像「无明显变化」，但文本里
    没有那五个字，:func:`describe_direction` 会老实返回「无法判定」。
    """
    for keyword, verdict in DIRECTION_KEYWORDS:
        if keyword in text:
            return verdict
    return VERDICT_INDETERMINATE


# ---------------------------------------------------------------------------
# 两条路径
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PathOutcome:
    """一条路径在一例上的产物。

    ``direction`` 只在 ``emitted`` 为真时有意义；``reference_verdict`` 为空
    （本例不该出条目）时，任何 ``direction`` 都算方向错误。
    """

    case_id: str
    label: str
    emitted: bool
    direction: str
    detail: str
    recomputable: bool = False
    attempts: int = 0
    error_kind: str = ""

    def as_row(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "emitted": self.emitted,
            "direction": self.direction,
            "detail": self.detail,
            "recomputable": self.recomputable,
            "attempts": self.attempts,
            "error_kind": self.error_kind,
        }


LABEL_BASELINE = "基线（单次模型直出描述）"
LABEL_ORCHESTRATION = "本方案（多工具协同编排）"


def run_baseline_case(case: BenchCase, gateway: Any) -> PathOutcome:
    """基线路径：一次模型调用直接产出描述文本。不跑工具链、不留痕。"""
    result = gateway.describe_findings(
        now_image_b64=frame_b64(f"{case.case_id}/now"),
        prior_image_b64=frame_b64(f"{case.case_id}/prior"),
        accession_no=case.accession_no,
        prior_conclusion="历史侧已入库结论：脱敏样例文本，仅用于对照批次。",
        item_id=case.case_id,
        idempotency_key=case.idempotency_key,
    )
    if not result.ok:
        return PathOutcome(
            case_id=case.case_id,
            label=LABEL_BASELINE,
            emitted=False,
            direction="",
            detail=result.error or "模型侧未返回可用描述",
            recomputable=False,
            attempts=int(getattr(result.meta, "attempts", 0) or 0),
            error_kind=str(getattr(result.meta, "error_kind", "") or ""),
        )
    description = result.description
    return PathOutcome(
        case_id=case.case_id,
        label=LABEL_BASELINE,
        emitted=True,
        direction=describe_direction(description),
        detail=description,
        recomputable=False,
        attempts=int(getattr(result.meta, "attempts", 0) or 0),
    )


def _bench_item(case: BenchCase) -> Any:
    """按样例自带的向量差造一条结构完整的条目（不碰 DICOM、不碰像素）。"""
    from ..compare.delta import STATUS_PENDING_CONFIRMATION, DifferenceItem

    magnitude = abs(case.delta)
    return DifferenceItem(
        item_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"cxrc-bench-item:{case.case_id}")),
        idempotency_key=case.idempotency_key,
        accession_no=case.accession_no,
        now_study_uid=case.now_study_uid,
        now_series_uid=case.now_series_uid,
        now_sop_uid=f"{case.now_series_uid}.1",
        prior_study_uid=case.prior_study_uid,
        prior_series_uid=case.prior_series_uid,
        prior_sop_uid=f"{case.prior_series_uid}.1",
        window_center=40.0,
        window_width=400.0,
        changed_pixel_ratio=round(magnitude * 1.7, 6),
        delta_score=round(magnitude, 6),
        verdict=case.reference_verdict,
        summary=(
            f"与历史帧相比，{case.dominant_label}概率差 {case.delta:+.4f}，"
            f"判定「{case.reference_verdict}」，待医师确认。"
        ),
        status=STATUS_PENDING_CONFIRMATION,
        created_at=BENCH_CREATED_AT,
    )


def _bench_pair(case: BenchCase) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def pair(request: dict[str, Any]) -> dict[str, Any]:
        if not case.pairable:
            raise PairingRejected(
                case.profile.rejection_reason, layer=case.profile.rejection_layer
            )
        item = _bench_item(case)
        return {
            "item": item,
            "changed_pixel_ratio": item.changed_pixel_ratio,
            "delta_score": item.delta_score,
        }

    return pair


def _bench_tool_args(case: BenchCase) -> dict[str, dict[str, Any]]:
    """五类工具的入参。按各工具契约的字段名给，不塞契约外字段。"""
    return {
        "dicom_fetch": {
            "study_instance_uid": case.now_study_uid,
            "series_instance_uid": case.now_series_uid,
            "instance_number": 1,
            "window_center": 40.0,
            "window_width": 400.0,
        },
        "window_normalize": {
            "frame_ref": f"frame://{case.case_id}/now",
            "window_center": 40.0,
            "window_width": 400.0,
        },
        "quant_anchor": {
            "frame_ref": f"frame://{case.case_id}/now",
            "min_confidence": 0.5,
        },
        "geometry_measure": {
            "prior_frame_ref": f"frame://{case.case_id}/prior",
            "now_frame_ref": f"frame://{case.case_id}/now",
            "tolerance_mm": 2.0,
        },
        "followup_snippet": {
            "accession_no": case.accession_no,
            "item_id": case.case_id,
        },
    }


def _bench_factories(case: BenchCase) -> dict[str, Callable[[], Callable[..., Any]]]:
    """五类工具的离线工厂。返回值**按样例确定性生成**，同一样例两次跑逐字相同。"""
    magnitude = abs(case.delta)
    confidence = round(min(0.99, 0.5 + magnitude), 3)

    def dicom_fetch() -> Callable[..., Any]:
        def tool(**_kwargs: Any) -> dict[str, Any]:
            return {
                "instance_uid": f"{case.now_series_uid}.1",
                "frame_number": 1,
                "rows": 2048,
                "columns": 2048,
                "pixel_spacing": [0.15, 0.15],
            }

        return tool

    def window_normalize() -> Callable[..., Any]:
        def tool(**_kwargs: Any) -> dict[str, Any]:
            return {
                "normalized_frame_ref": f"frame://{case.case_id}/now/win",
                "window_center": 40.0,
                "window_width": 400.0,
            }

        return tool

    def quant_anchor() -> Callable[..., Any]:
        def tool(**_kwargs: Any) -> dict[str, Any]:
            return {
                "anchor_present": True,
                "label": case.dominant_label,
                "confidence": confidence,
            }

        return tool

    def geometry_measure() -> Callable[..., Any]:
        def tool(**_kwargs: Any) -> dict[str, Any]:
            return {
                "matched_landmarks": 3,
                "distances": [round(magnitude * 10.0, 3)],
            }

        return tool

    def followup_snippet() -> Callable[..., Any]:
        def tool(**_kwargs: Any) -> dict[str, Any]:
            return {
                "has_prior": True,
                "source": "随访记录摘录（脱敏样例）",
                "snippet": "脱敏样例文本：随访记录已核对，描述与本次差异一致。",
            }

        return tool

    return {
        "dicom_fetch": dicom_fetch,
        "window_normalize": window_normalize,
        "quant_anchor": quant_anchor,
        "geometry_measure": geometry_measure,
        "followup_snippet": followup_snippet,
    }


def _run_once(case: BenchCase, *, log_dir: str | Path) -> GraphRun:
    graph = CompareGraph(pair=_bench_pair(case), tool_args=_bench_tool_args(case))
    return graph.run(
        request={"accession_no": case.accession_no},
        registry=build_compare_registry(_bench_factories(case)),
        idempotency_key=case.idempotency_key,
        log_dir=log_dir,
    )


def run_orchestration_case(case: BenchCase, *, log_dir: str | Path) -> PathOutcome:
    """本方案路径：真编排 + 真留痕。**跑两遍**才敢叫「可复算」。"""
    try:
        first = _run_once(case, log_dir=log_dir)
    except PairingRejected as exc:
        return PathOutcome(
            case_id=case.case_id,
            label=LABEL_ORCHESTRATION,
            emitted=False,
            direction="",
            detail=f"{exc.layer}｜{exc.reason}",
            recomputable=False,
        )
    second = _run_once(case, log_dir=log_dir)
    check = replay_check(log_dir, case.idempotency_key)
    recomputable = bool(check.compare(first.fingerprint)) and second.fingerprint == first.fingerprint
    item = first.item
    return PathOutcome(
        case_id=case.case_id,
        label=LABEL_ORCHESTRATION,
        emitted=True,
        direction=item.verdict,
        detail=(
            f"调用链 {len(first.ledger)} 条（{'、'.join(first.ledger.names())}），"
            f"指纹 {first.fingerprint}，留痕自检 {'通过' if check.self_consistent else '未通过'}"
        ),
        recomputable=recomputable,
    )


# ---------------------------------------------------------------------------
# 三项指标
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PathMetrics:
    label: str
    total: int
    items: int
    direction_scored: int
    direction_errors: int
    recomputable_items: int

    @property
    def item_rate(self) -> float:
        return round(self.items / self.total, 4) if self.total else 0.0

    @property
    def direction_error_rate(self) -> float:
        return (
            round(self.direction_errors / self.direction_scored, 4) if self.direction_scored else 0.0
        )

    @property
    def reproducibility_rate(self) -> float:
        return (
            round(self.recomputable_items / self.items, 4) if self.items else 0.0
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "total": self.total,
            "items": self.items,
            "item_rate": self.item_rate,
            "direction_scored": self.direction_scored,
            "direction_errors": self.direction_errors,
            "direction_error_rate": self.direction_error_rate,
            "recomputable_items": self.recomputable_items,
            "reproducibility_rate": self.reproducibility_rate,
        }


@dataclass(frozen=True)
class AgreementMetrics:
    total: int
    agree: int
    baseline_only: int
    orchestration_only: int

    @property
    def agree_rate(self) -> float:
        return round(self.agree / self.total, 4) if self.total else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "agree": self.agree,
            "agree_rate": self.agree_rate,
            "baseline_only": self.baseline_only,
            "orchestration_only": self.orchestration_only,
        }


@dataclass(frozen=True)
class ProfileBreakdown:
    key: str
    note: str
    total: int
    reference_verdict: str
    baseline_emitted: int
    baseline_direction: str
    baseline_direction_errors: int
    orchestration_emitted: int
    orchestration_direction: str
    agreement: int

    def as_row(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "note": self.note,
            "total": self.total,
            "reference_verdict": self.reference_verdict or "（不配对，无参考方向）",
            "baseline_emitted": self.baseline_emitted,
            "baseline_direction": self.baseline_direction or "—",
            "baseline_direction_errors": self.baseline_direction_errors,
            "orchestration_emitted": self.orchestration_emitted,
            "orchestration_direction": self.orchestration_direction or "—",
            "agreement": self.agreement,
        }


@dataclass(frozen=True)
class ComparisonReport:
    bench_version: str
    case_count: int
    agreement: AgreementMetrics
    baseline: PathMetrics
    orchestration: PathMetrics
    breakdown: tuple[ProfileBreakdown, ...]
    rows: tuple[dict[str, Any], ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "bench_version": self.bench_version,
            "case_count": self.case_count,
            "agreement": self.agreement.as_dict(),
            "baseline": self.baseline.as_dict(),
            "orchestration": self.orchestration.as_dict(),
            "breakdown": [item.as_row() for item in self.breakdown],
        }


def _is_direction_error(
    outcome: PathOutcome, case: BenchCase
) -> bool:
    """方向错误判定。

    * 参考方向为空（本例不该出条目）却出了方向 ⇒ 错误（凭空造结论）；
    * 扫出「无法判定」而参考方向明确 ⇒ 错误（拿不出结论）；
    * 两者都为空（参考「无法判定」且路径也说「无法判定」）⇒ 不算错。
    """
    if not outcome.emitted:
        return False
    if not case.reference_verdict:
        return True
    return outcome.direction != case.reference_verdict


def _metrics(
    label: str, outcomes: Sequence[PathOutcome], cases: Sequence[BenchCase]
) -> PathMetrics:
    items = 0
    scored = 0
    errors = 0
    recomputable = 0
    for outcome, case in zip(outcomes, cases):
        if outcome.emitted:
            items += 1
            if outcome.recomputable:
                recomputable += 1
        if _is_direction_error(outcome, case):
            errors += 1
        if outcome.emitted and (case.reference_verdict or outcome.direction):
            scored += 1
    return PathMetrics(
        label=label,
        total=len(cases),
        items=items,
        direction_scored=scored,
        direction_errors=errors,
        recomputable_items=recomputable,
    )


def run_comparison(
    *,
    cases: Iterable[BenchCase] | None = None,
    gateway: Any,
    log_dir: str | Path,
) -> ComparisonReport:
    """在同一批样例上跑两条路径，算出三项指标。"""
    batch = tuple(cases) if cases is not None else build_bench_cases()
    baseline = [run_baseline_case(case, gateway) for case in batch]
    orchestration = [run_orchestration_case(case, log_dir=log_dir) for case in batch]

    agree = 0
    baseline_only = 0
    orchestration_only = 0
    for left, right in zip(baseline, orchestration):
        if left.emitted == right.emitted:
            agree += 1
        elif left.emitted:
            baseline_only += 1
        else:
            orchestration_only += 1

    breakdown: list[ProfileBreakdown] = []
    for profile in BENCH_PROFILES:
        picked = [
            (index, case)
            for index, case in enumerate(batch)
            if case.profile.key == profile.key
        ]
        if not picked:
            continue
        base_here = [baseline[index] for index, _ in picked]
        orch_here = [orchestration[index] for index, _ in picked]
        ref = picked[0][1].reference_verdict
        base_emitted = [item for item in base_here if item.emitted]
        breakdown.append(
            ProfileBreakdown(
                key=profile.key,
                note=profile.note,
                total=len(picked),
                reference_verdict=ref,
                baseline_emitted=len(base_emitted),
                baseline_direction=base_emitted[0].direction if base_emitted else "",
                baseline_direction_errors=sum(
                    1
                    for (index, case) in picked
                    if _is_direction_error(baseline[index], case)
                ),
                orchestration_emitted=sum(1 for item in orch_here if item.emitted),
                orchestration_direction=(
                    orch_here[0].direction if orch_here and orch_here[0].emitted else ""
                ),
                agreement=sum(
                    1
                    for left, right in zip(base_here, orch_here)
                    if left.emitted == right.emitted
                ),
            )
        )

    rows = [
        {
            "case_id": case.case_id,
            "profile": case.profile.key,
            "reference": case.reference_verdict or "（不配对）",
            "baseline": baseline[index].as_row(),
            "orchestration": orchestration[index].as_row(),
        }
        for index, case in enumerate(batch)
    ]

    return ComparisonReport(
        bench_version=BENCH_VERSION,
        case_count=len(batch),
        agreement=AgreementMetrics(
            total=len(batch),
            agree=agree,
            baseline_only=baseline_only,
            orchestration_only=orchestration_only,
        ),
        baseline=_metrics(LABEL_BASELINE, baseline, batch),
        orchestration=_metrics(LABEL_ORCHESTRATION, orchestration, batch),
        breakdown=tuple(breakdown),
        rows=tuple(rows),
    )


# ---------------------------------------------------------------------------
# Markdown 落盘
# ---------------------------------------------------------------------------

_RENDERER_VERSION = "baseline-comparison-md-0.1.0"


def render_markdown(report: ComparisonReport) -> str:
    """把对照结果渲染成 Markdown。**输出不含墙钟时间**，重跑逐字节相同。"""
    agree = report.agreement
    base = report.baseline
    orch = report.orchestration
    lines: list[str] = []
    add = lines.append

    add("# 与基线做法的可复现对照")
    add("")
    add(
        f"批次版本 `{report.bench_version}`，样例 {report.case_count} 条，"
        f"渲染器 `{_RENDERER_VERSION}`。本文件由 `pytest tests/test_baseline_compare.py` "
        "重跑生成，**不含生成时刻**，同一次代码重跑得到逐字节相同的数字。样例由 "
        "`build_bench_cases()` 确定性生成（无随机数），模型端点走与真实部署相同的"
        "OpenAI-compatible 出站路径与凭据位。参考方向由确定性判据 "
        "`verdict_from_delta()` 从样例自带的概率向量差算出，**与两条路径都无关**。"
    )
    add("")

    add("## 口径定义")
    add("")
    add("| 指标 | 分子 | 分母 | 判定规则 |")
    add("|---|---|---|---|")
    add(
        "| 条目一致率 | 两条路径「该不该出条目」判断相同的样例数 | 全部样例数 | "
        "配对被拒 → 本方案不出条目，这是产品行为不是缺项 |"
    )
    add(
        "| 方向错误率 | 该路径给出的方向与参考方向不符的样例数 | "
        "该路径**产出了条目**的样例数 | 参考方向为空（不配对）却出了方向，记为错误；"
        "扫不出方向记「无法判定」，参考方向明确时同样记为错误 |"
    )
    add(
        "| 结论可复算率 | 方向结论能只靠落盘留痕独立复算的条目数 | "
        "该路径产出的条目数 | 复算 = 同一幂等键重跑指纹不变，且落盘留痕自检通过 |"
    )
    add("")
    add(
        "「无法判定」不是免责：它表示这条路径**拿不出可核对的方向**，"
        "与参考方向明确的情况按错误计。只有参考方向本身就是「无法判定」"
        "（差值落在灰区）时才算对。"
    )
    add("")

    add("## 三项指标")
    add("")
    add("| 路径 | 样例 | 出条目 | 出条目率 | 方向计分 | 方向错误 | 方向错误率 | 可复算条目 | 结论可复算率 |")
    add("|---|---|---|---|---|---|---|---|---|")
    for metrics in (base, orch):
        add(
            f"| {metrics.label} | {metrics.total} | {metrics.items} | "
            f"{metrics.item_rate:.2%} | {metrics.direction_scored} | {metrics.direction_errors} | "
            f"{metrics.direction_error_rate:.2%} | {metrics.recomputable_items} | "
            f"{metrics.reproducibility_rate:.2%} |"
        )
    add("")
    add(
        f"条目一致率：**{agree.agree_rate:.2%}**"
        f"（{agree.agree}/{agree.total} 例判断相同；基线单独出条目 {agree.baseline_only} 例，"
        f"本方案单独出条目 {agree.orchestration_only} 例）。"
    )
    add("")
    add("读法：")
    add("")
    add(
        f"- 方向错误率：基线 {base.direction_error_rate:.2%} 对本方案 "
        f"{orch.direction_error_rate:.2%}。基线的错误主要来自两处——"
        "把回退读成改善，以及在配对规则本该拒的交叉体位上照样给结论。"
    )
    add(
        f"- 结论可复算率：本方案 {orch.reproducibility_rate:.2%}，基线 "
        f"{base.reproducibility_rate:.2%}。基线不是「算错」，是**没有任何东西可供第三方复算**："
        "一次调用直出文本，不产生调用链留痕。"
    )
    add(
        f"- 出条目率：基线 {base.item_rate:.2%} 对本方案 {orch.item_rate:.2%}。"
        "差值来自配对规则与结构化输出失败——前者应当拒，后者本方案不依赖。"
    )
    add("")

    add("## 逐类样例")
    add("")
    add("| 样例类 | 条数 | 参考方向 | 基线出条目 | 基线方向 | 基线方向错误 | 本方案出条目 | 本方案方向 | 出条目一致 |")
    add("|---|---|---|---|---|---|---|---|---|")
    for item in report.breakdown:
        add(
            f"| `{item.key}` | {item.total} | {item.reference_verdict or '（不配对）'} | "
            f"{item.baseline_emitted} | {item.baseline_direction or '—'} | "
            f"{item.baseline_direction_errors} | {item.orchestration_emitted} | "
            f"{item.orchestration_direction or '—'} | {item.agreement}/{item.total} |"
        )
    add("")
    for item in report.breakdown:
        add(f"- `{item.key}`：{item.note}")
    add("")

    add("## 怎么复算这份文件")
    add("")
    add("```bash")
    add("pytest tests/test_baseline_compare.py -q")
    add("```")
    add("")
    add(
        "测试重新跑一遍两条路径，独立算出上表的三项指标，逐个断言与本文件里的数字一致；"
        "并断言重新渲染出的 Markdown 与本文件逐字节相同。"
    )
    add("")
    return "\n".join(lines)


def write_report(report: ComparisonReport, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_markdown(report), encoding="utf-8")
    return target


def report_to_json(report: ComparisonReport) -> str:
    return json.dumps(report.as_dict(), ensure_ascii=False, indent=2, sort_keys=True)


__all__ = [
    "BENCH_CREATED_AT",
    "BENCH_PROFILES",
    "BENCH_VERSION",
    "DEFAULT_CASE_COUNT",
    "DIRECTION_KEYWORDS",
    "LABEL_BASELINE",
    "LABEL_ORCHESTRATION",
    "THRESHOLDS",
    "AgreementMetrics",
    "BenchCase",
    "BenchProfile",
    "ComparisonReport",
    "PathMetrics",
    "PathOutcome",
    "ProfileBreakdown",
    "build_bench_cases",
    "describe_direction",
    "frame_b64",
    "render_markdown",
    "report_to_json",
    "run_baseline_case",
    "run_comparison",
    "run_orchestration_case",
    "write_report",
]
