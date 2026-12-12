"""M3 概率差值 Δ、五值判定与五类「无法判定」触发器的临界用例。

覆盖 task.json 指定的四条：
1. 五值判定各取值均有断言（含两个回退方向）；
2. 概率落在检测阈值灰区一律判「无法判定」；
3. 几何越界**仍出条目**且标「不可比-已降级」；
4. 模型不可达退回确定性结论、状态停在「待医师确认」不自行推进。

另含：模型描述文本无改方向权限、阈值取自配置、结果对象不含患者标识、
像素路径三档口径未被五值判定改动（回归护栏）。
"""

from __future__ import annotations

import pytest

from cxrc.compare.delta import (
    FINDING_KEYS,
    FINDING_LABELS_ZH,
    STATUS_PENDING_CONFIRMATION,
    VERDICT_CLEAR,
    VERDICT_CLEAR_REGRESSION,
    VERDICT_INDETERMINATE,
    VERDICT_NO_CHANGE,
    VERDICT_SLIGHT,
    VERDICT_SLIGHT_REGRESSION,
    ProbabilityVectorError,
    VerdictThresholds,
    classify,
    dominant_delta,
    in_grey_zone,
    judge_probability_delta,
    probability_delta,
    verdict_from_delta,
)
from cxrc.compare.indeterminate import (
    INDETERMINATE_REASON_ORDER,
    IndeterminateReason,
    evaluate_verdict,
)
from cxrc.config import load_config
from cxrc.dicomweb.qido import SeriesCandidate
from cxrc.matching.comparability import (
    DEGRADED_LABEL,
    ComparabilityInput,
    FrameMeta,
    ReasonCode,
    evaluate,
)
from cxrc.matching.identity import EntityHandle, PairedSeries

LIMITS = VerdictThresholds(near=0.05, detection=0.20)  # grey_band 自动 = 0.02
BASE = 0.02


def _vec(**overrides: float) -> dict[str, float]:
    """一份完整的 18 类概率向量：默认全 0.02，只改动点名的那几类。"""
    vector = {key: BASE for key in FINDING_KEYS}
    vector.update(overrides)
    return vector


def _prior(value: float) -> dict[str, float]:
    return _vec(effusion=value)


def _outcome(**kwargs):
    payload: dict[str, object] = {
        "now_probabilities": _vec(),
        "prior_probabilities": _vec(),
        "thresholds": LIMITS,
        "prior_conclusion": "历史侧结论已入库",
    }
    payload.update(kwargs)
    return evaluate_verdict(**payload)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 0. 18 类锚点与 Δ 计算
# ---------------------------------------------------------------------------


def test_anchor_is_eighteen_canonical_findings():
    assert len(FINDING_KEYS) == 18
    assert len(set(FINDING_KEYS)) == 18
    assert set(FINDING_LABELS_ZH) == set(FINDING_KEYS)


def test_probability_delta_keeps_sign():
    deltas = probability_delta(_vec(effusion=0.40), _vec(effusion=0.60))
    assert deltas["effusion"] == pytest.approx(-0.20)
    assert deltas["nodule"] == pytest.approx(0.0)
    assert set(deltas) == set(FINDING_KEYS)


@pytest.mark.parametrize(
    ("bad_now", "bad_prior"),
    [
        (_vec(effusion=1.4), _vec()),  # 越出 0-1
        (_vec(effusion="高"), _vec()),  # 非数值
        ({k: v for k, v in _vec().items() if k != "nodule"}, _vec()),  # 不完整
        ({**_vec(), "unknown_finding": 0.3}, _vec()),  # 未知征象
        (_vec(), {}),  # 历史侧锚点为空
    ],
)
def test_bad_anchor_raises_probability_vector_error(bad_now, bad_prior):
    with pytest.raises(ProbabilityVectorError) as excinfo:
        probability_delta(bad_now, bad_prior)
    assert excinfo.value.problem


def test_dominant_delta_takes_largest_absolute_change():
    key, value = dominant_delta(probability_delta(_vec(effusion=0.55, nodule=0.30), _vec()))
    assert key == "effusion"
    assert value == pytest.approx(0.53)


# ---------------------------------------------------------------------------
# 1. 五值判定：五个取值各有断言
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("delta", "expected"),
    [
        (0.02, VERDICT_NO_CHANGE),
        (0.10, VERDICT_SLIGHT),
        (0.35, VERDICT_CLEAR),
        (-0.10, VERDICT_SLIGHT_REGRESSION),
        (-0.35, VERDICT_CLEAR_REGRESSION),
    ],
)
def test_five_verdicts_each_asserted(delta, expected):
    assert verdict_from_delta(delta, thresholds=LIMITS) == expected


def test_five_verdicts_reachable_from_real_probability_vectors():
    """五值判定须能从 18 类概率向量的真实 Δ 上取到，而非只调阈值函数。"""
    cases = [
        (_vec(effusion=0.52), _prior(0.50), VERDICT_NO_CHANGE),
        (_vec(effusion=0.60), _prior(0.50), VERDICT_SLIGHT),
        (_vec(effusion=0.85), _prior(0.50), VERDICT_CLEAR),
        (_vec(effusion=0.40), _prior(0.50), VERDICT_SLIGHT_REGRESSION),
        (_vec(effusion=0.15), _prior(0.50), VERDICT_CLEAR_REGRESSION),
    ]
    for now, prior, expected in cases:
        judged = judge_probability_delta(now, prior)
        assert judged.verdict(LIMITS) == expected, f"Δ={judged.dominant_delta}"
        assert judged.dominant_finding == "effusion"
        assert judged.dominant_label == "胸腔积液"
        assert _outcome(now_probabilities=now, prior_probabilities=prior).verdict == expected


# ---------------------------------------------------------------------------
# 2. 灰区：一律判「无法判定」
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("delta", [0.18, 0.181, 0.20, 0.219, 0.22])
def test_delta_inside_grey_zone_is_indeterminate(delta):
    assert in_grey_zone(delta, thresholds=LIMITS) is True
    assert verdict_from_delta(delta, thresholds=LIMITS) == VERDICT_INDETERMINATE

    outcome = _outcome(now_probabilities=_prior(0.50 + delta), prior_probabilities=_prior(0.50))
    assert outcome.verdict == VERDICT_INDETERMINATE
    assert outcome.indeterminate is True
    assert outcome.reasons == (IndeterminateReason.GRAY_ZONE.value,)
    assert outcome.status == STATUS_PENDING_CONFIRMATION
    assert outcome.writeback_allowed is False


@pytest.mark.parametrize("delta", [0.1775, 0.2225, 0.05])
def test_delta_just_outside_grey_zone_keeps_five_value_verdict(delta):
    assert in_grey_zone(delta, thresholds=LIMITS) is False
    outcome = _outcome(now_probabilities=_prior(0.50 + delta), prior_probabilities=_prior(0.50))
    assert outcome.verdict != VERDICT_INDETERMINATE
    assert outcome.reasons == ()


# ---------------------------------------------------------------------------
# 3. 几何越界 / 显示条件：仍出条目，标「不可比-已降级」
# ---------------------------------------------------------------------------


def _series(*, study_uid: str, series_uid: str, date: str) -> SeriesCandidate:
    return SeriesCandidate(
        study_instance_uid=study_uid,
        series_instance_uid=series_uid,
        modality="DX",
        body_part_examined="CHEST",
        view_position="PA",
        study_date=date,
        instance_count=1,
    )


def _frame(*, spacing: tuple[float, float], date: str) -> FrameMeta:
    return FrameMeta(
        rows=2048,
        columns=2048,
        pixel_spacing=spacing,
        image_position_patient=(0.0, 0.0, 0.0),
        window_center=1024.0,
        window_width=2048.0,
        study_date=date,
        view_position="PA",
    )


def _paired(*, now_spacing: tuple[float, float]):
    paired = PairedSeries(
        accession_no="<示例检查号>",
        now=_series(study_uid="1.2.840.100.20260301", series_uid="1.2.3.now", date="20260301"),
        prior=_series(study_uid="1.2.840.100.20250101", series_uid="1.2.3.prior", date="20250301"),
        now_sop_instance_uid="1.2.3.now.sop",
        prior_sop_instance_uid="1.2.3.prior.sop",
    )
    return evaluate(
        ComparabilityInput(
            handle=EntityHandle("empi-<示例>"),
            prior_handle=EntityHandle("empi-<示例>"),
            accession_no="<示例检查号>",
            paired=paired,
            prior_frame=_frame(spacing=(0.15, 0.15), date="20250301"),
            now_frame=_frame(spacing=now_spacing, date="20260301"),
            geometry_tolerance=0.10,
            max_interval_days=365,
        )
    ).result


def test_geometry_out_of_tolerance_still_produces_item_marked_degraded():
    """③ 几何越界：条目照出，只标「不可比-已降级」，并判「无法判定」。"""
    codes = _paired(now_spacing=(0.25, 0.25)).degrade_codes
    assert ReasonCode.GEOMETRY_OUT_OF_TOLERANCE in codes

    # 数值上本可判「明确变化」，几何越界后安全等级优先。
    assert judge_probability_delta(_prior(0.85), _prior(0.50)).verdict(LIMITS) == VERDICT_CLEAR

    outcome = _outcome(
        comparability_codes=codes,
        now_probabilities=_prior(0.85),
        prior_probabilities=_prior(0.50),
    )
    assert outcome.verdict == VERDICT_INDETERMINATE
    assert outcome.degraded is True
    assert outcome.degraded_label == DEGRADED_LABEL == "不可比-已降级"
    assert IndeterminateReason.GEOMETRY_OUT_OF_TOLERANCE.value in outcome.reasons
    assert outcome.status == STATUS_PENDING_CONFIRMATION
    assert outcome.writeback_allowed is False


def test_comparable_frames_do_not_degrade():
    codes = _paired(now_spacing=(0.15, 0.15)).degrade_codes
    assert ReasonCode.GEOMETRY_OUT_OF_TOLERANCE not in codes
    outcome = _outcome(comparability_codes=codes, now_probabilities=_prior(0.85), prior_probabilities=_prior(0.50))
    assert outcome.degraded is False
    assert outcome.degraded_label == ""
    assert outcome.verdict == VERDICT_CLEAR


def test_display_condition_unmet_triggers_indeterminate():
    """② 显示条件不满足：同样落到「无法判定」，但不标几何降级。"""
    outcome = _outcome(comparability_codes=(ReasonCode.DISPLAY_CONDITION_UNMET,))
    assert outcome.verdict == VERDICT_INDETERMINATE
    assert outcome.reasons == (IndeterminateReason.DISPLAY_CONDITION_UNMET.value,)
    assert "显示条件不满足" in outcome.trigger_text()
    assert outcome.degraded is False


def test_all_five_reasons_are_enumerable():
    assert [r.value for r in INDETERMINATE_REASON_ORDER] == [
        "缺历史结论或概率锚点",
        "模型不可达或结构化校验失败",
        "几何越界但条目仍产出",
        "显示条件不满足",
        "概率落在检测阈值灰区",
    ]


# ---------------------------------------------------------------------------
# 4. 模型不可达 / 缺锚点：退回确定性结论，状态不自行推进
# ---------------------------------------------------------------------------


def test_model_unreachable_falls_back_to_deterministic_and_keeps_status():
    """④ 模型不可达：判「无法判定」，保留确定性结论供医师人工补写。"""
    outcome = _outcome(
        model_ok=False,
        model_error="模型端点连接超时",
        now_probabilities=_prior(0.85),
        prior_probabilities=_prior(0.50),
        deterministic_verdict=VERDICT_CLEAR,
        deterministic_summary="变化像素占比 6.40%，归一化差异强度 0.2810",
    )
    assert outcome.verdict == VERDICT_INDETERMINATE
    assert outcome.reasons == (IndeterminateReason.MODEL_UNAVAILABLE.value,)
    assert outcome.deterministic_verdict == VERDICT_CLEAR
    assert "6.40%" in outcome.deterministic_summary
    # 状态不自行推进、不得回写
    assert outcome.status == STATUS_PENDING_CONFIRMATION
    assert outcome.requires_manual_write is True
    assert outcome.writeback_allowed is False


def test_model_description_cannot_override_code_verdict():
    baseline = _outcome(now_probabilities=_prior(0.40), prior_probabilities=_prior(0.50))
    tampered = _outcome(
        now_probabilities=_prior(0.40),
        prior_probabilities=_prior(0.50),
        model_description="本次复查明确好转，建议下调随访频次。",
    )
    assert baseline.verdict == VERDICT_SLIGHT_REGRESSION
    assert tampered.verdict == VERDICT_SLIGHT_REGRESSION
    assert tampered.model_description != baseline.model_description
    assert tampered.model_description == "本次复查明确好转，建议下调随访频次。"


def test_missing_prior_anchor_or_conclusion_is_indeterminate():
    """⑤ 缺历史结论或概率锚点：不猜、不按 0 处理。"""
    empty_anchor = _outcome(prior_probabilities={})
    assert empty_anchor.verdict == VERDICT_INDETERMINATE
    assert empty_anchor.reasons == (IndeterminateReason.MISSING_PRIOR_ANCHOR.value,)
    assert empty_anchor.delta == 0.0
    assert empty_anchor.deltas == {}

    blank_conclusion = _outcome(prior_conclusion="   ")
    assert blank_conclusion.verdict == VERDICT_INDETERMINATE
    assert blank_conclusion.reasons == (IndeterminateReason.MISSING_PRIOR_ANCHOR.value,)


def test_trigger_priority_merge_prefers_harder_reason():
    """几何越界与灰区同时命中时只报几何越界——底子不可靠时不必再谈数值档位。"""
    outcome = _outcome(
        now_probabilities=_prior(0.50 + LIMITS.detection),  # 恰在灰区
        prior_probabilities=_prior(0.50),
        comparability_codes=(ReasonCode.GEOMETRY_OUT_OF_TOLERANCE,),
    )
    assert outcome.verdict == VERDICT_INDETERMINATE
    assert outcome.reasons == (IndeterminateReason.GEOMETRY_OUT_OF_TOLERANCE.value,)
    assert outcome.degraded is True

    # 缺历史结论（⑤）与几何越界（③）同时命中时，按展示优先级排序、不重复报原因。
    both = _outcome(prior_conclusion="", comparability_codes=(ReasonCode.GEOMETRY_OUT_OF_TOLERANCE,))
    assert both.reasons == (
        IndeterminateReason.MISSING_PRIOR_ANCHOR.value,
        IndeterminateReason.GEOMETRY_OUT_OF_TOLERANCE.value,
    )


# ---------------------------------------------------------------------------
# 5. 配置、结果对象与像素路径回归
# ---------------------------------------------------------------------------


def test_thresholds_reuse_config_env_values(full_env):
    full_env["COMPARE_NEAR_THRESHOLD"] = "0.03"
    full_env["COMPARE_DETECTION_THRESHOLD"] = "0.25"
    limits = VerdictThresholds.from_config(load_config(full_env))
    assert limits.near == pytest.approx(0.03)
    assert limits.detection == pytest.approx(0.25)
    assert limits.grey_band == pytest.approx(0.025)


def test_illegal_thresholds_rejected():
    with pytest.raises(ValueError):
        VerdictThresholds(near=0.30, detection=0.20)
    with pytest.raises(ValueError):
        VerdictThresholds(near=0.05, detection=0.20, grey_band=0.20)


def test_outcome_dict_has_no_patient_identity():
    payload = _outcome(now_probabilities=_prior(0.85), prior_probabilities=_prior(0.50)).as_dict()
    blob = repr(payload).lower()
    assert "empi" not in blob
    assert "patientid" not in blob
    assert "patient" not in blob
    assert payload["verdict"] == VERDICT_CLEAR
    assert payload["status"] == STATUS_PENDING_CONFIRMATION
    assert payload["writeback_allowed"] is False


def test_pixel_path_three_value_classify_unchanged():
    """像素路径保持原三档绝对值口径，不因五值判定而改动已有条目语义。"""
    assert classify(0.02, near=0.05, detection=0.20) == VERDICT_NO_CHANGE
    assert classify(0.10, near=0.05, detection=0.20) == VERDICT_SLIGHT
    assert classify(0.35, near=0.05, detection=0.20) == VERDICT_CLEAR
    assert classify(-0.35, near=0.05, detection=0.20) == VERDICT_CLEAR