"""② 模态与部位、③ 体位、⑤ 显示条件——以及统一归一窗的选定。

对应 task 17 的四条验收：

1. **部位与模态一致性**：别名归一（``CR``/``DR`` → ``DX``、
   ``THORAX`` → ``CHEST``）后判一致；缺 ``BodyPartExamined`` 判
   **不足以判定**（``BODY_PART_MISSING``）而不是当成一致。
2. **体位映射与交叉体位拒绝**：``PA``↔``PA`` 配对（含 ``P-A`` /
   ``pa`` / ``POSTEROANTERIOR`` 写法）；``PA``↔``AP`` 判
   ``CROSS_VIEWPOSITION``。
3. **显示条件判据**：由两次检查的 ``WindowCenter`` / ``WindowWidth``
   选定唯一统一归一窗（中心取均值、窗宽取较小者）供并排渲染；
   偏差超容差或单侧缺失 → ``DISPLAY_CONDITION_UNMET``。
4. **判据与渲染同源**：``wado.unify_window`` 与⑤ 层用的是同一条规则。
"""

from __future__ import annotations

import pytest

from cxrc.dicomweb.qido import SeriesCandidate
from cxrc.dicomweb.wado import Window as FrameWindow
from cxrc.dicomweb.wado import unify_window as wado_unify_window
from cxrc.matching.comparability import (
    ComparabilityInput,
    FrameMeta,
    ReasonCode,
    Severity,
    evaluate,
    evaluate_modality_body_part,
    evaluate_view_position,
    judge_display_condition,
    judge_display_condition_with_window,
    judge_modality_body_part,
    judge_view_position,
    normalize_body_part,
    normalize_modality,
    normalize_view_position,
    select_unified_window,
    unify_window_params,
)
from cxrc.matching.identity import EntityHandle, PairedSeries
from cxrc.matching.view_display import (
    BodyPartStatus,
    DisplayStatus,
    ModalityStatus,
    ViewStatus,
    WindowSource,
)

NOW_STUDY = "1.2.840.113619.2.55.3.100.20260301"
PRIOR_STUDY = "1.2.840.113619.2.55.3.100.20250101"


def _series(
    *,
    study_uid: str,
    series_uid: str,
    view_position: str = "PA",
    modality: str = "DX",
    body_part: str = "CHEST",
    study_date: str = "20260301",
) -> SeriesCandidate:
    return SeriesCandidate(
        study_instance_uid=study_uid,
        series_instance_uid=series_uid,
        modality=modality,
        body_part_examined=body_part,
        view_position=view_position,
        study_date=study_date,
        instance_count=1,
    )


def _paired(
    *,
    now_view: str = "PA",
    prior_view: str = "PA",
    now_modality: str = "DX",
    prior_modality: str = "DX",
    now_body: str = "CHEST",
    prior_body: str = "CHEST",
) -> PairedSeries:
    return PairedSeries(
        accession_no="<示例检查号>",
        now=_series(
            study_uid=NOW_STUDY,
            series_uid="1.2.3.now",
            view_position=now_view,
            modality=now_modality,
            body_part=now_body,
        ),
        prior=_series(
            study_uid=PRIOR_STUDY,
            series_uid="1.2.3.prior",
            view_position=prior_view,
            modality=prior_modality,
            body_part=prior_body,
        ),
        now_sop_instance_uid="1.2.3.now.sop",
        prior_sop_instance_uid="1.2.3.prior.sop",
    )


def _frame(
    *,
    window_center: float | None = 1024.0,
    window_width: float | None = 2048.0,
    study_date: str = "20260301",
) -> FrameMeta:
    return FrameMeta(
        rows=2048,
        columns=2048,
        pixel_spacing=(0.15, 0.15),
        image_position_patient=(0.0, 0.0, 0.0),
        window_center=window_center,
        window_width=window_width,
        study_date=study_date,
        view_position="PA",
    )


# ---------------------------------------------------------------------------
# ① 归一化：同一个意思的不同写法先收敛
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("PA", "PA"),
        ("  pa  ", "PA"),
        ("P-A", "PA"),
        ("POSTEROANTERIOR", "PA"),
        ("AP", "AP"),
        ("A.P.", "AP"),
        ("Left Lateral", "LLAT"),
        ("LLAT", "LLAT"),
    ],
)
def test_view_position_aliases_normalize(raw: str, expected: str):
    assert normalize_view_position(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("CR", "DX"), ("DR", "DX"), ("DIGITAL RADIOGRAPHY", "DX"), ("DX", "DX"), ("CT", "CT")],
)
def test_modality_aliases_normalize(raw: str, expected: str):
    assert normalize_modality(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("CHEST", "CHEST"), (" chest ", "CHEST"), ("THORAX", "CHEST"), ("KNEE", "KNEE"), ("", "")],
)
def test_body_part_aliases_normalize(raw: str, expected: str):
    assert normalize_body_part(raw) == expected


# ---------------------------------------------------------------------------
# ② 模态与部位：一致 / 不一致 / 不足以判定
# ---------------------------------------------------------------------------


def test_modality_and_body_part_pass_through_aliases():
    """历史侧写 CR+THORAX，本次侧写 DX+CHEST → 归一后一致，判通过。"""
    paired = _paired(now_modality="DX", now_body="CHEST", prior_modality="CR", prior_body="Thorax ")
    verdict = judge_modality_body_part(paired)
    assert verdict.passed is True
    assert verdict.code is None

    result = evaluate_modality_body_part(paired.prior, paired.now)
    assert result.modality_status is ModalityStatus.PASS
    assert result.body_part_status is BodyPartStatus.PASS
    assert result.modality_prior == result.modality_now == "DX"
    assert result.body_part_prior == result.body_part_now == "CHEST"


def test_modality_mismatch_rejected():
    paired = _paired(now_modality="CT", prior_modality="DX")
    verdict = judge_modality_body_part(paired)
    assert verdict.code is ReasonCode.MODALITY_MISMATCH
    assert verdict.code.severity is Severity.REJECT  # type: ignore[union-attr]


def test_body_part_mismatch_rejected():
    paired = _paired(now_body="CHEST", prior_body="KNEE")
    verdict = judge_modality_body_part(paired)
    assert verdict.code is ReasonCode.BODY_PART_MISMATCH


def test_missing_body_part_is_insufficient_not_pass():
    """缺 BodyPartExamined → **不足以判定**：空 ≠ 空 不能当成「一致」。"""
    paired = _paired(now_body="", prior_body="CHEST")
    verdict = judge_modality_body_part(paired)
    assert verdict.code is ReasonCode.BODY_PART_MISSING
    assert verdict.code.severity is Severity.REJECT  # type: ignore[union-attr]
    assert "不足以判定" in verdict.label

    result = evaluate_modality_body_part(paired.prior, paired.now)
    assert result.body_part_status is BodyPartStatus.MISSING
    assert result.modality_status is ModalityStatus.PASS
    assert result.passed is False
    assert result.insufficient is True


def test_both_sides_missing_body_part_still_rejected():
    """两侧都空也不能放行——没有权威部位可比就由人工定。"""
    paired = _paired(now_body="", prior_body="")
    assert judge_modality_body_part(paired).code is ReasonCode.BODY_PART_MISSING


def test_missing_modality_rejected():
    paired = _paired(now_modality="", prior_modality="DX")
    assert judge_modality_body_part(paired).code is ReasonCode.MODALITY_MISSING


# ---------------------------------------------------------------------------
# ③ 体位：同体位配对、交叉体位拒配
# ---------------------------------------------------------------------------


def test_same_view_position_pairs_pa_to_pa():
    """PA↔PA 判通过（用带空白与小写写法，确认先归一再比）。"""
    verdict = judge_view_position(_paired(now_view="pa ", prior_view="P-A"))
    assert verdict.passed is True
    assert verdict.code is None

    result = evaluate_view_position(
        _series(study_uid=PRIOR_STUDY, series_uid="1.2.3.p", view_position="POSTEROANTERIOR"),
        _series(study_uid=NOW_STUDY, series_uid="1.2.3.n", view_position="PA"),
    )
    assert result.status is ViewStatus.PASS
    assert result.view_prior == result.view_now == "PA"


def test_pa_to_ap_is_cross_viewposition():
    """PA↔AP 是前后位交叉 → 判 CROSS_VIEWPOSITION 并拒配。"""
    paired = _paired(now_view="AP", prior_view="PA")
    verdict = judge_view_position(paired)
    assert verdict.code is ReasonCode.CROSS_VIEWPOSITION
    assert verdict.code.severity is Severity.REJECT  # type: ignore[union-attr]
    assert verdict.layer == "体位"

    result = evaluate_view_position(paired.prior, paired.now)
    assert result.status is ViewStatus.CROSS
    assert result.is_cross is True
    assert "前后位" in result.detail


def test_left_right_lateral_is_cross_viewposition():
    paired = _paired(now_view="RLAT", prior_view="LLAT")
    assert judge_view_position(paired).code is ReasonCode.CROSS_VIEWPOSITION


def test_missing_view_position_rejected_with_own_code():
    paired = _paired(now_view="")
    assert judge_view_position(paired).code is ReasonCode.VIEW_MISSING
    assert evaluate_view_position(paired.prior, paired.now).status is ViewStatus.MISSING


def test_pa_and_ap_both_front_angles_still_not_default_paired():
    """PA 与 AP 都是正位，但投影方向不同，默认不配对（细节须说明）。"""
    paired = _paired(now_view="AP", prior_view="PA")
    detail = judge_view_position(paired).detail
    assert "PA" in detail and "AP" in detail and "不默认配对" in detail


# ---------------------------------------------------------------------------
# ⑤ 显示条件：由两次检查的窗参数选定统一归一窗
# ---------------------------------------------------------------------------


def test_unified_window_is_mean_center_and_min_width():
    """两侧都有窗参数 → 中心取均值、窗宽取较小者（都不丢灰阶）。"""
    selected = unify_window_params(
        prior_center=1000.0, prior_width=2000.0,
        now_center=1200.0, now_width=4000.0,
    )
    assert selected.center == pytest.approx(1100.0)
    assert selected.width == pytest.approx(2000.0)
    assert selected.source is WindowSource.PAIRED
    assert selected.from_frames is True
    assert selected.low == pytest.approx(100.0)
    assert selected.high == pytest.approx(2100.0)
    assert selected.as_dict() == {"center": 1100.0, "width": 2000.0, "source": "paired"}


def test_unified_window_one_sided_when_prior_missing():
    selected = unify_window_params(
        prior_center=None, prior_width=None,
        now_center=1024.0, now_width=2048.0,
    )
    assert selected.center == pytest.approx(1024.0)
    assert selected.width == pytest.approx(2048.0)
    assert selected.source is WindowSource.ONE_SIDED


def test_unified_window_falls_back_when_both_missing():
    selected = unify_window_params(
        prior_center=None, prior_width=None,
        now_center=None, now_width=None,
        fallback_center=512.0, fallback_width=4096.0,
    )
    assert selected.center == pytest.approx(512.0)
    assert selected.width == pytest.approx(4096.0)
    assert selected.source is WindowSource.FALLBACK
    assert selected.from_frames is False


def test_zero_or_negative_width_counts_as_missing():
    selected = unify_window_params(
        prior_center=10.0, prior_width=0.0,
        now_center=20.0, now_width=-5.0,
        fallback_center=0.0, fallback_width=1.0,
    )
    assert selected.source is WindowSource.FALLBACK


def test_select_unified_window_reads_frame_meta():
    selected = select_unified_window(
        _frame(window_center=1000.0, window_width=2000.0),
        _frame(window_center=1200.0, window_width=4000.0),
    )
    assert selected.center == pytest.approx(1100.0)
    assert selected.width == pytest.approx(2000.0)


def test_display_condition_passes_within_tolerance():
    """偏差恰好等于容差仍判通过（与④ 几何同一边界口径）。"""
    prior = _frame(window_center=1000.0, window_width=2000.0, study_date="20250301")
    now = _frame(window_center=1200.0, window_width=4000.0)
    verdict, window = judge_display_condition_with_window(prior, now, tolerance=0.5)
    assert verdict.passed is True
    assert window.source is WindowSource.PAIRED
    assert window.center == pytest.approx(1100.0)
    assert window.width == pytest.approx(2000.0)


def test_display_condition_unmet_when_window_deviation_exceeds_tolerance():
    prior = _frame(window_center=1024.0, window_width=2048.0, study_date="20250301")
    now = _frame(window_center=1024.0, window_width=4096.0)
    verdict = judge_display_condition(prior, now, tolerance=0.10)
    assert verdict.code is ReasonCode.DISPLAY_CONDITION_UNMET
    assert verdict.code.severity is Severity.DEGRADE  # type: ignore[union-attr]


def test_display_condition_unmet_when_one_side_missing_window():
    """单侧缺窗宽窗位 → 显示条件不满足（归档链路不一致，降级但仍出条目）。"""
    prior = _frame(window_center=None, window_width=None, study_date="20250301")
    now = _frame()
    verdict, window = judge_display_condition_with_window(prior, now, tolerance=0.10)
    assert verdict.code is ReasonCode.DISPLAY_CONDITION_UNMET
    assert window.source is WindowSource.ONE_SIDED


def test_display_condition_passes_with_fallback_window_when_both_missing():
    """两侧都缺 → 都走同一个兜底窗，灰阶刻度天然一致 → 判通过。"""
    missing = _frame(window_center=None, window_width=None)
    verdict, window = judge_display_condition_with_window(missing, missing, tolerance=0.10)
    assert verdict.passed is True
    assert window.source is WindowSource.FALLBACK


def test_display_evaluation_exposes_deviation_numbers():
    from cxrc.matching.view_display import evaluate_display_condition

    prior = _frame(window_center=1000.0, window_width=2000.0, study_date="20250301")
    now = _frame(window_center=1000.0, window_width=4000.0)
    result = evaluate_display_condition(prior, now, tolerance=0.10)
    assert result.status is DisplayStatus.DEGRADE
    assert result.width_dev == pytest.approx(0.5)
    assert result.worst_dev == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 判据与渲染同源 + 报告携带统一窗
# ---------------------------------------------------------------------------


def test_wado_unify_window_shares_the_same_rule():
    """wado 渲染侧转调⑤ 层规则 → 两边算出的统一窗必须一模一样。"""
    frame_prior = type(
        "_F",
        (),
        {"window": FrameWindow(center=1000.0, width=2000.0)},
    )()
    frame_now = type("_F", (), {"window": FrameWindow(center=1200.0, width=4000.0)})()

    rendered = wado_unify_window(frame_now, frame_prior)
    judged = unify_window_params(
        prior_center=1000.0, prior_width=2000.0,
        now_center=1200.0, now_width=4000.0,
    )
    assert rendered.center == pytest.approx(judged.center)
    assert rendered.width == pytest.approx(judged.width)


def test_comparability_report_carries_unified_window():
    """主路径评估时把统一窗一并带出，供并排渲染与审计台账复核。"""
    data = ComparabilityInput(
        handle=EntityHandle("empi-<示例>"),
        prior_handle=EntityHandle("empi-<示例>"),
        accession_no="<示例检查号>",
        paired=_paired(),
        prior_frame=_frame(window_center=1000.0, window_width=2000.0, study_date="20250301"),
        now_frame=_frame(window_center=1200.0, window_width=4000.0),
    )
    report = evaluate(data)
    assert report.paired is True
    assert report.window is not None
    assert report.window.source is WindowSource.PAIRED
    assert report.window_as_dict() == {"center": 1100.0, "width": 2000.0, "source": "paired"}