"""可比性六层判据的边界与异常用例。

覆盖 task.json 指定的四条边界：

1. 歧义 EMPI（同条件多序列）→ 拒配对且**不产出条目**
2. PA↔AP 同向 → 配对
3. AP↔PA 交叉 → 判 ``CROSS_VIEWPOSITION``，不配对
4. 间隔 366 天 → 判 ``INTERVAL_EXCEEDED``，**降级但仍出条目**

另含几何容差边界（恰为容差判通过、超过判降级）与原因码可枚举性检查。
"""

from __future__ import annotations

import pytest

from cxrc.dicomweb.qido import SeriesCandidate
from cxrc.matching.comparability import (
    CODE_LAYER,
    CODE_SEVERITY,
    DEGRADED_LABEL,
    LAYERS,
    ComparabilityInput,
    ComparabilityRejected,
    FrameMeta,
    ReasonCode,
    Severity,
    all_reason_codes,
    evaluate,
    evaluate_pairable,
    judge_display_condition,
    judge_geometry,
    judge_interval,
    judge_view_position,
    measure_geometry,
    relative_deviation,
    summarise_codes,
)
from cxrc.matching.identity import (
    EntityHandle,
    PairedSeries,
    PairingRejected,
    bind_four_keys,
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
    now_study: str = NOW_STUDY,
    prior_study: str = PRIOR_STUDY,
) -> PairedSeries:
    return PairedSeries(
        accession_no="<示例检查号>",
        now=_series(
            study_uid=now_study,
            series_uid="1.2.3.now",
            view_position=now_view,
            modality=now_modality,
            body_part=now_body,
        ),
        prior=_series(
            study_uid=prior_study,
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
    rows: int = 2048,
    columns: int = 2048,
    spacing: tuple[float, float] = (0.15, 0.15),
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    window_center: float | None = 1024.0,
    window_width: float | None = 2048.0,
    study_date: str = "20260301",
    view_position: str = "PA",
) -> FrameMeta:
    return FrameMeta(
        rows=rows,
        columns=columns,
        pixel_spacing=spacing,
        image_position_patient=origin,
        window_center=window_center,
        window_width=window_width,
        study_date=study_date,
        view_position=view_position,
    )


def _input(**kwargs) -> ComparabilityInput:
    paired = kwargs.pop("paired", None) or _paired(
        now_view=kwargs.pop("now_view", "PA"),
        prior_view=kwargs.pop("prior_view", "PA"),
    )
    prior_frame = kwargs.pop("prior_frame", None) or _frame(
        study_date=kwargs.pop("prior_date", "20250301"), view_position="PA"
    )
    now_frame = kwargs.pop("now_frame", None) or _frame(view_position="PA")
    return ComparabilityInput(
        handle=EntityHandle("empi-<示例>"),
        prior_handle=EntityHandle("empi-<示例>"),
        accession_no="<示例检查号>",
        paired=paired,
        prior_frame=prior_frame,
        now_frame=now_frame,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# 1. 歧义 EMPI → 拒配对且不产出条目
# ---------------------------------------------------------------------------


def test_ambiguous_prior_series_rejected_and_no_item_produced():
    """历史侧有两个同条件序列 → 歧义 → 抛 PairingRejected，调用方不落条目。"""
    prior_candidates = [
        _series(study_uid=PRIOR_STUDY, series_uid="1.2.3.prior.a"),
        _series(study_uid=PRIOR_STUDY, series_uid="1.2.3.prior.b"),
    ]
    with pytest.raises(PairingRejected) as exc:
        bind_four_keys(
            EntityHandle("empi-<示例>"),
            prior_handle=EntityHandle("empi-<示例>"),
            accession_no="<示例检查号>",
            now_candidates=[_series(study_uid=NOW_STUDY, series_uid="1.2.3.now")],
            prior_candidates=prior_candidates,
            now_study_uid=NOW_STUDY,
            prior_study_uid=PRIOR_STUDY,
        )
    # 拒配消息须说明是歧义，且不得泄漏患者标识
    assert "歧义" in exc.value.reason
    assert "empi-" not in str(exc.value)


def test_ambiguous_empi_mismatch_never_pairs():
    """EMPI 不一致（含空 EMPI）一律拒配。"""
    with pytest.raises(PairingRejected):
        bind_four_keys(
            EntityHandle("empi-A"),
            prior_handle=EntityHandle("empi-B"),
            accession_no="<示例检查号>",
            now_candidates=[_series(study_uid=NOW_STUDY, series_uid="1.2.3.now")],
            prior_candidates=[_series(study_uid=PRIOR_STUDY, series_uid="1.2.3.prior")],
            now_study_uid=NOW_STUDY,
            prior_study_uid=PRIOR_STUDY,
        )
    with pytest.raises(PairingRejected):
        bind_four_keys(
            EntityHandle(""),
            prior_handle=EntityHandle(""),
            accession_no="<示例检查号>",
            now_candidates=[_series(study_uid=NOW_STUDY, series_uid="1.2.3.now")],
            prior_candidates=[_series(study_uid=PRIOR_STUDY, series_uid="1.2.3.prior")],
            now_study_uid=NOW_STUDY,
            prior_study_uid=PRIOR_STUDY,
        )


def test_same_check_no_comparable_object_rejected():
    """前后同一次检查 → 无可对比对象，拒配。"""
    with pytest.raises(PairingRejected):
        bind_four_keys(
            EntityHandle("empi-<示例>"),
            prior_handle=EntityHandle("empi-<示例>"),
            accession_no="<示例检查号>",
            now_candidates=[_series(study_uid=NOW_STUDY, series_uid="1.2.3.now")],
            prior_candidates=[_series(study_uid=NOW_STUDY, series_uid="1.2.3.prior")],
            now_study_uid=NOW_STUDY,
            prior_study_uid=NOW_STUDY,
        )


# ---------------------------------------------------------------------------
# 2 & 3. 体位：PA↔AP 配对，AP↔PA 交叉不配对
# ---------------------------------------------------------------------------


def test_pa_to_pa_pairs_through_six_layers():
    """PA↔PA：六层全过，配对且不降级。"""
    report = evaluate(_input())
    assert report.paired is True
    assert report.degraded is False
    assert report.status_label == "可比"
    assert [v.layer for v in report.result.verdicts] == list(LAYERS)
    assert summarise_codes(report.result.verdicts) == ()


def test_ap_to_ap_pairs_through_six_layers():
    """AP↔AP：同为卧位，同向可比。"""
    paired = _paired(now_view="AP", prior_view="AP")
    report = evaluate(_input(paired=paired))
    assert report.paired is True
    assert report.status_label == "可比"


def test_cross_view_position_rejected_not_paired():
    """AP↔PA 交叉体位 → 判 CROSS_VIEWPOSITION，拒配、不出条目。"""
    paired = _paired(now_view="AP", prior_view="PA")
    report = evaluate(_input(paired=paired))
    verdict = report.result.verdict("体位")
    assert verdict.passed is False
    assert verdict.code is ReasonCode.CROSS_VIEWPOSITION
    assert verdict.code.severity is Severity.REJECT  # type: ignore[union-attr]
    assert report.paired is False
    assert report.status_label == "不可比-已拒配"
    with pytest.raises(ComparabilityRejected):
        evaluate_pairable(_input(paired=paired))


def test_view_position_verdict_is_direct_callable():
    """体位层可单独调用（供主路径分段判）。"""
    verdict = judge_view_position(_paired(now_view="PA", prior_view="AP"))
    assert verdict.code is ReasonCode.CROSS_VIEWPOSITION
    assert verdict.severity is Severity.REJECT
    assert judge_view_position(_paired()).passed is True


def test_missing_view_position_rejected():
    """一侧缺 ViewPosition 不猜体位。"""
    paired = _paired(now_view="", prior_view="PA")
    verdict = judge_view_position(paired)
    assert verdict.code is ReasonCode.VIEW_MISSING


def test_modality_and_body_part_mismatch_rejected():
    paired = _paired(now_modality="CT", prior_modality="DX")
    report = evaluate(_input(paired=paired))
    assert report.result.verdict("模态与部位").code is ReasonCode.MODALITY_MISMATCH
    assert report.paired is False

    paired = _paired(now_body="KNEE", prior_body="CHEST")
    report = evaluate(_input(paired=paired))
    assert report.result.verdict("模态与部位").code is ReasonCode.BODY_PART_MISMATCH
    assert report.paired is False


# ---------------------------------------------------------------------------
# 4. 几何容差边界：恰为容差判通过、超过判降级
# ---------------------------------------------------------------------------


def test_geometry_deviation_equal_to_tolerance_passes():
    """偏差**恰好等于** COMPARE_GEOMETRY_TOLERANCE → 判通过；容差再小一点即降级。

    用可精确表示的数构造：基准 1000 行 / 900 行，偏差恰为 0.1。
    """
    prior = _frame(rows=1000)
    now = _frame(rows=900)
    assert relative_deviation(900, 1000) == 0.10

    verdict, report = judge_geometry(prior, now, tolerance=0.10)
    assert verdict.passed is True, "偏差恰为容差应判通过（用 > 而非 >=）"
    assert report.worst == 0.10
    assert report.field == "rows"

    verdict, _ = judge_geometry(prior, now, tolerance=0.099)
    assert verdict.passed is False
    assert verdict.code is ReasonCode.GEOMETRY_OUT_OF_TOLERANCE
    assert verdict.code.severity is Severity.DEGRADE  # type: ignore[union-attr]
    assert measure_geometry(prior, now).worst == 0.10


def test_geometry_exact_tolerance_boundary_with_exact_decimal():
    """0.10 容差下的临界点：偏差 0.0999 通过 / 恰为 0.10 通过 / 0.101 降级。

    用 Rows 构造可精确表达的偏差（|Δ| / max(|a|,|b|)）：基准 1000 行 ——
    999 行偏差 0.0999、900 行偏差恰为 0.1000、899 行偏差 0.101。
    """
    prior = _frame(rows=1000)
    assert relative_deviation(1000, 1000) == 0.0
    for rows, should_pass in ((999, True), (900, True), (899, False)):
        now = _frame(rows=rows)
        dev = relative_deviation(rows, 1000)
        verdict, _ = judge_geometry(prior, now, tolerance=0.10)
        if should_pass:
            assert verdict.passed is True, f"rows={rows} 偏差 {dev:.4f} 应通过"
        else:
            assert verdict.code is ReasonCode.GEOMETRY_OUT_OF_TOLERANCE
            assert verdict.code.severity is Severity.DEGRADE  # type: ignore[union-attr]
    assert relative_deviation(900, 1000) == 0.1


def test_geometry_out_of_tolerance_still_produces_degraded_item():
    """几何越界 → 仍配对出条目，但标「不可比-已降级」（不静默拒配）。"""
    prior_frame = _frame(spacing=(0.15, 0.15), study_date="20250301")
    now_frame = _frame(spacing=(0.30, 0.15))  # 偏差 0.5，远超 0.10
    report = evaluate(_input(prior_frame=prior_frame, now_frame=now_frame))
    assert report.result.verdict("几何容差").code is ReasonCode.GEOMETRY_OUT_OF_TOLERANCE
    assert report.paired is True  # 仍出条目
    assert report.degraded is True
    assert report.status_label == DEGRADED_LABEL
    # 降级不抛异常
    assert evaluate_pairable(_input(prior_frame=prior_frame, now_frame=now_frame)).degraded is True


def test_geometry_field_missing_degrades_not_rejects():
    """缺 Rows/Columns → 无法核几何，降级（不是拒配）。"""
    prior_frame = FrameMeta(rows=0, columns=0, study_date="20250301")
    now_frame = _frame()
    verdict, _ = judge_geometry(prior_frame, now_frame, tolerance=0.10)
    assert verdict.code is ReasonCode.GEOMETRY_FIELD_MISSING
    assert verdict.code.severity is Severity.DEGRADE  # type: ignore[union-attr]
    report = evaluate(_input(prior_frame=prior_frame, now_frame=now_frame))
    assert report.paired is True and report.degraded is True


# ---------------------------------------------------------------------------
# 5. 显示条件
# ---------------------------------------------------------------------------


def test_display_condition_unmet_degrades():
    """两侧窗宽差异过大 → 降级。"""
    prior_frame = _frame(window_width=2048.0, window_center=1024.0, study_date="20250301")
    now_frame = _frame(window_width=4096.0, window_center=1024.0)
    verdict = judge_display_condition(prior_frame, now_frame, tolerance=0.10)
    assert verdict.code is ReasonCode.DISPLAY_CONDITION_UNMET
    assert verdict.code.severity is Severity.DEGRADE  # type: ignore[union-attr]


def test_display_condition_missing_on_one_side_degrades():
    prior_frame = _frame(window_width=None, window_center=None, study_date="20250301")
    now_frame = _frame()
    verdict = judge_display_condition(prior_frame, now_frame, tolerance=0.10)
    assert verdict.code is ReasonCode.DISPLAY_CONDITION_UNMET

    # 两侧都缺 → 由统一窗兜底，判通过
    both_missing = _frame(window_width=None, window_center=None)
    assert judge_display_condition(both_missing, both_missing, tolerance=0.10).passed is True


# ---------------------------------------------------------------------------
# 6. 时间窗：365 通过、366 降级
# ---------------------------------------------------------------------------


def test_interval_exactly_at_limit_passes():
    """间隔恰好 365 天 = COMPARE_MAX_INTERVAL_DAYS → 判通过。"""
    prior = _frame(study_date="20250301")
    now = _frame(study_date="20260301")  # 2025-03-01 → 2026-03-01 = 365 天
    verdict = judge_interval(prior, now, max_interval_days=365)
    assert verdict.passed is True, "365 天应判通过（等于上限）"
    assert "365" in verdict.detail


def test_interval_366_days_exceeds_and_degrades():
    """间隔 366 天 > 365 → 判「间隔超限」，降级但仍出条目。"""
    prior = _frame(study_date="20250301")
    now = _frame(study_date="20260302")  # 366 天
    verdict = judge_interval(prior, now, max_interval_days=365)
    assert verdict.code is ReasonCode.INTERVAL_EXCEEDED
    assert verdict.label == "间隔超限"
    assert verdict.code.severity is Severity.DEGRADE  # type: ignore[union-attr]

    report = evaluate(_input(prior_frame=prior, now_frame=now))
    assert report.paired is True
    assert report.degraded is True
    assert report.status_label == DEGRADED_LABEL
    assert ReasonCode.INTERVAL_EXCEEDED in report.result.degrade_codes
    # 降级不拒配
    assert evaluate_pairable(_input(prior_frame=prior, now_frame=now)).paired is True


def test_interval_missing_date_degrades():
    """StudyDate 缺失 → 降级标 DATE_MISSING，不猜时间窗。"""
    prior = _frame(study_date="")
    now = _frame()
    verdict = judge_interval(prior, now, max_interval_days=365)
    assert verdict.code is ReasonCode.DATE_MISSING


# ---------------------------------------------------------------------------
# 原因码可枚举性 + 汇总结构
# ---------------------------------------------------------------------------


def test_all_reason_codes_enumerable_with_layer_and_severity():
    codes = all_reason_codes()
    assert len(codes) == len(set(codes))
    for code in codes:
        assert code in CODE_LAYER
        assert code in CODE_SEVERITY
        assert CODE_LAYER[code] in LAYERS


def test_first_three_layers_reject_last_three_degrade():
    """①②③只能拒配；④⑤⑥只能降级（写进代码而非靠调用方记忆）。"""
    reject_layers = {"身份", "模态与部位", "体位"}
    for code in all_reason_codes():
        layer = CODE_LAYER[code]
        expected = Severity.REJECT if layer in reject_layers else Severity.DEGRADE
        assert CODE_SEVERITY[code] is expected, f"{code} 的处置级别与层不符"


def test_six_layers_always_returned_even_when_rejected():
    """拒配时后三层补「未判定」占位，界面不会出现空洞行。"""
    paired = _paired(now_view="PA", prior_view="AP")
    report = evaluate(_input(paired=paired))
    assert [v.layer for v in report.result.verdicts] == list(LAYERS)
    assert report.result.first_failed_layer == "体位"
    assert report.result.rejected_layer == "体位"
    for v in report.result.verdicts[3:]:
        assert v.code is None
        assert "未判定" in v.detail


def test_result_as_dict_is_json_friendly_and_has_no_patient_identity():
    import json

    report = evaluate(_input(prior_frame=_frame(study_date="20240301")))
    payload = report.result.as_dict()
    text = json.dumps(payload, ensure_ascii=False)
    assert "empi-" not in text
    assert payload["paired"] is True
    assert payload["status_label"] == DEGRADED_LABEL


def test_comparability_rejected_carries_layer_and_code():
    paired = _paired(now_view="PA", prior_view="AP")
    with pytest.raises(ComparabilityRejected) as exc:
        evaluate_pairable(_input(paired=paired))
    assert exc.value.layer == "体位"
    assert exc.value.code is ReasonCode.CROSS_VIEWPOSITION
    assert exc.value.codes == (ReasonCode.CROSS_VIEWPOSITION,)


def test_frame_meta_from_dataset_reads_dicom_fields():
    from pydicom.dataset import Dataset

    ds = Dataset()
    ds.Rows = 2048
    ds.Columns = 1024
    ds.PixelSpacing = [0.15, 0.15]
    ds.ImagePositionPatient = [-102.0, 0.0, 0.0]
    ds.WindowCenter = 1024
    ds.WindowWidth = 2048
    ds.StudyDate = "20260301"
    ds.ViewPosition = "PA"
    meta = FrameMeta.from_dataset(ds)
    assert meta.rows == 2048 and meta.columns == 1024
    assert meta.pixel_spacing == (0.15, 0.15)
    assert meta.image_position_patient == (-102.0, 0.0, 0.0)
    assert meta.window_center == 1024.0 and meta.window_width == 2048.0
    assert meta.study_date == "20260301"
    assert meta.has_geometry is True
