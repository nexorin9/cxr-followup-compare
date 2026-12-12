"""④ 几何容差层：精确度量 + 三点临界 + 缺失不默认通过。

六层判据里只有几何会算错还不报错，所以这里把「算」和「比」分开盯：

- 度量：中心偏移（mm 与相对量）、行列数差、PixelSpacing 相对偏差；
- 临界：0.0999 / 0.1000 / 0.1001 → 通过 / 通过 / 降级；
- 缺失：缺 Rows/Columns 判**不足以判定**，缺 PixelSpacing 判降级，
  两种都不静默通过，越界时条目仍产出并带「不可比-已降级」标记。
"""

from __future__ import annotations

import math

import pytest

from cxrc.matching.comparability import (
    DEGRADED_LABEL,
    ComparabilityInput,
    ComparabilityReport,
    EntityHandle,
    FrameMeta,
    PairedSeries,
    ReasonCode,
    Severity,
    evaluate,
    judge_geometry,
)
from cxrc.matching.geometry import (
    GEOMETRY_BOUNDARY_EPS,
    GEOMETRY_FIELDS,
    GEOMETRY_TOLERANCE,
    GeometryStatus,
    center_deviation,
    center_offset_mm,
    diagonal_extent_mm,
    evaluate_geometry,
    has_pixel_spacing,
    measure_geometry,
    pixel_center_mm,
    relative_deviation,
    within_tolerance,
)

# 基准帧：胸片常见的 2048×2048、0.15 mm 像素、床旁正位
_BASE_ROWS = 2048
_BASE_SPACING = (0.15, 0.15)


def _frame(
    *,
    rows: int = _BASE_ROWS,
    columns: int | None = None,
    spacing: tuple[float, float] = _BASE_SPACING,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    study_date: str = "20260301",
) -> FrameMeta:
    return FrameMeta(
        rows=rows,
        columns=rows if columns is None else columns,
        pixel_spacing=spacing,
        image_position_patient=origin,
        window_center=1024.0,
        window_width=2048.0,
        study_date=study_date,
        view_position="PA",
    )


def _rows_for(deviation: float, base: int = 10000) -> int:
    """构造出相对偏差恰为 ``deviation`` 的行数。

    取 base=10000 使 ``|base - rows| / base`` 在双精度下可精确表达，
    临界用例因此不含表示误差（``0.0999`` / ``0.1000`` / ``0.1001``）。
    """
    return round(base * (1.0 - deviation))


# ---------------------------------------------------------------------------
# 1. 度量：中心偏移 / 行列数差 / 像素间距相对偏差
# ---------------------------------------------------------------------------


def test_relative_deviation_is_symmetric_and_zero_safe():
    assert relative_deviation(1000, 900) == pytest.approx(0.1)
    assert relative_deviation(900, 1000) == pytest.approx(0.1)  # 换边不漂移
    assert relative_deviation(-1000, 900) == pytest.approx(0.1)  # 取绝对值，符号不影响
    assert relative_deviation(1000, 1000) == 0.0
    assert relative_deviation(0.0, 0.0) == 0.0  # 无几何差异可言，不炸


def test_pixel_center_uses_ipp_plus_half_matrix_in_mm():
    """像素中心 = IPP + (Columns/2 × 列间距, Rows/2 × 行间距, z)。"""
    meta = _frame(origin=(10.0, 20.0, 0.5), spacing=(0.2, 0.2))
    center = pixel_center_mm(meta)
    assert center is not None
    assert center == pytest.approx(
        (10.0 + _BASE_ROWS / 2 * 0.2, 20.0 + _BASE_ROWS / 2 * 0.2, 0.5)
    )


def test_center_offset_detects_shift_that_ipp_alone_misses():
    """IPP 相同、行列数不同 → 中心平移，只比 IPP 会漏掉这种错位。"""
    prior = _frame(rows=2048, columns=2048)
    now = _frame(rows=1900, columns=2048)  # IPP 与 spacing 完全相同，只改行数
    assert prior.image_position_patient == now.image_position_patient

    offset_mm = center_offset_mm(prior, now)
    assert offset_mm is not None
    assert offset_mm == pytest.approx((2048 - 1900) / 2 * 0.15)  # 148/2 × 0.15 = 11.1 mm

    report = measure_geometry(prior, now)
    assert report.center_offset_mm == pytest.approx(11.1, abs=1e-9)
    assert report.center_dev > 0.0
    # 中心偏移并入 origin 那一路对外报，不新增字段名
    assert report.origin_dev == pytest.approx(report.center_dev)
    assert report.field in GEOMETRY_FIELDS


def test_center_deviation_normalized_by_diagonal_extent():
    """mm 距离要除以对角跨度，才和行列/间距的相对偏差同一量纲。"""
    prior = _frame(rows=2048, columns=2048)
    now = _frame(rows=1900, columns=2048)
    extent = diagonal_extent_mm(prior)
    assert extent == pytest.approx(math.hypot(2048 * 0.15, 2048 * 0.15))
    assert center_deviation(prior, now) == pytest.approx(11.1 / extent)


def test_measure_geometry_reports_rows_columns_and_spacing_deviations():
    prior = _frame()
    now = _frame(
        rows=2000,
        columns=2100,
        spacing=(0.30, 0.15),
        origin=(1.0, 0.0, 0.0),
    )
    report = measure_geometry(prior, now)
    assert report.rows_dev == pytest.approx(relative_deviation(2000, 2048))
    assert report.columns_dev == pytest.approx(relative_deviation(2100, 2048))
    assert report.spacing_dev == pytest.approx(relative_deviation(0.30, 0.15))
    assert report.rows_delta == -48
    assert report.columns_delta == 52
    assert report.worst == pytest.approx(max(report.rows_dev, report.columns_dev, report.spacing_dev, report.origin_dev))
    assert report.field in GEOMETRY_FIELDS
    assert report.missing_fields == ()
    assert report.measurable is True

    payload = report.as_dict()
    assert payload["field"] == report.field
    assert payload["missing_fields"] == []
    assert payload["rows_delta"] == -48


def test_pixel_spacing_deviation_takes_worse_axis():
    prior = _frame(spacing=(0.15, 0.15))
    now = _frame(spacing=(0.16, 0.30))
    report = measure_geometry(prior, now)
    assert report.spacing_dev == pytest.approx(relative_deviation(0.30, 0.15))


# ---------------------------------------------------------------------------
# 2. 三点临界：0.0999 / 0.1000 / 0.1001
# ---------------------------------------------------------------------------


def test_three_point_boundary_0999_1000_1001():
    """容差 0.10 下：0.0999 通过、**恰好 0.1000 通过**、0.1001 降级。"""
    base = 10000
    prior = _frame(rows=base, columns=base, spacing=(0.15, 0.15))

    for deviation, should_pass in ((0.0999, True), (0.1000, True), (0.1001, False)):
        rows = _rows_for(deviation, base)
        now = _frame(rows=rows, columns=base)  # 只动行数，偏差落在 rows 那一项
        report = measure_geometry(prior, now)

        # 临界偏差确实落在预期的那一档上（本档就是行数偏差）
        assert report.rows_dev == pytest.approx(deviation, abs=1e-12)
        assert report.field == "rows"

        evaluation = evaluate_geometry(prior, now, tolerance=GEOMETRY_TOLERANCE)
        if should_pass:
            assert evaluation.status is GeometryStatus.PASS, (
                f"偏差 {report.rows_dev:.4f} ≤ 容差 {GEOMETRY_TOLERANCE} 应通过"
            )
            assert evaluation.passed is True
        else:
            assert evaluation.status is GeometryStatus.DEGRADE
            assert report.worst > GEOMETRY_TOLERANCE
            assert f"{report.worst:.4f}" in evaluation.detail

    # 三点的具体数值，避免上表的循环把断言变虚
    assert relative_deviation(_rows_for(0.0999), base) == pytest.approx(0.0999, abs=1e-12)
    assert relative_deviation(_rows_for(0.1000), base) == pytest.approx(0.1000, abs=1e-12)
    assert relative_deviation(_rows_for(0.1001), base) == pytest.approx(0.1001, abs=1e-12)


def test_boundary_is_inclusive_at_tolerance_and_strict_above():
    """``within_tolerance`` 用 ≤：等于容差通过，超过一个 ulp 就降级。"""
    assert within_tolerance(0.0999, 0.10) is True
    assert within_tolerance(0.10, 0.10) is True
    assert within_tolerance(0.10 + GEOMETRY_BOUNDARY_EPS / 2, 0.10) is True
    assert within_tolerance(0.10 + 1e-6, 0.10) is False  # 真正越界不因余量放行
    assert within_tolerance(0.1001, 0.10) is False


def test_three_point_boundary_end_to_end_through_layer_verdict():
    """同一组三点穿过 judge_geometry：0.1001 → 降级但仍出条目。"""
    base = 10000
    prior_frame = _frame(rows=base, columns=base, study_date="20250301")

    for deviation, should_pass in ((0.0999, True), (0.1000, True), (0.1001, False)):
        rows = _rows_for(deviation, base)
        now_frame = _frame(rows=rows, columns=base)
        verdict, report = judge_geometry(prior_frame, now_frame, tolerance=GEOMETRY_TOLERANCE)

        if should_pass:
            assert verdict.passed is True, f"偏差 {deviation:.4f} 应通过"
            assert report.worst <= GEOMETRY_TOLERANCE
        else:
            assert verdict.passed is False
            assert verdict.code is ReasonCode.GEOMETRY_OUT_OF_TOLERANCE
            assert verdict.code.severity is Severity.DEGRADE  # type: ignore[union-attr]
            assert report.worst > GEOMETRY_TOLERANCE
            assert report.missing_fields == ()  # 是越界，不是缺字段


# ---------------------------------------------------------------------------
# 3. 越界仍出条目（降级，不拒配）
# ---------------------------------------------------------------------------


def _pair_input(prior: FrameMeta, now: FrameMeta) -> ComparabilityInput:
    handle = EntityHandle(empi="EMPI-<示例>-0001")
    paired = PairedSeries(
        accession_no="<示例检查号>",
        now=_series(now),
        prior=_series(prior, study_uid="1.2.840.<示例>.20250101", series_uid="1.2.3.prior"),
        now_sop_instance_uid="1.2.3.now.sop",
        prior_sop_instance_uid="1.2.3.prior.sop",
    )
    return ComparabilityInput(
        handle=handle,
        prior_handle=handle,
        accession_no="<示例检查号>",
        paired=paired,
        prior_frame=prior,
        now_frame=now,
        geometry_tolerance=GEOMETRY_TOLERANCE,
    )


def _series(frame: FrameMeta, *, study_uid: str = "1.2.840.<示例>.20260301", series_uid: str = "1.2.3.now"):
    from cxrc.dicomweb.qido import SeriesCandidate

    return SeriesCandidate(
        study_instance_uid=study_uid,
        series_instance_uid=series_uid,
        modality="DX",
        body_part_examined="CHEST",
        view_position=frame.view_position,
        study_date=frame.study_date,
        instance_count=1,
    )


def test_out_of_tolerance_still_produces_degraded_item():
    """0.1001 越界 → 条目照出，标「不可比-已降级」，不静默丢片。"""
    base = 10000
    prior_frame = _frame(rows=base, columns=base, study_date="20250301")
    now_frame = _frame(rows=_rows_for(0.1001, base), columns=base)

    report: ComparabilityReport = evaluate(_pair_input(prior_frame, now_frame))
    assert report.paired is True  # 仍出条目
    assert report.degraded is True
    assert report.status_label == DEGRADED_LABEL
    assert report.result.verdict("几何容差").code is ReasonCode.GEOMETRY_OUT_OF_TOLERANCE
    assert report.result.rejected_layer is None  # 拒配层没有被触发


def test_boundary_pass_pair_is_not_degraded():
    base = 10000
    prior_frame = _frame(rows=base, columns=base, study_date="20250301")
    now_frame = _frame(rows=_rows_for(0.1000, base), columns=base)

    report = evaluate(_pair_input(prior_frame, now_frame))
    assert report.degraded is False
    assert report.status_label == "可比"
    assert report.result.verdict("几何容差").passed is True


# ---------------------------------------------------------------------------
# 4. 缺失：不默认通过
# ---------------------------------------------------------------------------


def test_missing_rows_or_columns_is_insufficient_not_pass():
    prior_frame = FrameMeta(rows=0, columns=0, study_date="20250301")
    now_frame = _frame()

    evaluation = evaluate_geometry(prior_frame, now_frame, tolerance=GEOMETRY_TOLERANCE)
    assert evaluation.status is GeometryStatus.INSUFFICIENT
    assert evaluation.passed is False  # 不足以判定 ≠ 通过
    assert evaluation.measurable is False
    assert evaluation.report.worst == float("inf")
    assert evaluation.report.measurable is False
    assert set(evaluation.missing_fields) == {"rows", "columns"}

    verdict, report = judge_geometry(prior_frame, now_frame, tolerance=GEOMETRY_TOLERANCE)
    assert verdict.passed is False
    assert verdict.code is ReasonCode.GEOMETRY_FIELD_MISSING
    assert verdict.code.severity is Severity.DEGRADE  # type: ignore[union-attr]
    assert "Rows" in verdict.detail or "rows" in verdict.detail
    assert math.isinf(report.worst)


def test_missing_pixel_spacing_degrades_but_keeps_measuring_rows():
    """缺 PixelSpacing：间距与中心偏移不可算 → 降级并点名缺哪项，不按 0 糊过去。"""
    prior_frame = _frame(spacing=(0.0, 0.0))
    now_frame = _frame(rows=2040)

    assert has_pixel_spacing(prior_frame) is False
    assert center_offset_mm(prior_frame, now_frame) is None
    assert center_deviation(prior_frame, now_frame) is None

    evaluation = evaluate_geometry(prior_frame, now_frame, tolerance=GEOMETRY_TOLERANCE)
    assert evaluation.status is GeometryStatus.DEGRADE
    assert evaluation.passed is False
    assert evaluation.missing_fields == ("spacing",)
    assert "spacing" in evaluation.detail
    # 行列那一项照算不误，降级不是把整层丢掉
    assert evaluation.report.rows_dev == pytest.approx(relative_deviation(2040, 2048))
    assert evaluation.report.rows_delta == -8

    verdict, _ = judge_geometry(prior_frame, now_frame, tolerance=GEOMETRY_TOLERANCE)
    assert verdict.code is ReasonCode.GEOMETRY_FIELD_MISSING


def test_missing_geometry_still_yields_item_for_human_review():
    prior_frame = _frame(rows=2048, columns=2048, study_date="20250301")
    now_frame = _frame(rows=2040, columns=2040, spacing=(0.0, 0.0))  # 缺 PixelSpacing

    report = evaluate(_pair_input(prior_frame, now_frame))
    assert report.paired is True
    assert report.degraded is True
    assert report.status_label == DEGRADED_LABEL
    assert report.result.verdict("几何容差").code is ReasonCode.GEOMETRY_FIELD_MISSING


def test_no_geometry_field_ever_leaks_patient_identifier():
    """几何度量只吃几何量，报告里不含任何患者可识别字段。"""
    report = measure_geometry(_frame(), _frame(rows=1900))
    keys = set(report.as_dict())
    assert keys <= {
        "rows_dev",
        "columns_dev",
        "spacing_dev",
        "origin_dev",
        "worst",
        "field",
        "center_offset_mm",
        "center_dev",
        "rows_delta",
        "columns_delta",
        "missing_fields",
    }
    assert not any("patient" in k.lower() or "empi" in k.lower() for k in keys)