"""⑥ 时间窗层：间隔天数、日期解析与「判不了」的出口。

这层最危险的不是算错，是**算不出来却算成了 0**：StudyDate 空着时按
0 天判，两张十年前的片子会安静地判成「刚复查完」。所以本文件盯三件事：

- 边界：间隔 **恰好 365 天**通过、**366 天**超限（``<=`` 取闭区间）；
- 判不了：日期缺失 / 非法 / 精度不足，三种都返回**可枚举**状态，
  绝不折成 0 天或默认通过；
- 解析口径：DICOM DA 完整、非补零、带分隔符、带 DT 时间分量。
"""

from __future__ import annotations

from datetime import date

import pytest

from cxrc.matching.comparability import (
    DEGRADED_LABEL,
    ComparabilityInput,
    EntityHandle,
    FrameMeta,
    PairedSeries,
    ReasonCode,
    Severity,
    evaluate,
    judge_interval,
)
from cxrc.matching.interval import (
    DEFAULT_MAX_INTERVAL_DAYS,
    DatePrecision,
    DateStatus,
    IntervalStatus,
    evaluate_interval,
    interval_days,
    parse_study_date,
)


def _frame(*, study_date: str | None = "20260301") -> FrameMeta:
    return FrameMeta(
        rows=2048,
        columns=2048,
        pixel_spacing=(0.15, 0.15),
        image_position_patient=(0.0, 0.0, 0.0),
        window_center=1024.0,
        window_width=2048.0,
        study_date=study_date,
        view_position="PA",
    )


def _series(frame: FrameMeta, *, study_uid: str, series_uid: str):
    from cxrc.dicomweb.qido import SeriesCandidate

    return SeriesCandidate(
        study_instance_uid=study_uid,
        series_instance_uid=series_uid,
        modality="DX",
        body_part_examined="CHEST",
        view_position=frame.view_position,
        study_date=frame.study_date or "",
        instance_count=1,
    )


def _pair_input(prior: FrameMeta, now: FrameMeta) -> ComparabilityInput:
    handle = EntityHandle(empi="EMPI-<示例>-0001")
    paired = PairedSeries(
        accession_no="<示例检查号>",
        now=_series(now, study_uid="1.2.840.<示例>.20260301", series_uid="1.2.3.now"),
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
    )


# ---------------------------------------------------------------------------
# 1. 日期解析：DA 口径
# ---------------------------------------------------------------------------


def test_parse_full_da_and_dt_takes_day_precision():
    """DA 取到日；DT 带时间分量时只取前 8 位——日间隔里时间无意义。"""
    assert parse_study_date("20260301").value == date(2026, 3, 1)
    assert parse_study_date("20260301").precision is DatePrecision.DAY
    assert parse_study_date("20260301120000").value == date(2026, 3, 1)
    assert parse_study_date("20260301120000").has_day is True


def test_parse_non_padded_and_separated_dates():
    """非补零（2026331 = 2026-3-31）与带分隔符写法都取到日。"""
    assert parse_study_date("2026331").value == date(2026, 3, 31)
    assert parse_study_date("2026-03-01").value == date(2026, 3, 1)
    assert parse_study_date("2026 03 01").value == date(2026, 3, 1)
    # 6 位就是 YYYYMM，按月精度读，不硬拆成日
    assert parse_study_date("202612").precision is DatePrecision.YEAR_MONTH
    assert parse_study_date("202612").value == date(2026, 12, 1)


def test_parse_coarse_precision_keeps_precision_marker():
    """只到月/只到年时保留精度标记，交给调用方按区间判，不默认补成某一天。"""
    month = parse_study_date("202603")
    assert month.precision is DatePrecision.YEAR_MONTH
    assert month.has_day is False
    assert month.bounds() == (date(2026, 3, 1), date(2026, 3, 31))

    year = parse_study_date("2026")
    assert year.precision is DatePrecision.YEAR
    assert year.bounds() == (date(2026, 1, 1), date(2026, 12, 31))


def test_parse_missing_and_invalid_are_distinguished():
    """空值是「没有」，有值但非法是「有但不对」——两种都要可枚举。"""
    for empty in (None, "", "   "):
        parsed = parse_study_date(empty)
        assert parsed.status is DateStatus.MISSING
        assert parsed.ok is False

    for bad in ("20261301", "2026030", "notadate"):
        parsed = parse_study_date(bad)
        assert parsed.status is DateStatus.INVALID
        assert parsed.ok is False


# ---------------------------------------------------------------------------
# 2. 间隔天数：判不了返回 None，绝不折成 0
# ---------------------------------------------------------------------------


def test_interval_days_is_absolute_and_none_when_unparseable():
    """日期先后不保证，取绝对值；算不出返回 None，不折成 0 天。"""
    assert interval_days("20250301", "20260301") == 365
    assert interval_days("20260301", "20250301") == 365  # 换边同值
    assert interval_days("20250301", "") is None
    assert interval_days("20250301", "20261301") is None
    assert interval_days(None, None) is None


# ---------------------------------------------------------------------------
# 3. 边界：365 通过 / 366 超限
# ---------------------------------------------------------------------------


def test_boundary_365_passes_and_366_exceeds():
    """间隔 **恰好等于**上限判通过，超过一天判超限（闭区间取 ≤）。"""
    passing = evaluate_interval("20250301", "20260301", max_interval_days=365)
    assert passing.status is IntervalStatus.OK
    assert passing.passed is True
    assert passing.days == 365
    assert "365" in passing.detail

    exceeding = evaluate_interval("20250301", "20260302", max_interval_days=365)
    assert exceeding.status is IntervalStatus.EXCEEDED
    assert exceeding.passed is False
    assert exceeding.days == 366
    assert exceeding.days_min == exceeding.days_max == 366
    assert "365" in exceeding.detail


def test_default_limit_is_365_days():
    assert DEFAULT_MAX_INTERVAL_DAYS == 365
    assert evaluate_interval("20250301", "20260301").passed is True
    assert evaluate_interval("20250301", "20260302").status is IntervalStatus.EXCEEDED


def test_boundary_through_layer_verdict_keeps_item():
    """366 天穿过 judge_interval：降级但**仍出条目**，不拒配。"""
    verdict = judge_interval(
        _frame(study_date="20250301"), _frame(study_date="20260302"),
        max_interval_days=365,
    )
    assert verdict.passed is False
    assert verdict.code is ReasonCode.INTERVAL_EXCEEDED
    assert verdict.code.severity is Severity.DEGRADE  # type: ignore[union-attr]
    assert "366" in verdict.detail

    report = evaluate(_pair_input(_frame(study_date="20250301"), _frame(study_date="20260302")))
    assert report.paired is True
    assert report.degraded is True
    assert report.status_label == DEGRADED_LABEL
    assert report.result.verdict("时间窗").code is ReasonCode.INTERVAL_EXCEEDED
    assert report.result.rejected_layer is None  # 时间窗是降级层，不拒配


def test_boundary_pass_is_not_degraded():
    report = evaluate(_pair_input(_frame(study_date="20250301"), _frame(study_date="20260301")))
    assert report.degraded is False
    assert report.status_label == "可比"
    assert report.result.verdict("时间窗").passed is True


# ---------------------------------------------------------------------------
# 4. 判不了的三种出口：可枚举原因码，不默认 0 天
# ---------------------------------------------------------------------------


def test_missing_date_returns_date_missing_not_zero_days():
    """空 StudyDate → DATE_MISSING；间隔不是 0 天，是「算不出」。"""
    result = evaluate_interval("20250301", "")
    assert result.status is IntervalStatus.DATE_MISSING
    assert result.passed is False
    assert result.days is None
    assert result.days_min is None and result.days_max is None
    assert "缺失" in result.detail

    verdict = judge_interval(_frame(study_date="20250301"), _frame(study_date=""),
                             max_interval_days=365)
    assert verdict.code is ReasonCode.DATE_MISSING
    assert verdict.code.severity is Severity.DEGRADE  # type: ignore[union-attr]
    # 判不了 ≠ 静默通过：条目照出
    report = evaluate(_pair_input(_frame(study_date="20250301"), _frame(study_date="")))
    assert report.paired is True
    assert report.degraded is True


def test_invalid_date_returns_date_invalid_not_date_missing():
    """有值但非法（月 13、日 0）→ DATE_INVALID，与「没有日期」分开计。"""
    result = evaluate_interval("20261301", "20260301")
    assert result.status is IntervalStatus.DATE_INVALID
    assert result.days is None
    assert "历史片" in result.detail  # 点名是哪一侧

    assert evaluate_interval("20250301", "2026030").status is IntervalStatus.DATE_INVALID

    verdict = judge_interval(_frame(study_date="20261301"), _frame(study_date="20260301"),
                             max_interval_days=365)
    assert verdict.code is ReasonCode.DATE_INVALID
    assert verdict.code.severity is Severity.DEGRADE  # type: ignore[union-attr]


def test_coarse_precision_straddling_limit_is_insufficient():
    """只到月：两种取法一通过一超限 → 判不了，不挑一个当答案。"""
    # 历史片 2025-03、本次片 2026-03：最有利取法（历史片取 3-31、本次片取 3-01）
    # 差 335 天通过，最不利取法（3-01 / 3-31）差 395 天超限 → 跨线。
    result = evaluate_interval("202503", "202603", max_interval_days=365)
    assert result.status is IntervalStatus.DATE_PRECISION_INSUFFICIENT
    assert result.passed is False
    assert result.days is None
    assert result.days_min == 335
    assert result.days_max == 395
    assert "精度不足" in result.detail

    verdict = judge_interval(_frame(study_date="202503"), _frame(study_date="202603"),
                             max_interval_days=365)
    assert verdict.code is ReasonCode.DATE_PRECISION_INSUFFICIENT


def test_coarse_precision_definitely_within_limit_passes():
    """只到月但**怎么取都**在上限内 → 判通过，不因精度不足无谓降级。"""
    result = evaluate_interval("202512", "202603", max_interval_days=365)
    assert result.status is IntervalStatus.OK
    assert result.days_max <= 365


def test_coarse_precision_definitely_over_limit_exceeds():
    """只到年但**怎么取都**超限 → 判超限，不因精度不足卡在中间。"""
    result = evaluate_interval("2020", "2026", max_interval_days=365)
    assert result.status is IntervalStatus.EXCEEDED
    assert result.days_min > 365


# ---------------------------------------------------------------------------
# 5. 新增原因码在全局表里登记齐全
# ---------------------------------------------------------------------------


def test_interval_reason_codes_all_degrade_in_time_window_layer():
    """三个「判不了」原因码都属时间窗层、严重度降级，且标签可枚举。"""
    from cxrc.matching.comparability import CODE_LABELS, CODE_LAYER, CODE_SEVERITY

    for code in (
        ReasonCode.INTERVAL_EXCEEDED,
        ReasonCode.DATE_MISSING,
        ReasonCode.DATE_INVALID,
        ReasonCode.DATE_PRECISION_INSUFFICIENT,
    ):
        assert CODE_LAYER[code] == "时间窗"
        assert CODE_SEVERITY[code] is Severity.DEGRADE
        assert CODE_LABELS[code]


def test_evaluate_interval_as_dict_carries_no_patient_field():
    """时间窗判据只吃日期，导出字典里不带任何患者可识别字段。"""
    payload = evaluate_interval("20250301", "20260302", max_interval_days=365).as_dict()
    assert set(payload) == {
        "status",
        "passed",
        "days",
        "days_min",
        "days_max",
        "max_interval_days",
        "prior_precision",
        "now_precision",
        "detail",
    }
    assert payload["status"] == "exceeded"
    assert not any("patient" in k.lower() or "empi" in k.lower() for k in payload)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2026-03-01", date(2026, 3, 1)),
        ("20260301", date(2026, 3, 1)),
        ("20260301120000", date(2026, 3, 1)),
        ("2026331", date(2026, 3, 31)),
    ],
)
def test_parse_accepts_equivalent_writings(raw: str, expected: date):
    """同一日期的几种写法必须归一到同一天，否则同一对片子会算出不同间隔。"""
    assert parse_study_date(raw).value == expected