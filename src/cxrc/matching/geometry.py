"""④ 几何容差层：精确度量与三点临界。

六层判据里只有④ 需要**算数**——①②③ 看标签就能判，几何要拿两帧的
DICOM 几何字段做除法。算错了不会报错，只会安静地把两张几何不同的片子
判成「可比」，所以度量单独成文件、单独测。

度量口径（写死在这里，调用方不猜）：

======================  ==================================================
度量                    定义
======================  ==================================================
``rows_dev``            ``|Rows_now - Rows_prior| / max(|·|, |·|)``
``columns_dev``         同上，按 Columns
``spacing_dev``         PixelSpacing 两个轴取较大的相对偏差
``origin_dev``          ImagePositionPatient 三个轴取较大的相对偏差
``center_dev``          两帧**像素中心**的 mm 距离 / 较大的对角物理跨度
======================  ==================================================

``origin`` 对外报的名字仍是 ``origin``：中心点由 IPP 与行列数推出，
与 IPP 同源，二者取大者后越界文案统一说「定位/取景偏差」，不新增字段名。

相对偏差一律用 ``|a - b| / max(|a|, |b|)``：对称、不因拿当前片还是
历史片当基准而漂移，两端谁新谁旧都算出同一个数。

**边界口径**：偏差**恰好等于**容差 → 通过（``<=``），超过 → 降级。
浮点上「恰好等于」可能因表示误差落到容差上方一两个 ulp，故比较时留
:data:`GEOMETRY_BOUNDARY_EPS` 的余量：只吸收表示误差（1e-12 量级），
放宽到不足以吞掉任何一个真正越界的量。

**缺失口径**：不足以判定 ≠ 默认通过。``Rows``/``Columns`` 缺 → 整层
:attr:`GeometryStatus.INSUFFICIENT`；``PixelSpacing`` 缺 → 该项度量
不可算，层判**降级**并列出缺哪项，条目照出（医师需要知道这次几何只
核了一半），交人工复核。两种情况都不静默通过。

本模块不含任何患者可识别字段，只吃 :class:`~cxrc.matching.comparability.
FrameMeta` 里的几何量。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - 仅类型用，避免与 comparability 循环导入
    from .comparability import FrameMeta

__all__ = [
    "GEOMETRY_BOUNDARY_EPS",
    "GEOMETRY_FIELDS",
    "GEOMETRY_TOLERANCE",
    "GeometryEvaluation",
    "GeometryReport",
    "GeometryStatus",
    "center_deviation",
    "center_offset_mm",
    "diagonal_extent_mm",
    "evaluate_geometry",
    "has_pixel_matrix",
    "has_pixel_spacing",
    "measure_geometry",
    "pixel_center_mm",
    "relative_deviation",
    "within_tolerance",
]

#: 设计上限，**不是**现场统计出来的分布值；要按科室实测调，走配置项
#: ``COMPARE_GEOMETRY_TOLERANCE``，不在代码里改。
GEOMETRY_TOLERANCE = 0.10

#: 只吸收浮点表示误差（相对 1.0 量级的双精度 ulp 约 2.2e-16）。
GEOMETRY_BOUNDARY_EPS = 1e-12

#: 越界文案里对外报的几何字段名，顺序即同值时的优先次序。
GEOMETRY_FIELDS = ("rows", "columns", "spacing", "origin")


# ---------------------------------------------------------------------------
# 基础度量
# ---------------------------------------------------------------------------


def relative_deviation(a: float, b: float) -> float:
    """相对偏差 ``|a - b| / max(|a|, |b|)``。

    用「较大者」做分母：对称、不会因选谁当前片而漂移 —— 换句话说同一对
    片子先算一次或后算一次，得到的数完全相同，进审计台账才站得住。
    两者都为 0 时返回 0.0（无几何差异可言）。
    """
    aa, bb = abs(float(a)), abs(float(b))
    base = max(aa, bb)
    if base == 0.0:
        return 0.0
    return abs(aa - bb) / base


def has_pixel_matrix(meta: "FrameMeta") -> bool:
    """Rows/Columns 是否可用（两者都要 > 0）。"""
    return int(meta.rows) > 0 and int(meta.columns) > 0


def has_pixel_spacing(meta: "FrameMeta") -> bool:
    """PixelSpacing 两个轴是否都为正数。

    DICOM 里 PixelSpacing 是 ``(行间距, 列间距)``，单位 mm。缺这一项，
    行列数即便齐全也算不出物理取景，中心偏移无从谈起。
    """
    try:
        row_sp, col_sp = float(meta.pixel_spacing[0]), float(meta.pixel_spacing[1])
    except (TypeError, IndexError, ValueError):
        return False
    return row_sp > 0.0 and col_sp > 0.0


def diagonal_extent_mm(meta: "FrameMeta") -> float | None:
    """画面对角物理跨度（mm）。缺像素阵列或 PixelSpacing 时返回 ``None``。"""
    if not has_pixel_matrix(meta) or not has_pixel_spacing(meta):
        return None
    row_sp, col_sp = float(meta.pixel_spacing[0]), float(meta.pixel_spacing[1])
    height = float(meta.rows) * row_sp
    width = float(meta.columns) * col_sp
    return math.hypot(width, height)


def pixel_center_mm(meta: "FrameMeta") -> tuple[float, float, float] | None:
    """像素矩阵**中心**在患者坐标系里的 mm 位置。

    ``ImagePositionPatient`` 是左上角第一个体素中心，故中心为::

        x = ipp[0] + Columns / 2 * 列间距
        y = ipp[1] + Rows    / 2 * 行间距
        z = ipp[2]

    这是本层比「IPP 原值」多出来的那一下：同一张床位上前后两次拍片，
    IPP 常相同而行列数不同，中心点会平移 —— 只比 IPP 会漏掉这种错位。
    """
    if not has_pixel_matrix(meta) or not has_pixel_spacing(meta):
        return None
    row_sp, col_sp = float(meta.pixel_spacing[0]), float(meta.pixel_spacing[1])
    ipp = meta.image_position_patient
    return (
        float(ipp[0]) + float(meta.columns) / 2.0 * col_sp,
        float(ipp[1]) + float(meta.rows) / 2.0 * row_sp,
        float(ipp[2]),
    )


def center_offset_mm(prior: "FrameMeta", now: "FrameMeta") -> float | None:
    """两帧像素中心的 mm 距离；任一帧缺几何返回 ``None``。"""
    a = pixel_center_mm(prior)
    b = pixel_center_mm(now)
    if a is None or b is None:
        return None
    return math.dist(a, b)


def center_deviation(prior: "FrameMeta", now: "FrameMeta") -> float | None:
    """中心偏移的**相对**量：mm 距离 / 较大的对角物理跨度。

    归一化到 0~1 才能和行列/间距的相对偏差放在一起比容差；否则
    「差 3 mm」在 30 cm 的胸片上不算事、在手指骨片上就算事。
    跨度取两帧较大者，与相对偏差同一套对称口径。
    """
    offset = center_offset_mm(prior, now)
    if offset is None:
        return None
    base = max(
        diagonal_extent_mm(prior) or 0.0,
        diagonal_extent_mm(now) or 0.0,
    )
    if base == 0.0:
        return 0.0
    return offset / base


def within_tolerance(value: float, tolerance: float) -> bool:
    """偏差 ≤ 容差判通过（含恰好等于）。"""
    return value <= tolerance + GEOMETRY_BOUNDARY_EPS


# ---------------------------------------------------------------------------
# 度量报告
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GeometryReport:
    """一次几何度量的全部数值。

    前六项是原有对外契约（比较/排序/审计都读它）；``center_*``、
    ``*_delta`` 与 ``missing_fields`` 是本层补的精度与缺失交代，
    都有默认值，位置构造照旧成立。
    """

    rows_dev: float
    columns_dev: float
    spacing_dev: float
    origin_dev: float
    worst: float
    field: str
    center_offset_mm: float | None = None
    center_dev: float = 0.0
    rows_delta: int = 0
    columns_delta: int = 0
    missing_fields: tuple[str, ...] = ()

    @property
    def measurable(self) -> bool:
        """该报告是否有可判定的度量（Rows/Columns 齐全）。"""
        return math.isfinite(self.worst)

    def as_dict(self) -> dict[str, object]:
        return {
            "rows_dev": round(self.rows_dev, 6),
            "columns_dev": round(self.columns_dev, 6),
            "spacing_dev": round(self.spacing_dev, 6),
            "origin_dev": round(self.origin_dev, 6),
            "worst": None if not math.isfinite(self.worst) else round(self.worst, 6),
            "field": self.field,
            "center_offset_mm": (
                None if self.center_offset_mm is None else round(self.center_offset_mm, 4)
            ),
            "center_dev": round(self.center_dev, 6),
            "rows_delta": self.rows_delta,
            "columns_delta": self.columns_delta,
            "missing_fields": list(self.missing_fields),
        }


def measure_geometry(prior: "FrameMeta", now: "FrameMeta") -> GeometryReport:
    """算全套几何度量 + 缺失交代。缺失不按 0 偏差糊过去。"""
    missing: list[str] = []
    for meta in (prior, now):
        if int(meta.rows) <= 0 and "rows" not in missing:
            missing.append("rows")
        if int(meta.columns) <= 0 and "columns" not in missing:
            missing.append("columns")

    if "rows" in missing or "columns" in missing:
        # 连画幅都说不清 → 无从谈偏差，直接交 INSUFFICIENT，worst 用 inf 顶到末位
        return GeometryReport(
            0.0,
            0.0,
            0.0,
            0.0,
            float("inf"),
            "rows" if "rows" in missing else "columns",
            missing_fields=tuple(missing),
        )

    rows_dev = relative_deviation(now.rows, prior.rows)
    columns_dev = relative_deviation(now.columns, prior.columns)

    ipp = now.image_position_patient
    base_ipp = prior.image_position_patient
    origin_axis_dev = max(relative_deviation(ipp[i], base_ipp[i]) for i in range(3))

    if has_pixel_spacing(prior) and has_pixel_spacing(now):
        spacing_dev = max(
            relative_deviation(now.pixel_spacing[0], prior.pixel_spacing[0]),
            relative_deviation(now.pixel_spacing[1], prior.pixel_spacing[1]),
        )
        offset_mm = center_offset_mm(prior, now)
        center_dev = center_deviation(prior, now) or 0.0
    else:
        missing.append("spacing")
        spacing_dev = 0.0
        offset_mm = None
        center_dev = 0.0

    # IPP 轴偏差与中心偏移同源，对外统一报 origin
    origin_dev = max(origin_axis_dev, center_dev)

    pairs = (
        ("rows", rows_dev),
        ("columns", columns_dev),
        ("spacing", spacing_dev),
        ("origin", origin_dev),
    )
    field, worst = max(pairs, key=lambda kv: (kv[1], GEOMETRY_FIELDS.index(kv[0])))

    return GeometryReport(
        rows_dev,
        columns_dev,
        spacing_dev,
        origin_dev,
        worst,
        field,
        center_offset_mm=offset_mm,
        center_dev=center_dev,
        rows_delta=int(now.rows) - int(prior.rows),
        columns_delta=int(now.columns) - int(prior.columns),
        missing_fields=tuple(missing),
    )


# ---------------------------------------------------------------------------
# 阈值判定
# ---------------------------------------------------------------------------


class GeometryStatus(str, Enum):
    """④ 层的判定结果。降级与不可判都不等于「通过」。"""

    PASS = "PASS"
    DEGRADE = "DEGRADE"
    INSUFFICIENT = "INSUFFICIENT"


@dataclass(frozen=True)
class GeometryEvaluation:
    status: GeometryStatus
    report: GeometryReport
    tolerance: float
    detail: str

    @property
    def passed(self) -> bool:
        return self.status is GeometryStatus.PASS

    @property
    def measurable(self) -> bool:
        return self.status is not GeometryStatus.INSUFFICIENT

    @property
    def missing_fields(self) -> tuple[str, ...]:
        return self.report.missing_fields


def evaluate_geometry(
    prior: "FrameMeta",
    now: "FrameMeta",
    *,
    tolerance: float = GEOMETRY_TOLERANCE,
) -> GeometryEvaluation:
    """几何容差判定：偏差 ≤ 容差通过，超过降级，缺字段不可判。

    越界**不出条目**是错的 —— 医师仍需要看到差异，只需知道这次对比是
    降级的。所以这里只降级、不拒配，由调用层决定是否出条目。
    """
    report = measure_geometry(prior, now)

    hard_missing = [f for f in report.missing_fields if f in ("rows", "columns")]
    if hard_missing:
        return GeometryEvaluation(
            GeometryStatus.INSUFFICIENT,
            report,
            tolerance,
            f"缺 {'/'.join(hard_missing)}，无法核几何",
        )

    soft_missing = [f for f in report.missing_fields if f not in ("rows", "columns")]
    if soft_missing:
        return GeometryEvaluation(
            GeometryStatus.DEGRADE,
            report,
            tolerance,
            f"缺 {'/'.join(soft_missing)}，几何只核了其余项",
        )

    if not within_tolerance(report.worst, tolerance):
        return GeometryEvaluation(
            GeometryStatus.DEGRADE,
            report,
            tolerance,
            f"{report.field} 偏差 {report.worst:.4f} > 容差 {tolerance:.4f}",
        )

    return GeometryEvaluation(
        GeometryStatus.PASS,
        report,
        tolerance,
        f"{report.field} 偏差 {report.worst:.4f} ≤ 容差 {tolerance:.4f}",
    )