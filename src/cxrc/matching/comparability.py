"""可比性六层判据（含边界与降级）。

回答一个问题：**这两张片子能不能放在一起比？** 六层全过才配对，
逐层返回 ``(通过, 原因码)``；原因码是**可枚举**的（:class:`ReasonCode`），
界面、审计与测试都按码取值，不匹配中文文案。

六层：

======  ==========================  ================================
层      判据                       越界后果
======  ==========================  ================================
① 身份  四键一致、无歧义           **拒配**（歧义即拒，绝不猜）
② 模态与部位  Modality/BodyPart    **拒配**
③ 体位  ViewPosition 同向           **拒配**（PA↔AP 交叉不默认配对）
④ 几何容差  尺寸/间距偏差 ≤ 容差    **降级**：仍出条目，标「不可比-已降级」
⑤ 显示条件  窗宽窗位可比            **降级**：同上
⑥ 时间窗  间隔 ≤ 最大天数           **降级**：标「间隔超限」
======  ==========================  ================================

拒配与降级的差别是产品承诺：**歧义宁可不出条目也不错配**（错配出的
「变化」会被医师当真实结论写进报告）；而几何/显示/时间这类**已知有偏差
但仍可辨认**的情形，静默丢掉同样有害——医师需要知道「这次比的是一张
间隔两年、几何不一致的片子」，所以出条目并降级，交人工复核。

边界口径（写死在这里，不留给调用方猜）：

- 偏差 **恰好等于** 容差 → 通过；**超过** 容差 → 降级（``<=`` 而非 ``<``）。
- 间隔天数 **恰好等于** 上限 → 通过；超过 → 降级。
- 日期缺失或不可解析 → 降级并标 ``DATE_MISSING``，不猜时间窗。

脱敏纪律：本模块只接收 :class:`~cxrc.matching.identity.EntityHandle`，
不接触 ``PatientID`` 原值，判定结果里也不含任何患者可识别字段。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from .identity import EntityHandle, PairedSeries, PairingReasonCode, PairingRejected
from .interval import (
    DEFAULT_MAX_INTERVAL_DAYS,
    DatePrecision as _DatePrecision,
    DateStatus as _DateStatus,
    IntervalEvaluation as _IntervalEvaluation,
    IntervalStatus,
    ParsedStudyDate as _ParsedStudyDate,
    evaluate_interval,
    interval_days,
    parse_study_date,
)
from .geometry import (
    GEOMETRY_BOUNDARY_EPS,
    GEOMETRY_FIELDS as _GEOMETRY_FIELDS,
    GEOMETRY_TOLERANCE as _GEOMETRY_TOLERANCE,
    GeometryReport as _GeometryReport,
    GeometryStatus,
    evaluate_geometry,
    measure_geometry as _measure_geometry,
    relative_deviation as _relative_deviation,
)
from .view_display import (
    BODY_PART_ALIASES as _BODY_PART_ALIASES,
    CROSS_VIEW_PAIRS as _CROSS_VIEW_PAIRS,
    MODALITY_ALIASES as _MODALITY_ALIASES,
    VIEW_ALIASES as _VIEW_ALIASES,
    BodyPartStatus,
    DisplayEvaluation as _DisplayEvaluation,
    DisplayStatus,
    ModalityStatus,
    UnifiedWindow,
    ViewStatus,
    WindowSource as _WindowSource,
    evaluate_display_condition,
    evaluate_modality_body_part,
    evaluate_view_position,
    normalize_body_part as _normalize_body_part,
    normalize_modality as _normalize_modality,
    normalize_view_position as _normalize_view_position,
    select_unified_window as _select_unified_window,
    unify_window_params as _unify_window_params,
)

# ---------------------------------------------------------------------------
# 层与原因码
# ---------------------------------------------------------------------------

#: 六层的稳定标识（顺序即判定顺序；界面按此渲染「卡在第几层」）
LAYERS: tuple[str, ...] = (
    "身份",
    "模态与部位",
    "体位",
    "几何容差",
    "显示条件",
    "时间窗",
)


class Severity(str, Enum):
    """原因码的处置级别。"""

    #: 拒绝配对——不产出任何条目
    REJECT = "拒配"
    #: 仍产出条目，但标「不可比-已降级」，须人工复核
    DEGRADE = "降级"


class ReasonCode(str, Enum):
    """可枚举的失败原因码。

    每个码绑定**唯一**的层与处置级别，界面与审计据此分流，避免用中文
    文案做分支判断（文案会改，码不会）。
    """

    # ① 身份
    IDENTITY_MISSING = "IDENTITY_MISSING"
    IDENTITY_MISMATCH = "IDENTITY_MISMATCH"
    ACCESSION_MISSING = "ACCESSION_MISSING"
    SAME_STUDY = "SAME_STUDY"
    CANDIDATE_CROSS_STUDY = "CANDIDATE_CROSS_STUDY"
    AMBIGUOUS_SERIES = "AMBIGUOUS_SERIES"
    SERIES_UID_DUPLICATED = "SERIES_UID_DUPLICATED"

    # ② 模态与部位
    MODALITY_MISMATCH = "MODALITY_MISMATCH"
    BODY_PART_MISMATCH = "BODY_PART_MISMATCH"
    #: 字段缺失 → **不足以判定**，与「不一致」分开记账（同属第②层、同样拒配）
    MODALITY_MISSING = "MODALITY_MISSING"
    BODY_PART_MISSING = "BODY_PART_MISSING"

    # ③ 体位
    CROSS_VIEWPOSITION = "CROSS_VIEWPOSITION"
    VIEW_MISSING = "VIEW_MISSING"

    # ④ 几何容差（降级）
    GEOMETRY_OUT_OF_TOLERANCE = "GEOMETRY_OUT_OF_TOLERANCE"
    GEOMETRY_FIELD_MISSING = "GEOMETRY_FIELD_MISSING"

    # ⑤ 显示条件（降级）
    DISPLAY_CONDITION_UNMET = "DISPLAY_CONDITION_UNMET"

    # ⑥ 时间窗（降级）
    INTERVAL_EXCEEDED = "INTERVAL_EXCEEDED"
    #: StudyDate 为空/空白 —— **不足以判定**，不默认成间隔 0 天
    DATE_MISSING = "DATE_MISSING"
    #: StudyDate 有值但不是合法日期（如月 13、日 0）
    DATE_INVALID = "DATE_INVALID"
    #: 日期只到月/年，间隔落在上限两侧，无从判定
    DATE_PRECISION_INSUFFICIENT = "DATE_PRECISION_INSUFFICIENT"

    @property
    def layer(self) -> str:
        return CODE_LAYER[self]

    @property
    def severity(self) -> Severity:
        return CODE_SEVERITY[self]


#: 码 -> 所属层。缺这一张表就等于把层号写死在多处。
CODE_LAYER: dict[ReasonCode, str] = {
    ReasonCode.IDENTITY_MISSING: "身份",
    ReasonCode.IDENTITY_MISMATCH: "身份",
    ReasonCode.ACCESSION_MISSING: "身份",
    ReasonCode.SAME_STUDY: "身份",
    ReasonCode.CANDIDATE_CROSS_STUDY: "身份",
    ReasonCode.AMBIGUOUS_SERIES: "身份",
    ReasonCode.SERIES_UID_DUPLICATED: "身份",
    ReasonCode.MODALITY_MISMATCH: "模态与部位",
    ReasonCode.BODY_PART_MISMATCH: "模态与部位",
    ReasonCode.MODALITY_MISSING: "模态与部位",
    ReasonCode.BODY_PART_MISSING: "模态与部位",
    ReasonCode.CROSS_VIEWPOSITION: "体位",
    ReasonCode.VIEW_MISSING: "体位",
    ReasonCode.GEOMETRY_OUT_OF_TOLERANCE: "几何容差",
    ReasonCode.GEOMETRY_FIELD_MISSING: "几何容差",
    ReasonCode.DISPLAY_CONDITION_UNMET: "显示条件",
    ReasonCode.INTERVAL_EXCEEDED: "时间窗",
    ReasonCode.DATE_MISSING: "时间窗",
    ReasonCode.DATE_INVALID: "时间窗",
    ReasonCode.DATE_PRECISION_INSUFFICIENT: "时间窗",
}

#: 码 -> 处置级别。只有①②③层能拒配；④⑤⑥一律降级（仍出条目）。
CODE_SEVERITY: dict[ReasonCode, Severity] = {
    code: (Severity.REJECT if layer in ("身份", "模态与部位", "体位") else Severity.DEGRADE)
    for code, layer in CODE_LAYER.items()
}

#: 界面/审计用的中文短标签（只做展示，不参与分支）
CODE_LABELS: dict[ReasonCode, str] = {
    ReasonCode.IDENTITY_MISSING: "缺 EMPI",
    ReasonCode.IDENTITY_MISMATCH: "EMPI 不一致",
    ReasonCode.ACCESSION_MISSING: "缺检查号",
    ReasonCode.SAME_STUDY: "前后为同一次检查",
    ReasonCode.CANDIDATE_CROSS_STUDY: "候选混入其他检查",
    ReasonCode.AMBIGUOUS_SERIES: "同条件序列有多个，判歧义",
    ReasonCode.SERIES_UID_DUPLICATED: "前后序列 UID 相同",
    ReasonCode.MODALITY_MISMATCH: "模态不一致",
    ReasonCode.BODY_PART_MISMATCH: "检查部位不一致",
    ReasonCode.MODALITY_MISSING: "缺 Modality，不足以判定",
    ReasonCode.BODY_PART_MISSING: "缺 BodyPartExamined，不足以判定",
    ReasonCode.CROSS_VIEWPOSITION: "体位交叉（PA↔AP），不默认配对",
    ReasonCode.VIEW_MISSING: "缺 ViewPosition",
    ReasonCode.GEOMETRY_OUT_OF_TOLERANCE: "几何越界",
    ReasonCode.GEOMETRY_FIELD_MISSING: "几何字段缺失",
    ReasonCode.DISPLAY_CONDITION_UNMET: "显示条件不满足",
    ReasonCode.INTERVAL_EXCEEDED: "间隔超限",
    ReasonCode.DATE_MISSING: "缺检查日期",
    ReasonCode.DATE_INVALID: "检查日期非法",
    ReasonCode.DATE_PRECISION_INSUFFICIENT: "检查日期精度不足",
}

#: 「不可比-已降级」在条目上的固定标记文案（与 spec.md 核心判据一致）
DEGRADED_LABEL = "不可比-已降级"


def all_reason_codes() -> tuple[ReasonCode, ...]:
    """枚举全部原因码（供界面下拉、审计导出与测试遍历）。"""
    return tuple(ReasonCode)


# ---------------------------------------------------------------------------
# 逐层结论
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerVerdict:
    """单层结论：``(通过, 原因码)``。通过时 ``code`` 为空。"""

    layer: str
    passed: bool
    code: ReasonCode | None = None
    detail: str = ""

    @property
    def severity(self) -> Severity | None:
        return None if self.code is None else self.code.severity

    @property
    def label(self) -> str:
        if self.code is None:
            return ""
        return CODE_LABELS[self.code]

    def as_dict(self) -> dict[str, object]:
        return {
            "layer": self.layer,
            "passed": self.passed,
            "code": "" if self.code is None else self.code.value,
            "severity": "" if self.severity is None else self.severity.value,
            "label": self.label,
            "detail": self.detail,
        }


def _ok(layer: str, detail: str = "") -> LayerVerdict:
    return LayerVerdict(layer=layer, passed=True, detail=detail)


def _fail(layer: str, code: ReasonCode, detail: str = "") -> LayerVerdict:
    return LayerVerdict(layer=layer, passed=False, code=code, detail=detail)


@dataclass(frozen=True)
class ComparabilityResult:
    """六层判定汇总。``paired=False`` 时不产出任何条目。"""

    verdicts: tuple[LayerVerdict, ...]

    # --- 逐层读取 -----------------------------------------------------
    def verdict(self, layer: str) -> LayerVerdict:
        for v in self.verdicts:
            if v.layer == layer:
                return v
        raise KeyError(layer)

    @property
    def codes(self) -> tuple[ReasonCode, ...]:
        return tuple(v.code for v in self.verdicts if v.code is not None)

    @property
    def reject_codes(self) -> tuple[ReasonCode, ...]:
        return tuple(c for c in self.codes if c.severity is Severity.REJECT)

    @property
    def degrade_codes(self) -> tuple[ReasonCode, ...]:
        return tuple(c for c in self.codes if c.severity is Severity.DEGRADE)

    @property
    def rejected_layer(self) -> str | None:
        for v in self.verdicts:
            if v.code is not None and v.code.severity is Severity.REJECT:
                return v.layer
        return None

    @property
    def first_failed_layer(self) -> str | None:
        for v in self.verdicts:
            if not v.passed:
                return v.layer
        return None

    # --- 汇总 ---------------------------------------------------------
    @property
    def paired(self) -> bool:
        return not self.reject_codes

    @property
    def degraded(self) -> bool:
        """仍可配对，但条目须标「不可比-已降级」。"""
        return self.paired and bool(self.degrade_codes)

    @property
    def status_label(self) -> str:
        """条目上的可比性标记：``可比`` / ``不可比-已降级`` / ``不可比-已拒配``。"""
        if not self.paired:
            return "不可比-已拒配"
        return DEGRADED_LABEL if self.degraded else "可比"

    def as_dict(self) -> dict[str, object]:
        return {
            "paired": self.paired,
            "degraded": self.degraded,
            "status_label": self.status_label,
            "codes": [c.value for c in self.codes],
            "verdicts": [v.as_dict() for v in self.verdicts],
        }


#: 可比性层的细粒度 ``ReasonCode`` → 四键层的粗粒度 ``PairingReasonCode``。
#: 后者是跨层共用的拒配语义（界面按它分流、补录入口按它开），前者只在
#: comparability 内部细分。未列入的码（如降级类）不落到四键语义上。
_PAIRING_CODE_MAP: dict[ReasonCode, PairingReasonCode] = {
    ReasonCode.IDENTITY_MISSING: PairingReasonCode.EMPI_MISSING,
    ReasonCode.IDENTITY_MISMATCH: PairingReasonCode.EMPI_MISMATCH,
    ReasonCode.ACCESSION_MISSING: PairingReasonCode.ACCESSION_MISSING,
    ReasonCode.SAME_STUDY: PairingReasonCode.SAME_STUDY,
    ReasonCode.CANDIDATE_CROSS_STUDY: PairingReasonCode.FOREIGN_SERIES_MIXED,
    ReasonCode.AMBIGUOUS_SERIES: PairingReasonCode.AMBIGUOUS,
    ReasonCode.SERIES_UID_DUPLICATED: PairingReasonCode.SAME_SERIES_UID,
    ReasonCode.CROSS_VIEWPOSITION: PairingReasonCode.VIEW_CONDITION_MISMATCH,
    ReasonCode.VIEW_MISSING: PairingReasonCode.VIEW_CONDITION_MISMATCH,
    ReasonCode.MODALITY_MISMATCH: PairingReasonCode.VIEW_CONDITION_MISMATCH,
    ReasonCode.BODY_PART_MISMATCH: PairingReasonCode.VIEW_CONDITION_MISMATCH,
}


class ComparabilityRejected(PairingRejected):
    """拒配时抛出。继承 :class:`PairingRejected`，主路径原有捕获逻辑不用改。

    额外带 ``codes``：本层及之前累积的全部原因码，便于界面一次显示。
    """

    def __init__(self, layer: str, code: ReasonCode, detail: str = "") -> None:
        super().__init__(
            detail or CODE_LABELS[code],
            layer=layer,
            reason_code=_PAIRING_CODE_MAP.get(code),
        )
        self.code = code
        self.codes: tuple[ReasonCode, ...] = (code,)


# ---------------------------------------------------------------------------
# 帧元数据（几何 / 显示 / 时间窗三层需要 instance 级字段，序列级拿不到）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameMeta:
    """单帧的判据元数据。

    刻意**不含 PatientID / 患者化名**：患者标识只在内存中的
    ``EntityHandle`` 里用于四键绑定，本对象只承载可比性所需的几何与显示字段。
    """

    rows: int = 0
    columns: int = 0
    #: (行间距, 列间距)，单位 mm；缺字段留 0
    pixel_spacing: tuple[float, float] = (0.0, 0.0)
    #: (x, y, z)；缺字段留全 0
    image_position_patient: tuple[float, float, float] = (0.0, 0.0, 0.0)
    #: 窗位 / 窗宽；缺失为 None（此时由统一窗兜底，不判显示条件失败）
    window_center: float | None = None
    window_width: float | None = None
    #: DICOM DA 字符串，如 ``20260301``
    study_date: str = ""
    #: 体位，如 ``PA``
    view_position: str = ""

    @classmethod
    def from_dataset(cls, ds) -> "FrameMeta":
        """从 pydicom ``Dataset`` 抽判据字段（容忍 MultiValue / 缺字段）。"""
        rows = int(_num(ds.get("Rows"), 0))
        columns = int(_num(ds.get("Columns"), 0))
        return cls(
            rows=rows,
            columns=columns,
            pixel_spacing=_pair(ds.get("PixelSpacing"), 2),
            image_position_patient=_pair(ds.get("ImagePositionPatient"), 3),
            window_center=_opt_num(ds.get("WindowCenter")),
            window_width=_opt_num(ds.get("WindowWidth")),
            study_date=str(_first(ds.get("StudyDate")) or ""),
            view_position=str(_first(ds.get("ViewPosition")) or ""),
        )

    @classmethod
    def from_frame(cls, frame, *, study_date: str = "", view_position: str = "") -> "FrameMeta":
        """从 :class:`~cxrc.dicomweb.wado.Frame` 抽判据字段。

        ``Frame`` 不携带几何（像素已在内存里，尺寸即几何的一部分），
        故从 ``frame.shape`` 取行列数；窗参数从统一前的原始窗读。
        """
        rows, columns = (0, 0)
        shape = getattr(frame, "shape", None)
        if isinstance(shape, tuple) and len(shape) == 2:
            rows, columns = int(shape[0]), int(shape[1])
        window = getattr(frame, "window", None)
        center = getattr(window, "center", None)
        width = getattr(window, "width", None)
        return cls(
            rows=rows,
            columns=columns,
            window_center=None if center is None else float(center),
            window_width=None if width is None else float(width),
            study_date=study_date,
            view_position=view_position or str(getattr(frame, "view_position", "") or ""),
        )

    @property
    def has_geometry(self) -> bool:
        return self.rows > 0 and self.columns > 0


def _first(value: object) -> object:
    if value is None:
        return None
    inner = getattr(value, "value", value)
    if isinstance(inner, (list, tuple)) or hasattr(inner, "__iter__") and not isinstance(inner, str):
        try:
            seq = list(inner)
        except TypeError:
            return inner
        return seq[0] if seq else None
    return inner


def _num(value: object, default: float) -> float:
    got = _first(value)
    try:
        return float(got)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _opt_num(value: object) -> float | None:
    got = _first(value)
    if got is None or got == "":
        return None
    try:
        return float(got)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _pair(value: object, size: int) -> tuple[float, ...]:
    inner = getattr(value, "value", value)
    out: list[float] = []
    try:
        seq = list(inner)  # type: ignore[arg-type]
    except TypeError:
        seq = []
    for item in seq[:size]:
        try:
            out.append(float(item))
        except (TypeError, ValueError):
            out.append(0.0)
    while len(out) < size:
        out.append(0.0)
    return tuple(out)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# 几何偏差（确定性、可复算）
# ---------------------------------------------------------------------------


# 度量本身（中心偏移 / 行列数差 / 像素间距偏差 / 缺失交代）在
# :mod:`cxrc.matching.geometry`，那里连同「恰好等于容差判通过」的三点
# 临界一起单测。这里按原名转出，六层判据与既有调用方不必改 import。
GEOMETRY_FIELDS = _GEOMETRY_FIELDS
GEOMETRY_TOLERANCE = _GEOMETRY_TOLERANCE
GeometryReport = _GeometryReport
measure_geometry = _measure_geometry
relative_deviation = _relative_deviation

# ②③⑤ 层的归一化规则与统一窗工具，在 comparability 下按原名再导出，
# 与④几何层同一惯例：判据的「入口」始终是 comparability，
# 具体规则住在各自模块里（geometry.py / view_display.py）。
BODY_PART_ALIASES = _BODY_PART_ALIASES
MODALITY_ALIASES = _MODALITY_ALIASES
VIEW_ALIASES = _VIEW_ALIASES
CROSS_VIEW_PAIRS = _CROSS_VIEW_PAIRS
DisplayEvaluation = _DisplayEvaluation
WindowSource = _WindowSource
normalize_body_part = _normalize_body_part
normalize_modality = _normalize_modality
normalize_view_position = _normalize_view_position
select_unified_window = _select_unified_window
unify_window_params = _unify_window_params

# ⑥ 时间窗层的解析与判据同理：入口在 comparability，规则住在 interval.py。
IntervalEvaluation = _IntervalEvaluation
ParsedStudyDate = _ParsedStudyDate
DatePrecision = _DatePrecision
DateStatus = _DateStatus


# ---------------------------------------------------------------------------
# 六层判据
# ---------------------------------------------------------------------------


def judge_identity(
    *,
    handle: EntityHandle,
    prior_handle: EntityHandle,
    accession_no: str,
    paired: PairedSeries,
) -> LayerVerdict:
    """① 身份层：把 :func:`bind_four_keys` 的拒配原因翻译成可枚举原因码。

    该函数在 :mod:`cxrc.matching.identity` 里已经完整落地（含歧义拒配）；
    本层不再重复实现一遍判定逻辑，只做「原因 → 原因码」的归一，
    保证六层的输出形态一致：调用方拿到的永远是 ``(通过, 原因码)``。
    """
    if not handle.empi:
        return _fail("身份", ReasonCode.IDENTITY_MISSING, "缺 EMPI，无法确认实体")
    if not handle.matches(prior_handle):
        return _fail("身份", ReasonCode.IDENTITY_MISMATCH, "EMPI 不一致，拒绝跨患者配对")
    if not accession_no.strip():
        return _fail("身份", ReasonCode.ACCESSION_MISSING, "缺检查号，四键不全")
    if paired.now.study_instance_uid == paired.prior.study_instance_uid:
        return _fail("身份", ReasonCode.SAME_STUDY, "前后为同一次检查，无可对比对象")
    if (
        paired.now.series_instance_uid
        and paired.now.series_instance_uid == paired.prior.series_instance_uid
    ):
        return _fail("身份", ReasonCode.SERIES_UID_DUPLICATED, "前后序列 UID 相同，疑似重复导入")
    return _ok("身份")


def judge_modality_body_part(paired: PairedSeries) -> LayerVerdict:
    """② 模态与部位层：归一后比对，**缺失按「不足以判定」拒配**。

    判定委托给 :func:`cxrc.matching.view_display.evaluate_modality_body_part`
    （别名表与归一规则都在那一层），本函数只把结果翻译成本层的原因码，
    使六层的输出形态保持一致：调用方拿到的永远是 ``(通过, 原因码)``。

    空对空**不判通过**：两台设备都没填 ``BodyPartExamined`` 时，把它当
    「部位一致」等于替系统做了一次无法追溯的猜测，猜出来的「变化」会被
    医师写进报告。所以缺失单独立码（``*_MISSING``），与「不一致」分开记账。
    """
    result = evaluate_modality_body_part(paired.prior, paired.now)
    if result.passed:
        return _ok("模态与部位", result.detail)
    if result.modality_status is ModalityStatus.MISSING:
        return _fail("模态与部位", ReasonCode.MODALITY_MISSING, result.detail)
    if result.modality_status is ModalityStatus.MISMATCH:
        return _fail("模态与部位", ReasonCode.MODALITY_MISMATCH, result.detail)
    if result.body_part_status is BodyPartStatus.MISSING:
        return _fail("模态与部位", ReasonCode.BODY_PART_MISSING, result.detail)
    return _fail("模态与部位", ReasonCode.BODY_PART_MISMATCH, result.detail)


def judge_view_position(paired: PairedSeries) -> LayerVerdict:
    """③ 体位层：归一后同体位才配对，**PA↔AP 交叉不默认配对**。

    站立 PA 与卧床 AP 的心影形态、膈位置本就不同，交叉比较会稳定地
    产出「心影增大」这类假变化；与其让医师逐条否掉，不如在配对阶段
    判 ``CROSS_VIEWPOSITION`` 并拒配，由人工决定是否手工指定对侧片。

    同体位判定先过别名表（``P-A`` / ``POSTEROANTERIOR`` / 带尾空白都
    归一为 ``PA``）：厂商字典写法不一不等于体位真的变了，直接比字符串
    会把本来能配上的片子全部打成不可比。
    """
    result = evaluate_view_position(paired.prior, paired.now)
    if result.passed:
        return _ok("体位", result.detail)
    if result.status is ViewStatus.MISSING:
        return _fail("体位", ReasonCode.VIEW_MISSING, result.detail)
    return _fail("体位", ReasonCode.CROSS_VIEWPOSITION, result.detail)


def judge_geometry(
    prior: FrameMeta,
    now: FrameMeta,
    *,
    tolerance: float,
) -> tuple[LayerVerdict, GeometryReport]:
    """④ 几何容差层：偏差**恰好等于**容差判通过，超过判降级。

    判定与度量都委托给 :func:`cxrc.matching.geometry.evaluate_geometry`，
    本函数只把三种结果（通过 / 降级 / 不足以判定）翻译成本层的原因码，
    保证六层的输出形态一致：调用方拿到的永远是 ``(通过, 原因码)``。

    越界**不出条目**是错的——医生仍需要看到差异，只是必须知道这张对比
    是降级的。所以这里只降级不拒配；缺字段同理，标「不足以判定」也不
    静默判通过。
    """
    evaluation = evaluate_geometry(prior, now, tolerance=tolerance)
    if evaluation.status is GeometryStatus.PASS:
        return _ok("几何容差", evaluation.detail), evaluation.report
    if evaluation.status is GeometryStatus.INSUFFICIENT:
        return (
            _fail("几何容差", ReasonCode.GEOMETRY_FIELD_MISSING, evaluation.detail),
            evaluation.report,
        )
    # 缺 PixelSpacing 与超容差都判降级，但文案要能分辨是哪一种
    if evaluation.missing_fields:
        return (
            _fail("几何容差", ReasonCode.GEOMETRY_FIELD_MISSING, evaluation.detail),
            evaluation.report,
        )
    return (
        _fail("几何容差", ReasonCode.GEOMETRY_OUT_OF_TOLERANCE, evaluation.detail),
        evaluation.report,
    )


def judge_display_condition_with_window(
    prior: FrameMeta,
    now: FrameMeta,
    *,
    tolerance: float,
) -> tuple[LayerVerdict, UnifiedWindow]:
    """⑤ 显示条件层，并**一并选定供并排渲染的统一归一窗**。

    判据与渲染参数必须同源：如果判据说「可比」、渲染却各自用回片上
    自带的窗，医生看到的灰阶刻度就和系统以为的不一样。这里把两者放在
    同一个返回值里，调用方拿到的窗就是判定时算过的那一个。

    委托给 :func:`cxrc.matching.view_display.evaluate_display_condition`；
    本函数只翻译原因码。
    """
    result = evaluate_display_condition(prior, now, tolerance=tolerance)
    if result.passed:
        return _ok("显示条件", result.detail), result.window
    return (
        _fail("显示条件", ReasonCode.DISPLAY_CONDITION_UNMET, result.detail),
        result.window,
    )


def judge_display_condition(prior: FrameMeta, now: FrameMeta, *, tolerance: float) -> LayerVerdict:
    """⑤ 显示条件层（只取结论）。两侧窗宽窗位偏差过大 → 降级。

    两侧都没有窗参数时**判通过**：此时取同一个统一全量程兜底窗，
    灰阶刻度天然一致；反过来只有一侧有窗参数才说明采集/归档链路不一致，
    标降级交人工看。要连统一窗一起拿，用
    :func:`judge_display_condition_with_window`。
    """
    verdict, _ = judge_display_condition_with_window(prior, now, tolerance=tolerance)
    return verdict


def judge_interval(prior: FrameMeta, now: FrameMeta, *, max_interval_days: int) -> LayerVerdict:
    """⑥ 时间窗层：间隔**恰好等于**上限判通过，超过判「间隔超限」降级。

    间隔计算、日期解析与「判不了」的三种可枚举原因码在
    :mod:`cxrc.matching.interval`；本函数只把 :class:`IntervalStatus`
    翻译成原因码，故本层对外仍然只有「通过 / 降级」两种结论。
    """
    result = evaluate_interval(prior.study_date, now.study_date,
                               max_interval_days=max_interval_days)
    if result.passed:
        return _ok("时间窗", result.detail)
    return _fail("时间窗", _INTERVAL_STATUS_CODES[result.status], result.detail)


#: 时间窗层的 :class:`IntervalStatus` → 原因码。二者一一对应，
#: 界面据此区分「缺日期」「日期非法」「日期精度不足」，不靠中文文案分支。
_INTERVAL_STATUS_CODES: dict[IntervalStatus, ReasonCode] = {
    IntervalStatus.EXCEEDED: ReasonCode.INTERVAL_EXCEEDED,
    IntervalStatus.DATE_MISSING: ReasonCode.DATE_MISSING,
    IntervalStatus.DATE_INVALID: ReasonCode.DATE_INVALID,
    IntervalStatus.DATE_PRECISION_INSUFFICIENT: ReasonCode.DATE_PRECISION_INSUFFICIENT,
}


# ---------------------------------------------------------------------------
# 汇总入口
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComparabilityInput:
    """一次比对的判据输入。``prior`` 是历史片侧，``now`` 是本次复查侧。"""

    handle: EntityHandle
    prior_handle: EntityHandle
    accession_no: str
    paired: PairedSeries
    prior_frame: FrameMeta
    now_frame: FrameMeta
    geometry_tolerance: float = 0.10
    max_interval_days: int = 365


@dataclass(frozen=True)
class ComparabilityReport:
    """``ComparabilityResult`` + 几何明细 + 统一归一窗。

    ``window`` 是⑤层判定时一并选定的并排渲染参数，渲染层直接用它，
    不再自己算一遍——否则「判据说可比、渲染却各用各的窗」。
    拒配（未走到⑤层）时为 ``None``。
    """

    result: ComparabilityResult
    geometry: GeometryReport
    window: UnifiedWindow | None = None

    @property
    def paired(self) -> bool:
        return self.result.paired

    @property
    def degraded(self) -> bool:
        return self.result.degraded

    @property
    def status_label(self) -> str:
        return self.result.status_label

    def window_as_dict(self) -> dict[str, object] | None:
        """统一窗的可落盘形式（含来源标记，供审计台账复核）。"""
        return None if self.window is None else self.window.as_dict()


def evaluate(data: ComparabilityInput) -> ComparabilityReport:
    """跑完六层，返回逐层结论。

    **不抛异常**：拒配也是一种结论（界面要把「卡在第几层、为什么」显示
    给医师看）。要「拒配即不出条目」的强约束，用 :func:`require_pairable`。
    """
    verdicts: list[LayerVerdict] = [
        judge_identity(
            handle=data.handle,
            prior_handle=data.prior_handle,
            accession_no=data.accession_no,
            paired=data.paired,
        ),
        judge_modality_body_part(data.paired),
        judge_view_position(data.paired),
    ]

    # 拒配已发生：后面三层不判（无意义），但仍补上「未判定」占位，
    # 保证六层结论齐全，界面不会出现空洞的第 4/5/6 行。
    rejected = next((v for v in verdicts if v.code is not None), None)
    if rejected is not None:
        for layer in LAYERS[3:]:
            verdicts.append(LayerVerdict(layer=layer, passed=False, code=None, detail="上游已拒配，本层未判定"))
        return ComparabilityReport(
            result=ComparabilityResult(verdicts=tuple(verdicts)),
            geometry=GeometryReport(0.0, 0.0, 0.0, 0.0, float("inf"), "rows"),
        )

    geom_verdict, geometry = judge_geometry(
        data.prior_frame, data.now_frame, tolerance=data.geometry_tolerance
    )
    verdicts.append(geom_verdict)
    display_verdict, window = judge_display_condition_with_window(
        data.prior_frame, data.now_frame, tolerance=data.geometry_tolerance
    )
    verdicts.append(display_verdict)
    verdicts.append(judge_interval(data.prior_frame, data.now_frame, max_interval_days=data.max_interval_days))

    return ComparabilityReport(
        result=ComparabilityResult(verdicts=tuple(verdicts)),
        geometry=geometry,
        window=window,
    )


def require_pairable(report: ComparabilityReport) -> ComparabilityReport:
    """拒配即抛 :class:`ComparabilityRejected`——调用方据此**不产出条目**。

    降级不抛：条目照出，标 ``不可比-已降级``。
    """
    result = report.result
    if result.paired:
        return report
    verdict = next(v for v in result.verdicts if v.code is not None and v.code.severity is Severity.REJECT)
    assert verdict.code is not None
    raise ComparabilityRejected(verdict.layer, verdict.code, verdict.detail)


def evaluate_pairable(data: ComparabilityInput) -> ComparabilityReport:
    """:func:`evaluate` + :func:`require_pairable`：拒配直接抛，调用方不落条目。"""
    return require_pairable(evaluate(data))


def summarise_codes(verdicts: Iterable[LayerVerdict]) -> tuple[str, ...]:
    """把逐层结论压成原因码值元组（审计落盘用，不含中文文案）。"""
    return tuple(v.code.value for v in verdicts if v.code is not None)


__all__ = [
    "BODY_PART_ALIASES",
    "CODE_LABELS",
    "CODE_LAYER",
    "CODE_SEVERITY",
    "CROSS_VIEW_PAIRS",
    "ComparabilityInput",
    "ComparabilityRejected",
    "ComparabilityReport",
    "ComparabilityResult",
    "DEFAULT_MAX_INTERVAL_DAYS",
    "DatePrecision",
    "DateStatus",
    "DEGRADED_LABEL",
    "DisplayEvaluation",
    "DisplayStatus",
    "FrameMeta",
    "GEOMETRY_BOUNDARY_EPS",
    "GEOMETRY_FIELDS",
    "GEOMETRY_TOLERANCE",
    "GeometryReport",
    "GeometryStatus",
    "IntervalEvaluation",
    "IntervalStatus",
    "LAYERS",
    "LayerVerdict",
    "MODALITY_ALIASES",
    "ModalityStatus",
    "BodyPartStatus",
    "ParsedStudyDate",
    "ReasonCode",
    "Severity",
    "UnifiedWindow",
    "VIEW_ALIASES",
    "ViewStatus",
    "WindowSource",
    "all_reason_codes",
    "evaluate",
    "evaluate_display_condition",
    "evaluate_interval",
    "evaluate_modality_body_part",
    "evaluate_pairable",
    "evaluate_view_position",
    "judge_display_condition",
    "judge_display_condition_with_window",
    "judge_geometry",
    "judge_identity",
    "judge_interval",
    "judge_modality_body_part",
    "judge_view_position",
    "measure_geometry",
    "normalize_body_part",
    "normalize_modality",
    "normalize_view_position",
    "relative_deviation",
    "require_pairable",
    "select_unified_window",
    "summarise_codes",
    "unify_window_params",
]