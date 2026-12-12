"""TID 1500 Measurement Report 的**内容模型**与**概念编码校验层**。

`tid1500.encode_measurement_report` 负责「把一条条目编成实例」，本模块负责
「这份内容树在 TID 1500 语义层站不站得住」——两者分开的原因：

- 编码器只管把字面量落进 `Dataset`，不认识哪些概念码合法；
- 校验器在**编之前**按 DCID / BCID 挑错，错误报在业务对象上（一句话说清
  「哪个概念码不在 DCID 7021」），而不是让 PACS 端在阅读器里才发现。

校验的三张码表（均取自 DICOM 标准，取值可用 `pydicom.sr.codedict` 复核）：

| 码表 | 用途 | 本项目取值 |
|------|------|-----------|
| **DCID 7021** 报告主题 | 根容器 Concept Name | `126000` Imaging Measurement Report |
| **DCID 7021** 测量组 | 测量组容器 Concept Name | `126010` Imaging Measurements / `126011` Derived Imaging Measurements |
| **BCID 100** 模板分组 | Performed Procedure Code / 测量组 method | `363679005` SCT Imaging procedure |

参照帧引用按 TID 1500 的 `CurrentRequestedProcedureEvidenceSequence` 落：按
**帧的 SOP Instance UID**（+ 可选 `Referenced Frame Number`）引用本次与历史两组
影像，不填 `ReferencedPatientSequence`——这是「不落患者身份」的落点之一。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

#: Comprehensive SR：帧引用的对端影像按单帧影像 SOP 类默认取胸片 DX 影像
DEFAULT_IMAGE_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.1.1"

#: DCID 7021 Measurement Report Subject Matter —— 允许出现在根容器的报告主题码
DCID_7021_REPORT_TITLES: dict[str, str] = {
    "126000": "Imaging Measurement Report",
    "126001": "Oncology Measurement Report",
    "126002": "Dynamic Contrast MR Measurement Report",
    "126003": "PET Measurement Report",
}

#: DCID 7021 —— 允许作为测量组容器 Concept Name 的概念码
DCID_7021_MEASUREMENT_GROUPS: dict[str, str] = {
    "126010": "Imaging Measurements",
    "126011": "Derived Imaging Measurements",
}

#: BCID 100 Quantitative Diagnostic Imaging Procedure —— 模板分组码
BCID_100_PROCEDURE_CODES: dict[str, str] = {
    "363679005": "Imaging procedure",
}

#: 本系统锁定的报告主题（默认入口给出的那一个）
DEFAULT_REPORT_TITLE_CODE = "126000"
#: 本系统锁定的测量组概念
DEFAULT_MEASUREMENT_GROUP_CODE = "126010"
#: 本系统锁定的模板分组码
DEFAULT_PROCEDURE_CODE = "363679005"

#: TID 1500 的模板标识
TEMPLATE_ID_1500 = "1500"

#: DICOM UID：2.25.<uuid 整数> 或含根号的机构 UID
_UID_RE = re.compile(r"^(?:[0-9]+(?:\.[0-9]+)*|2\.25\.[0-9]+)$")

#: 参照帧在本次/历史两组影像中的角色
ROLE_NOW = "now"
ROLE_PRIOR = "prior"
VALID_ROLES = (ROLE_NOW, ROLE_PRIOR)


class SRContentError(ValueError):
    """内容模型非法（码表外的概念码、缺字段、角色非法等）。"""


# --------------------------------------------------------------------------
# 码表校验原语
# --------------------------------------------------------------------------

def validate_code(value: str, table: Mapping[str, str], *, cid: str, what: str) -> str:
    """校验一个概念码是否落在给定码表内，返回原值。

    非法即抛 `SRContentError`——**不静默替换成默认码**。悄悄改码会让 PACS
    侧读到一份「看起来合规」但语义已漂的报告，比直接失败糟得多。
    """
    code = (value or "").strip()
    if code not in table:
        allowed = "、".join(sorted(table))
        raise SRContentError(f"{what} 的概念码 {code!r} 不在 {cid} 允许集合内（允许：{allowed}）")
    return code


def validate_report_title(value: str) -> str:
    """根容器 Concept Name 必须属 DCID 7021。"""
    return validate_code(value, DCID_7021_REPORT_TITLES, cid="DCID 7021", what="报告主题")


def validate_measurement_group_name(value: str) -> str:
    """测量组容器 Concept Name 必须属 DCID 7021。"""
    return validate_code(value, DCID_7021_MEASUREMENT_GROUPS, cid="DCID 7021", what="测量组")


def validate_procedure_code(value: str) -> str:
    """模板分组码必须属 BCID 100。"""
    return validate_code(value, BCID_100_PROCEDURE_CODES, cid="BCID 100", what="模板分组")


def validate_uid(value: str, *, what: str) -> str:
    """参照帧引用的 SOP Instance / Series / Study UID 必须是合法 DICOM UID。"""
    uid = (value or "").strip()
    if not _UID_RE.match(uid):
        raise SRContentError(f"{what} 不是合法 DICOM UID：{value!r}")
    return uid


# --------------------------------------------------------------------------
# 内容模型
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class FrameReference:
    """一条「依据哪一次检查、哪一个序列、哪一帧」的引用。

    只记 UID 与帧号，**不记任何患者身份**——这是模型层的硬边界。
    """

    role: str
    sop_instance_uid: str
    study_instance_uid: str = ""
    series_instance_uid: str = ""
    sop_class_uid: str = DEFAULT_IMAGE_SOP_CLASS_UID
    frame_number: int | None = None

    def __post_init__(self) -> None:
        if self.role not in VALID_ROLES:
            raise SRContentError(f"参照帧角色非法：{self.role!r}（允许：{'、'.join(VALID_ROLES)}）")
        validate_uid(self.sop_instance_uid, what="参照帧 SOPInstanceUID")
        for name, value in (
            ("StudyInstanceUID", self.study_instance_uid),
            ("SeriesInstanceUID", self.series_instance_uid),
            ("ReferencedSOPClassUID", self.sop_class_uid),
        ):
            if value:
                validate_uid(value, what=f"参照帧 {name}")
        if self.frame_number is not None and int(self.frame_number) < 1:
            raise SRContentError(f"Referenced Frame Number 必须 ≥1，收到 {self.frame_number!r}")

    @property
    def key(self) -> tuple[str, str, int | None]:
        return (self.role, self.sop_instance_uid, self.frame_number)


@dataclass(frozen=True)
class ObservationItem:
    """测量组下的观察项（带单位的量值），例如变化像素占比、差异强度。"""

    name_code: str
    meaning: str
    value: float
    unit_code: str
    unit_scheme: str = "UCUM"
    unit_meaning: str = ""

    def __post_init__(self) -> None:
        if not (self.name_code or "").strip():
            raise SRContentError("观察项缺少 name_code")
        if self.value is None or isinstance(self.value, bool):
            raise SRContentError(f"观察项 {self.meaning!r} 的取值非法：{self.value!r}")
        if not (self.unit_code or "").strip():
            raise SRContentError(f"观察项 {self.meaning!r} 缺少单位码")


@dataclass(frozen=True)
class FindingItem:
    """测量组下的发现项（定性结论文本），例如五档判定与复核提示语。"""

    name_code: str
    meaning: str
    text: str
    relationship: str = "CONTAINS"

    def __post_init__(self) -> None:
        if not (self.name_code or "").strip():
            raise SRContentError("发现项缺少 name_code")
        if self.relationship not in ("CONTAINS", "HAS PROPERTIES", "HAS OBS CONTEXT", "INFERRED FROM"):
            raise SRContentError(f"发现项关系类型非法：{self.relationship!r}")


@dataclass
class MeasurementGroup:
    """一个测量组：概念码 + 模板分组 + 观察项 + 发现项 + 参照帧。"""

    name_code: str = DEFAULT_MEASUREMENT_GROUP_CODE
    procedure_code: str = DEFAULT_PROCEDURE_CODE
    tracking_identifier: str = ""
    algorithm_name: str = ""
    algorithm_version: str = ""
    observations: list[ObservationItem] = field(default_factory=list)
    findings: list[FindingItem] = field(default_factory=list)
    frames: list[FrameReference] = field(default_factory=list)

    def validate(self) -> "MeasurementGroup":
        """就地校验并返回自身（便于链式调用）。"""
        validate_measurement_group_name(self.name_code)
        validate_procedure_code(self.procedure_code)
        if not self.frames:
            raise SRContentError("测量组缺少参照帧引用：结论必须能指回具体某一帧")
        seen: set[tuple[str, str, int | None]] = set()
        for frame in self.frames:
            if frame.key in seen:
                raise SRContentError(f"参照帧重复引用：{frame.key}")
            seen.add(frame.key)
        if not self.observations and not self.findings:
            raise SRContentError("测量组既无观察项也无发现项")
        return self


@dataclass
class MeasurementReportModel:
    """整份 TID 1500 报告的内容模型（根容器 + 若干测量组）。"""

    title_code: str = DEFAULT_REPORT_TITLE_CODE
    template_id: str = TEMPLATE_ID_1500
    groups: list[MeasurementGroup] = field(default_factory=list)

    def validate(self) -> "MeasurementReportModel":
        validate_report_title(self.title_code)
        if self.template_id != TEMPLATE_ID_1500:
            raise SRContentError(f"模板标识必须是 {TEMPLATE_ID_1500}，收到 {self.template_id!r}")
        if not self.groups:
            raise SRContentError("TID 1500 报告至少需要一个测量组")
        for group in self.groups:
            group.validate()
        return self


# --------------------------------------------------------------------------
# 参照帧：写入与一致性校验
# --------------------------------------------------------------------------

def frame_reference_to_evidence(ref: FrameReference, series_uid: str, study_uid: str) -> Any:
    """把一条参照帧引用编成 `CurrentRequestedProcedureEvidenceSequence` 的一层。

    返回 study → series → sop 三层嵌套的 `Dataset`，**不含
    ReferencedPatientSequence**。
    """
    from pydicom import Dataset  # 局部导入：校验层不强制 pydicom 在导入期可用

    sop = Dataset()
    sop.ReferencedSOPClassUID = ref.sop_class_uid
    sop.ReferencedSOPInstanceUID = ref.sop_instance_uid
    if ref.frame_number is not None:
        sop.ReferencedFrameNumber = str(int(ref.frame_number))

    series = Dataset()
    series.SeriesInstanceUID = series_uid or ref.series_instance_uid
    series.ReferencedSOPSequence = [sop]

    study = Dataset()
    study.StudyInstanceUID = study_uid or ref.study_instance_uid
    study.ReferencedSeriesSequence = [series]
    return study


def iter_evidence_frames(ds: Any) -> Iterable[dict[str, Any]]:
    """遍历已编码实例的参照帧，返回字典序列（供校验与测试断言）。"""
    for study in getattr(ds, "CurrentRequestedProcedureEvidenceSequence", []) or []:
        study_uid = _text(study, "StudyInstanceUID")
        for series in getattr(study, "ReferencedSeriesSequence", []) or []:
            series_uid = _text(series, "SeriesInstanceUID")
            for sop in getattr(series, "ReferencedSOPSequence", []) or []:
                # IS VR 会把 "0" 读成整数 0；这里必须显式判 None，
                # 否则 `0 or ""` 会把一个非法帧号悄悄抹成「没写帧号」。
                raw = getattr(sop, "ReferencedFrameNumber", None)
                raw_text = "" if raw is None else str(raw).strip()
                yield {
                    "study_instance_uid": study_uid,
                    "series_instance_uid": series_uid,
                    "sop_instance_uid": _text(sop, "ReferencedSOPInstanceUID"),
                    "sop_class_uid": _text(sop, "ReferencedSOPClassUID"),
                    "frame_number": int(raw_text) if raw_text.isdigit() else None,
                }


def validate_frame_consistency(ds: Any, frames: list[FrameReference]) -> list[dict[str, Any]]:
    """一致性校验：实例里写出去的参照帧，必须与内容模型声明的逐条对得上。

    对不上就抛错——这类偏差会让医师点开报告时找不到「依据的那一帧」，
    属于**结论不可复算**，宁可让 STOW 失败也不要写一份指向不明依据的报告。
    """
    written = list(iter_evidence_frames(ds))
    declared = {
        (f.sop_instance_uid, f.frame_number) for f in frames
    }
    actual = {
        (row["sop_instance_uid"], row["frame_number"]) for row in written
    }
    missing = sorted(declared - actual)
    extra = sorted(actual - declared)
    if missing or extra:
        raise SRContentError(
            "参照帧引用与内容模型不一致："
            f"缺失 {missing}；多写 {extra}"
        )
    for row in written:
        validate_uid(row["sop_instance_uid"], what="实例内 ReferencedSOPInstanceUID")
        if row["frame_number"] is not None and row["frame_number"] < 1:
            raise SRContentError(f"实例内 Referenced Frame Number 非法：{row['frame_number']}")
    return written


def validate_encoded_measurement_report(ds: Any) -> dict[str, Any]:
    """对**已编码**的 SR 实例做一次读回校验（码表层 + 参照帧层）。

    返回一个摘要 dict 供调用方写进审计/测试断言。非法即抛 `SRContentError`。
    """
    from pydicom import Dataset  # noqa: F401  仅为确保 pydicom 已加载

    sop_class_uid = str(getattr(ds, "SOPClassUID", "") or "")
    if sop_class_uid != "1.2.840.10008.5.1.4.1.1.88.33":
        raise SRContentError(f"SOP Class 必须是 Comprehensive SR，收到 {sop_class_uid!r}")

    title = _first_code_value(ds, "ConceptNameCodeSequence")
    validate_report_title(title)

    template_ids = [
        str(getattr(t, "TemplateIdentifier", "") or "")
        for t in getattr(ds, "ContentTemplateSequence", []) or []
    ]
    if TEMPLATE_ID_1500 not in template_ids:
        raise SRContentError(f"ContentTemplateSequence 缺少 TID {TEMPLATE_ID_1500}：{template_ids}")

    procedure = _first_code_value(ds, "PerformedProcedureCodeSequence")
    validate_procedure_code(procedure)

    groups = [c for c in _walk(ds) if c.get("ValueType") == "CONTAINER"
              and c.get("_name") in DCID_7021_MEASUREMENT_GROUPS]
    if not groups:
        raise SRContentError("内容树中找不到 DCID 7021 测量组容器")
    for group in groups:
        validate_measurement_group_name(group["_name"])

    frames = list(iter_evidence_frames(ds))
    if len(frames) < 2:
        raise SRContentError(f"参照帧引用不足 2 条（本次 + 历史），收到 {len(frames)} 条")
    for row in frames:
        validate_uid(row["sop_instance_uid"], what="参照帧 SOPInstanceUID")
        if row["frame_number"] is not None and row["frame_number"] < 1:
            raise SRContentError(f"Referenced Frame Number 非法：{row['frame_number']}")

    return {
        "sop_class_uid": sop_class_uid,
        "report_title_code": title,
        "report_title_meaning": DCID_7021_REPORT_TITLES[title],
        "template_id": TEMPLATE_ID_1500,
        "procedure_code": procedure,
        "measurement_groups": [g["_name"] for g in groups],
        "frames": frames,
    }


# --------------------------------------------------------------------------
# 内部工具
# --------------------------------------------------------------------------

def _text(ds: Any, keyword: str) -> str:
    """取一个属性并转成字符串；缺失或空值一律返回空串。

    刻意不用 `getattr(...) or ""`：整数 0 会被 `or` 吞掉，而 `Referenced Frame
    Number = 0` 恰恰是要被校验层拒绝的非法值。
    """
    value = getattr(ds, keyword, None)
    return "" if value is None else str(value)


def _first_code_value(ds: Any, keyword: str) -> str:
    seq = getattr(ds, keyword, None)
    if not seq:
        return ""
    item = seq[0]
    value = getattr(item, "value", None)
    if value is None:
        value = getattr(item, "CodeValue", None)
    return str(value or "")


def _walk(node: Any) -> Iterable[dict[str, Any]]:
    """深度优先遍历内容树，给每个容器标上它的 Concept Name 概念码。"""
    for child in getattr(node, "ContentSequence", []) or []:
        yield {
            "node": child,
            "ValueType": str(getattr(child, "ValueType", "") or ""),
            "_name": _first_code_value(child, "ConceptNameCodeSequence"),
        }
        yield from _walk(child)


__all__ = [
    "BCID_100_PROCEDURE_CODES",
    "DEFAULT_IMAGE_SOP_CLASS_UID",
    "DEFAULT_MEASUREMENT_GROUP_CODE",
    "DEFAULT_PROCEDURE_CODE",
    "DEFAULT_REPORT_TITLE_CODE",
    "DCID_7021_MEASUREMENT_GROUPS",
    "DCID_7021_REPORT_TITLES",
    "FrameReference",
    "FindingItem",
    "MeasurementGroup",
    "MeasurementReportModel",
    "ObservationItem",
    "ROLE_NOW",
    "ROLE_PRIOR",
    "SRContentError",
    "TEMPLATE_ID_1500",
    "VALID_ROLES",
    "frame_reference_to_evidence",
    "iter_evidence_frames",
    "validate_code",
    "validate_encoded_measurement_report",
    "validate_frame_consistency",
    "validate_measurement_group_name",
    "validate_procedure_code",
    "validate_report_title",
    "validate_uid",
]