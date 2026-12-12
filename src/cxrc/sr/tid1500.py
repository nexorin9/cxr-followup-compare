"""TID 1500 Measurement Report 编码：把一条已确认的对比条目编成 Comprehensive SR。

对应 `spec.md` 的「结论写回 PACS ← 新建（TID 1500 + STOW-RS）」：本模块是这条
写回链路里唯一负责**产出 DICOM 实例**的地方，后续 STOW-RS 客户端只负责发出去。

**为什么不直接用 `highdicom.sr.ComprehensiveSR`**：该类在构造时会执行
`patient_id=evidence[0].PatientID`，没有 PatientID 就直接抛 AttributeError。
本项目的硬约束是**任何落盘产物都不得含患者身份**（患者身份只在内存里参与四键配对），
因此这里用 highdicom 负责 TID 1500 内容树（`MeasurementReport` 模板），
SR IOD 外壳（文件元信息、SOP 类、`CurrentRequestedProcedureEvidenceSequence`）
用 pydicom 手工装配——两条路径都不触碰 PatientID。

概念码取值（均可在 `pydicom.sr.codedict` 中核对）：
- 文档 ConceptNameCode：**DCID 7021** → `126000 DCM "Imaging Measurement Report"`
- 模板分组 / PerformedProcedureCode：**BCID 100** → `363679005 SCT "Imaging procedure"`
- 发现类型：`121071 DCM "Finding"`

UID 一律由 `item.idempotency_key` 确定性派生：同一条目重复编码得到同一个
SOP Instance UID，STOW-RS 重发不会产生重复实例。
"""

from __future__ import annotations

import uuid
from typing import Any, Iterable

import highdicom.sr as hd
from highdicom import enum as hd_enum
from pydicom import Dataset
from pydicom.dataset import FileMetaDataset
from pydicom.sr.codedict import codes
from pydicom.uid import ExplicitVRLittleEndian

from .model import (
    DEFAULT_IMAGE_SOP_CLASS_UID,
    ROLE_NOW,
    ROLE_PRIOR,
    FrameReference,
    FindingItem,
    MeasurementGroup,
    MeasurementReportModel,
    ObservationItem,
    frame_reference_to_evidence,
    iter_evidence_frames,
    validate_encoded_measurement_report,
    validate_frame_consistency,
)
from ..compare.delta import (
    VERDICT_CLEAR,
    VERDICT_CLEAR_REGRESSION,
    VERDICT_INDETERMINATE,
    VERDICT_NO_CHANGE,
    VERDICT_SLIGHT,
    VERDICT_SLIGHT_REGRESSION,
    DifferenceItem,
)

#: Comprehensive SR Storage
SR_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.88.33"
#: 兼容别名：STOW-RS 侧说的是 Storage
SR_STORAGE_SOP_CLASS_UID = SR_SOP_CLASS_UID
#: 数字影像 SOP 类（胸片默认按 Digital X-Ray Image Storage 引用）
DX_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.1.1"
#: 二次采集影像 SOP 类（PACS 侧若以 Secondary Capture 存储需显式传入）
SC_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.7"

TEMPLATE_ID = "1500"
#: ContentTemplateSequence.MappingResource（VR CS）：DICOM 模板注册库标识
DCM_MAPPING_RESOURCE = "DCMR"
#: 供 README / 日志展示用的完整映射库地址（不进报文）
DCM_MAPPING_RESOURCE_URL = "http://dicom.nema.org/Resources/ontologies/DCM"
IMPLEMENTATION_CLASS_UID = "2.25.1804260217150272077813790031500"

#: 私有码方案：本系统的五档判定 + 「无法判定」不是标准 DCM 概念，用私有码承载，
#: meaning 用院内中文，保证 PACS 侧读出来就是放射科熟悉的说法。
PRIVATE_SCHEME = "99CXRC"

#: DCID 7021 MeasurementReportDocumentTitle
DOCUMENT_TITLE_CODE = hd.CodedConcept(
    value=codes.DCM.ImagingMeasurementReport.value,
    scheme_designator=codes.DCM.ImagingMeasurementReport.scheme_designator,
    meaning=codes.DCM.ImagingMeasurementReport.meaning,
)
#: BCID 100 QuantitativeDiagnosticImagingProcedure → SCT Imaging procedure
PROCEDURE_CODE = hd.CodedConcept(
    value=codes.SCT.ImagingProcedure.value,
    scheme_designator=codes.SCT.ImagingProcedure.scheme_designator,
    meaning=codes.SCT.ImagingProcedure.meaning,
)
#: TID 1500 内发现类型
FINDING_TYPE_CODE = hd.CodedConcept(
    value=codes.DCM.Finding.value,
    scheme_designator=codes.DCM.Finding.scheme_designator,
    meaning=codes.DCM.Finding.meaning,
)

#: 五值判定 + 安全档 → 私有码。键与 compare.delta 的常量字面量一致。
VERDICT_CODES: dict[str, tuple[str, str]] = {
    VERDICT_CLEAR: ("CXRC-V01", "明确变化"),
    VERDICT_SLIGHT: ("CXRC-V02", "轻微变化"),
    VERDICT_NO_CHANGE: ("CXRC-V03", "无明显变化"),
    VERDICT_SLIGHT_REGRESSION: ("CXRC-V04", "轻微回退"),
    VERDICT_CLEAR_REGRESSION: ("CXRC-V05", "明确回退"),
    VERDICT_INDETERMINATE: ("CXRC-V06", "无法判定"),
}

#: 度量名（私有码），单位统一走 UCUM
_PIXEL_RATIO_CODE = ("CXRC-M001", "变化像素占比")
_DELTA_SCORE_CODE = ("CXRC-M002", "差异强度")
_DESCRIPTION_CODE = ("CXRC-M003", "复核提示语")
_TRIGGER_CODE = ("CXRC-M004", "不确定触发器")

#: 严禁出现在 SR 实例里的患者身份标签
FORBIDDEN_TAGS = ("PatientID", "PatientName", "PatientBirthDate", "PatientSex",
                  "OtherPatientIDs", "OtherPatientNames", "IssuerOfPatientID")


def _uid(namespace: str, key: str) -> str:
    """由业务键确定性派生 DICOM UID（2.25 + UUID5 整数部分）。"""
    raw = uuid.uuid5(uuid.NAMESPACE_URL, f"{namespace}:{key}").hex
    return f"2.25.{int(raw, 16)}"


def _code(spec: tuple[str, str]) -> hd.CodedConcept:
    value, meaning = spec
    return hd.CodedConcept(value=value, scheme_designator=PRIVATE_SCHEME, meaning=meaning)


def _content_date(created_at: str) -> str:
    """`created_at`（ISO 8601 或 DICOM DA）→ DA；缺失时给一个合法占位值。"""
    raw = (created_at or "").strip().replace("-", "").replace("/", "")
    digits = "".join(ch for ch in raw if ch.isdigit())
    return digits[:8] if len(digits) >= 8 else "19700101"


def verdict_code(verdict: str) -> hd.CodedConcept:
    """判定文本 → 私有码。**未知判定一律落「无法判定」**，不做猜测。"""
    return _code(VERDICT_CODES.get(verdict, VERDICT_CODES[VERDICT_INDETERMINATE]))


def encode_measurement_report(
    item: DifferenceItem,
    *,
    description: str,
    verdict: str | None = None,
    trigger_text: str = "",
    image_sop_class_uid: str = DX_SOP_CLASS_UID,
    algorithm_name: str = "cxr-followup-compare",
    algorithm_version: str = "0.1.0",
    device_uid: str | None = None,
    device_name: str = "cxr-followup-qc",
    sop_instance_uid: str | None = None,
    series_instance_uid: str | None = None,
    frame_references: list[FrameReference] | None = None,
) -> Dataset:
    """把一条对比条目编码成 TID 1500 Measurement Report（Comprehensive SR）。

    参数
    ----
    item
        已由医师确认的差异条目（`DifferenceItem`）。
    description
        已经过 `sr.guardrails` 过滤的复核提示语；**本函数不再做措辞判断**，
        护栏在上游确定性执行，避免同一段文本出现两套口径。
    verdict
        护栏裁决后的判定（`GuardrailOutcome.verdict`）。**必须传护栏结果**，
        否则护栏拦下的诊断性措辞会带着原判定写进 SR；缺省才用 `item.verdict`。
    trigger_text
        「无法判定」的触发器说明（正常判定可留空）。
    frame_references
        本次 / 历史两组影像的**参照帧引用**（可带 `Referenced Frame Number`）。
        缺省按 `item` 的四个 UID 合成两条无帧号的引用；给了就以它为准，
        医师在界面上点「定位到这一帧」时把帧号带回来。

    返回的 `Dataset` 已带 `file_meta`，可直接 `pydicom.dcmwrite` 或拼进
    STOW-RS 的 multipart 报文；实例内不含任何患者身份标签。
    """
    effective_verdict = verdict if verdict is not None else item.verdict
    sop_instance_uid = sop_instance_uid or _uid("cxrc-sr-sop", item.idempotency_key)
    series_instance_uid = series_instance_uid or _uid(
        "cxrc-sr-series", f"{item.now_study_uid}|{item.accession_no}"
    )
    device_uid = device_uid or _uid("cxrc-device", algorithm_name)

    # 参照帧引用：默认按四个 UID 合成两条；带帧号时以传入为准。
    frames = list(frame_references) if frame_references else [
        FrameReference(
            role=ROLE_NOW,
            sop_instance_uid=item.now_sop_uid,
            study_instance_uid=item.now_study_uid,
            series_instance_uid=item.now_series_uid,
            sop_class_uid=image_sop_class_uid,
        ),
        FrameReference(
            role=ROLE_PRIOR,
            sop_instance_uid=item.prior_sop_uid,
            study_instance_uid=item.prior_study_uid,
            series_instance_uid=item.prior_series_uid,
            sop_class_uid=image_sop_class_uid,
        ),
    ]

    # 编之前先过一遍内容模型校验：概念码不在 DCID 7021 / BCID 100 就在
    # 这里报业务错误，而不是等 PACS 端阅读器打开才发现。
    MeasurementReportModel(
        groups=[
            MeasurementGroup(
                tracking_identifier=item.idempotency_key,
                algorithm_name=algorithm_name,
                algorithm_version=algorithm_version,
                observations=[
                    ObservationItem(
                        name_code=_PIXEL_RATIO_CODE[0],
                        meaning=_PIXEL_RATIO_CODE[1],
                        value=round(float(item.changed_pixel_ratio) * 100.0, 4),
                        unit_code=codes.UCUM.Percent.value,
                        unit_meaning=codes.UCUM.Percent.meaning,
                    ),
                    ObservationItem(
                        name_code=_DELTA_SCORE_CODE[0],
                        meaning=_DELTA_SCORE_CODE[1],
                        value=round(float(item.delta_score), 4),
                        unit_code=codes.UCUM.NoUnits.value,
                        unit_meaning=codes.UCUM.NoUnits.meaning,
                    ),
                ],
                findings=[
                    FindingItem(
                        name_code=VERDICT_CODES.get(
                            effective_verdict, VERDICT_CODES[VERDICT_INDETERMINATE]
                        )[0],
                        meaning=VERDICT_CODES.get(
                            effective_verdict, VERDICT_CODES[VERDICT_INDETERMINATE]
                        )[1],
                        text=description,
                    )
                ]
                if description
                else [],
                frames=frames,
            )
        ]
    ).validate()

    observer = hd.ObserverContext(
        observer_type=hd.CodedConcept(
            value="121007", scheme_designator="DCM", meaning="Device Observer Identifying Attributes"
        ),
        observer_identifying_attributes=hd.DeviceObserverIdentifyingAttributes(
            uid=device_uid, name=device_name
        ),
    )
    observation_context = hd.ObservationContext(observer_device_context=observer)
    language = hd.LanguageOfContentItemAndDescendants(
        language=hd.CodedConcept(
            value="zh-CN", scheme_designator="RFC5646", meaning="Chinese (Simplified)"
        )
    )

    # 变化像素占比（百分比）与差异强度（无量纲）——这两个数是可复核的判据，
    # 写进 SR 是为了让 PACS 侧点开报告时不必回到本系统。
    measurements = [
        hd.Measurement(
            name=_code(_PIXEL_RATIO_CODE),
            value=round(float(item.changed_pixel_ratio) * 100.0, 4),
            unit=hd.CodedConcept(
                value=codes.UCUM.Percent.value,
                scheme_designator=codes.UCUM.Percent.scheme_designator,
                meaning=codes.UCUM.Percent.meaning,
            ),
        ),
        hd.Measurement(
            name=_code(_DELTA_SCORE_CODE),
            value=round(float(item.delta_score), 4),
            unit=hd.CodedConcept(
                value=codes.UCUM.NoUnits.value,
                scheme_designator=codes.UCUM.NoUnits.scheme_designator,
                meaning=codes.UCUM.NoUnits.meaning,
            ),
        ),
    ]

    group = hd.MeasurementsAndQualitativeEvaluations(
        tracking_identifier=hd.TrackingIdentifier(
            uid=_uid("cxrc-tracking", item.idempotency_key),
            identifier=f"胸片前后对比-{item.accession_no}",
        ),
        finding_type=FINDING_TYPE_CODE,
        method=PROCEDURE_CODE,
        algorithm_id=hd.AlgorithmIdentification(
            name=algorithm_name, version=algorithm_version
        ),
        measurements=measurements,
        qualitative_evaluations=[
            hd.QualitativeEvaluation(
                name=FINDING_TYPE_CODE, value=verdict_code(effective_verdict)
            )
        ],
        source_images=[
            hd.SourceImageForMeasurementGroup(
                referenced_sop_class_uid=image_sop_class_uid,
                referenced_sop_instance_uid=item.now_sop_uid,
            ),
            hd.SourceImageForMeasurementGroup(
                referenced_sop_class_uid=image_sop_class_uid,
                referenced_sop_instance_uid=item.prior_sop_uid,
            ),
        ],
    )

    report = hd.MeasurementReport(
        observation_context=observation_context,
        procedure_reported=PROCEDURE_CODE,
        imaging_measurements=[group],
        title=DOCUMENT_TITLE_CODE,
        language_of_content_item_and_descendants=language,
    )

    # 护栏放行后的复核提示语与「无法判定」触发器说明，作为 TEXT 内容项挂到
    # 测量组上（highdicom 的 measurements 只收 Measurement，故在此补挂）。
    # `MeasurementsAndQualitativeEvaluations` 是一个 Sequence，self[0] 才是
    # 126010 容器本体；TEXT 内容项直接挂到它的 ContentSequence 上。
    group_container = group[0]
    if description:
        group_container.ContentSequence.append(
            hd.TextContentItem(
                name=_code(_DESCRIPTION_CODE),
                value=description,
                relationship_type=hd.enum.RelationshipTypeValues.CONTAINS,
            )
        )
        if trigger_text:
            group_container.ContentSequence.append(
                hd.TextContentItem(
                    name=_code(_TRIGGER_CODE),
                    value=trigger_text,
                    relationship_type=hd.enum.RelationshipTypeValues.HAS_PROPERTIES,
                )
            )

    return _assemble_sr(
        item=item,
        content_items=list(report),
        sop_instance_uid=sop_instance_uid,
        series_instance_uid=series_instance_uid,
        image_sop_class_uid=image_sop_class_uid,
        frames=frames,
    )


def _assemble_sr(
    *,
    item: DifferenceItem,
    content_items: list[Any],
    sop_instance_uid: str,
    series_instance_uid: str,
    image_sop_class_uid: str,
    frames: list[FrameReference],
) -> Dataset:
    """手工装配 SR IOD 外壳。刻意不引入任何患者身份元素。"""
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.FileMetaInformationVersion = b"\x00\x01"
    ds.file_meta.MediaStorageSOPClassUID = SR_SOP_CLASS_UID
    ds.file_meta.MediaStorageSOPInstanceUID = sop_instance_uid
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta.ImplementationClassUID = IMPLEMENTATION_CLASS_UID
    ds.file_meta.ImplementationVersionName = "CXRC_SR_1"

    # 中文叙述必须显式声明 UTF-8；留空会让接收端按 ISO-IR 6 解释而乱码
    ds.SpecificCharacterSet = hd_enum.SpecificCharacterSetValues.UNICODE_IN_UTF8.value
    ds.SOPClassUID = SR_SOP_CLASS_UID
    ds.SOPInstanceUID = sop_instance_uid
    ds.Modality = "SR"

    ds.StudyInstanceUID = item.now_study_uid
    ds.SeriesInstanceUID = series_instance_uid
    ds.SeriesNumber = 1
    ds.InstanceNumber = 1
    ds.AccessionNumber = item.accession_no
    ds.StudyID = ""

    ds.ValueType = "CONTAINER"
    ds.ContinuityOfContent = "SEPARATE"
    ds.ConceptNameCodeSequence = [DOCUMENT_TITLE_CODE]
    ds.CompletionFlag = "PARTIAL"
    ds.CompletionFlagDescription = "胸片前后对比质控条目，结论需放射科医师复核"
    ds.VerificationFlag = "UNVERIFIED"

    ds.ContentDate = _content_date(item.created_at)
    ds.ContentTime = "000000"

    template = Dataset()
    template.TemplateIdentifier = TEMPLATE_ID
    template.MappingResource = DCM_MAPPING_RESOURCE
    ds.ContentTemplateSequence = [template]

    ds.PerformedProcedureCodeSequence = [PROCEDURE_CODE]

    # CurrentRequestedProcedureEvidence：只按 UID 引用本次与历史两组影像，
    # 不填 ReferencedPatientSequence —— 这是「不落患者身份」的落点。
    ds.CurrentRequestedProcedureEvidenceSequence = [
        frame_reference_to_evidence(ref, series_uid="", study_uid="")
        for ref in frames
    ]
    validate_frame_consistency(ds, frames)

    ds.ContentSequence = hd.ContentSequence(content_items, is_root=True)

    ds.is_little_endian = True
    ds.is_implicit_VR = False
    validate_encoded_measurement_report(ds)
    assert_no_patient_identity(ds)
    return ds


def read_frame_references(ds: Dataset) -> list[dict[str, Any]]:
    """读回实例里的参照帧引用（供审计与「定位到依据帧」用）。"""
    return list(iter_evidence_frames(ds))


def _study_evidence(*, study_uid: str, series_uid: str, sop_uid: str, sop_class_uid: str) -> Dataset:
    sop = Dataset()
    sop.ReferencedSOPClassUID = sop_class_uid
    sop.ReferencedSOPInstanceUID = sop_uid

    series = Dataset()
    series.SeriesInstanceUID = series_uid
    series.ReferencedSOPSequence = [sop]

    study = Dataset()
    study.StudyInstanceUID = study_uid
    study.ReferencedSeriesSequence = [series]
    return study


def _walk_content(node: Dataset) -> Iterable[Dataset]:
    """深度优先遍历内容树（含根容器自身）。"""
    for child in getattr(node, "ContentSequence", []) or []:
        yield child
        yield from _walk_content(child)


def read_verdict(ds: Dataset) -> str:
    """从 SR 实例读回判定文本（与 `DifferenceItem.verdict` 字面量一致）。

    找不到或读到的不是本系统私有码时，一律返回 `无法判定`——**读不确定时
    回落安全档**，绝不猜。

    注意 DICOM CODE 值类型的取值在 `ConceptCodeSequence`（0040,A168），
    不是 `ValueCodeSequence`；highdicom 的 `QualitativeEvaluation` 亦按此落盘。
    """
    for child in _walk_content(ds):
        value_code = _concept_value(child, "ConceptCodeSequence")
        if not value_code:
            continue
        for code, meaning in VERDICT_CODES.values():
            if value_code == code:
                return meaning
    return VERDICT_INDETERMINATE


def read_description(ds: Dataset) -> str:
    """读回复核提示语文本。"""
    for child in _walk_content(ds):
        if _concept_value(child, "ConceptNameCodeSequence") != _DESCRIPTION_CODE[0]:
            continue
        return str(getattr(child, "TextValue", "") or "")
    return ""


def _concept_value(ds: Dataset, keyword: str) -> str:
    """取序列型码项的 CodeValue。

    兼容两种形态：内存里是 `highdicom.CodedConcept`（有 `.value` 属性），
    从文件读回来则是普通 `Dataset`，只能按标签 `CodeValue` 取。
    """
    seq = getattr(ds, keyword, None)
    if not seq:
        return ""
    item = seq[0]
    value = getattr(item, "value", None)
    if value is None:
        value = getattr(item, "CodeValue", None)
    return str(value or "")


def iter_tag_names(ds: Dataset) -> Iterable[str]:
    """递归遍历实例内的全部标签名（用于患者身份自检与测试断言）。"""
    for elem in ds:
        name = str(elem.keyword or elem.tag)
        yield name
        value = elem.value
        if isinstance(value, Dataset):
            yield from iter_tag_names(value)
        elif isinstance(value, (list, tuple)) or value.__class__.__name__ == "Sequence":
            for item in value:
                if isinstance(item, Dataset):
                    yield from iter_tag_names(item)


def assert_no_patient_identity(ds: Dataset) -> None:
    """SR 实例自检：出现任何患者身份标签即抛错。"""
    found = sorted(set(iter_tag_names(ds)) & set(FORBIDDEN_TAGS))
    if found:
        raise AssertionError(f"SR 实例出现患者身份标签：{found}")


__all__ = [
    "SR_SOP_CLASS_UID",
    "SR_STORAGE_SOP_CLASS_UID",
    "DX_SOP_CLASS_UID",
    "SC_SOP_CLASS_UID",
    "TEMPLATE_ID",
    "DCM_MAPPING_RESOURCE",
    "PRIVATE_SCHEME",
    "DOCUMENT_TITLE_CODE",
    "PROCEDURE_CODE",
    "FINDING_TYPE_CODE",
    "VERDICT_CODES",
    "FORBIDDEN_TAGS",
    "verdict_code",
    "encode_measurement_report",
    "read_verdict",
    "read_description",
    "read_frame_references",
    "iter_tag_names",
    "assert_no_patient_identity",
]