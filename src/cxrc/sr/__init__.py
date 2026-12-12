"""SR 子包：TID 1500 编码 + 措辞护栏。

对外只暴露三个入口：`encode_measurement_report`（编 SR）、
`apply_guardrails`（过护栏）、以及 SR 常量。
"""

from __future__ import annotations

from .guardrails import (
    SAFE_FALLBACK_TEXT,
    GuardrailAuditRecord,
    GuardrailOutcome,
    apply_guardrails,
    enforce_verdict,
    scan_text,
)
from .model import (
    BCID_100_PROCEDURE_CODES,
    DCID_7021_MEASUREMENT_GROUPS,
    DCID_7021_REPORT_TITLES,
    FrameReference,
    FindingItem,
    MeasurementGroup,
    MeasurementReportModel,
    ObservationItem,
    SRContentError,
    iter_evidence_frames,
    validate_encoded_measurement_report,
    validate_frame_consistency,
    validate_measurement_group_name,
    validate_procedure_code,
    validate_report_title,
)
from .tid1500 import (
    DCM_MAPPING_RESOURCE,
    DOCUMENT_TITLE_CODE,
    PROCEDURE_CODE,
    SR_SOP_CLASS_UID,
    TEMPLATE_ID,
    assert_no_patient_identity,
    encode_measurement_report,
    read_description,
    read_frame_references,
    read_verdict,
    verdict_code,
)

__all__ = [
    "SR_SOP_CLASS_UID",
    "TEMPLATE_ID",
    "DCM_MAPPING_RESOURCE",
    "DOCUMENT_TITLE_CODE",
    "PROCEDURE_CODE",
    "SAFE_FALLBACK_TEXT",
    "GuardrailAuditRecord",
    "GuardrailOutcome",
    "encode_measurement_report",
    "read_verdict",
    "read_description",
    "read_frame_references",
    "DCID_7021_REPORT_TITLES",
    "DCID_7021_MEASUREMENT_GROUPS",
    "BCID_100_PROCEDURE_CODES",
    "FrameReference",
    "FindingItem",
    "ObservationItem",
    "MeasurementGroup",
    "MeasurementReportModel",
    "SRContentError",
    "validate_report_title",
    "validate_measurement_group_name",
    "validate_procedure_code",
    "validate_encoded_measurement_report",
    "validate_frame_consistency",
    "iter_evidence_frames",
    "assert_no_patient_identity",
    "verdict_code",
    "apply_guardrails",
    "enforce_verdict",
    "scan_text",
]