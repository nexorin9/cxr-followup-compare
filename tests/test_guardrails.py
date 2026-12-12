"""M3b 措辞护栏 + TID 1500 编码的端到端护栏用例。

对应 task.json 的 task 7 三条 step：

1. TID 1500 Measurement Report 编码：SOP 类 `1.2.840.10008.5.1.4.1.1.88.33`、
   模板 1500、文档 Concept Code 取 DCID 7021（`126000 DCM Imaging Measurement Report`）；
2. 措辞护栏：模型产出诊断性/治疗性措辞 → 判定确定性回落「无法判定」+ 写一条审计，
   模型不得改判定方向；
3. SR 实例内**不含任何患者身份标签**，且同一条目重复编码得到同一 SOP Instance UID。

安全边界（全局硬约束）：本文件只允许断言「诊断性措辞被拦截」，
**不得**构造任何会真的落到 SR 里的诊断结论文本作为放行样例。
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest
from pydicom import dcmread, dcmwrite
from pydicom.sr.codedict import codes

from cxrc.compare.delta import VERDICT_INDETERMINATE, build_item
from cxrc.dicomweb.wado import Window
from cxrc.sr.guardrails import SAFE_FALLBACK_TEXT, apply_guardrails, scan_text
from cxrc.sr.tid1500 import (
    DCM_MAPPING_RESOURCE,
    DOCUMENT_TITLE_CODE,
    SR_SOP_CLASS_UID,
    TEMPLATE_ID,
    assert_no_patient_identity,
    encode_measurement_report,
    iter_tag_names,
    read_description,
    read_verdict,
)
from cxrc.state.db import ItemStore

#: 触发 DIAG-001「诊断性结论表述」与 THER-001「治疗性建议」的模型样例。
#: 该文本只进护栏与审计，**不会**被允许写入 SR。
MODEL_DIAGNOSTIC_TEXT = (
    "与前片相比右下肺纹理增粗，诊断为右下肺肺炎，"
    "考虑诊断肺部感染，建议给予抗生素治疗。"
)

#: 合规的复核提示语：只描述位置与结构差异，不给诊断、不给处置建议。
SAFE_REVIEW_TEXT = "右下肺纹理较前片增粗，两侧肋膈角对比清晰，请放射科医师核对原片。"


def _make_item(accession_no: str = "ACC-DEMO-001"):
    zeros = np.zeros((8, 8), dtype="float32")
    return build_item(
        accession_no=accession_no,
        now_study_uid="1.2.840.113619.2.55.3.604688435.783.1764045840.1",
        now_series_uid="1.2.840.113619.2.55.3.604688435.783.1764045840.1.1",
        now_sop_uid="1.2.840.113619.2.55.3.604688435.783.1764045840.1.1.1",
        prior_study_uid="1.2.840.113619.2.55.3.604688435.783.1764045800.1",
        prior_series_uid="1.2.840.113619.2.55.3.604688435.783.1764045800.1.1",
        prior_sop_uid="1.2.840.113619.2.55.3.604688435.783.1764045800.1.1.1",
        window=Window(center=40.0, width=400.0),
        pixels_now=zeros,
        pixels_prior=zeros,
        near_threshold=0.02,
        detection_threshold=0.05,
        created_at="2026-10-12T09:30:00",
    )


@pytest.fixture()
def store(tmp_path):
    with ItemStore(tmp_path / "state.sqlite3") as st:
        yield st


# ---------------------------------------------------------------- 护栏


def test_scan_text_识别诊断性与治疗性措辞():
    hits = scan_text(MODEL_DIAGNOSTIC_TEXT)
    rule_ids = {h.rule_id for h in hits}
    assert "DIAG-001" in rule_ids, f"未识别诊断性结论表述，实际命中 {rule_ids}"
    assert "THER-001" in rule_ids, f"未识别治疗性建议，实际命中 {rule_ids}"


def test_scan_text_对合规复核提示语零命中():
    assert scan_text(SAFE_REVIEW_TEXT) == ()


def test_护栏拦截后判定回落无法判定并写一条审计(store):
    item = _make_item()
    before = store.count_guardrail_hits()

    outcome = apply_guardrails(
        verdict=item.verdict,
        description=MODEL_DIAGNOSTIC_TEXT,
        item_id=item.item_id,
        created_at=item.created_at,
        audit_recorder=store.record_guardrail,
    )

    assert outcome.blocked is True
    assert outcome.verdict == VERDICT_INDETERMINATE
    assert outcome.description == SAFE_FALLBACK_TEXT
    assert outcome.audited is True

    rows = store.list_guardrail_hits(item_id=item.item_id)
    assert len(rows) == 1, f"一次拦截应只落 1 条审计，实际 {len(rows)}"
    assert store.count_guardrail_hits() == before + 1

    row = rows[0]
    assert VERDICT_INDETERMINATE in row["fallback_verdict"]
    assert "DIAG-001" in row["rule_ids"]
    assert row["final_description"] == SAFE_FALLBACK_TEXT
    assert row["original_excerpt"] == MODEL_DIAGNOSTIC_TEXT


def test_合规措辞不落审计且判定不变(store):
    item = _make_item()
    outcome = apply_guardrails(
        verdict=item.verdict,
        description=SAFE_REVIEW_TEXT,
        item_id=item.item_id,
        created_at=item.created_at,
        audit_recorder=store.record_guardrail,
    )
    assert outcome.blocked is False
    assert outcome.verdict == item.verdict
    assert outcome.description == SAFE_REVIEW_TEXT
    assert store.count_guardrail_hits() == 0


def test_模型不得改写判定方向(store):
    """模型即便给出合规措辞，也不能把「无明显变化」改成「明确变化」。"""
    item = _make_item()
    outcome = apply_guardrails(
        verdict=item.verdict,
        description=SAFE_REVIEW_TEXT,
        model_verdict="明确变化",
        item_id=item.item_id,
        created_at=item.created_at,
        audit_recorder=store.record_guardrail,
    )
    assert outcome.verdict == item.verdict, "模型改方向未被拦住"
    assert outcome.description == SAFE_FALLBACK_TEXT
    assert [h.rule_id for h in outcome.hits] == ["DIR-001"]
    assert len(store.list_guardrail_hits(item_id=item.item_id)) == 1


def test_拦截后的条目编码为无法判定且审计可查(store):
    """端到端：模型文本 → 护栏 → SR。SR 里只应出现安全兜底文案。"""
    item = _make_item()
    store.insert_item(item)

    outcome = apply_guardrails(
        verdict=item.verdict,
        description=MODEL_DIAGNOSTIC_TEXT,
        item_id=item.item_id,
        created_at=item.created_at,
        audit_recorder=store.record_guardrail,
    )
    ds = encode_measurement_report(
        item,
        description=outcome.description,
        verdict=outcome.verdict,
        trigger_text="模型措辞命中护栏，需人工复核",
    )

    assert read_verdict(ds) == VERDICT_INDETERMINATE
    assert read_description(ds) == SAFE_FALLBACK_TEXT
    assert "诊断为" not in read_description(ds)
    assert store.count_guardrail_hits() == 1


# ---------------------------------------------------------------- TID 1500 编码


def test_合规措辞成功编码为TID1500():
    item = _make_item()
    outcome = apply_guardrails(verdict=item.verdict, description=SAFE_REVIEW_TEXT)
    ds = encode_measurement_report(item, description=outcome.description, verdict=outcome.verdict)

    assert SR_SOP_CLASS_UID == "1.2.840.10008.5.1.4.1.1.88.33"
    assert ds.SOPClassUID == SR_SOP_CLASS_UID
    assert ds.file_meta.MediaStorageSOPClassUID == SR_SOP_CLASS_UID
    assert ds.Modality == "SR"
    assert ds.ContentTemplateSequence[0].TemplateIdentifier == TEMPLATE_ID == "1500"
    assert ds.ContentTemplateSequence[0].MappingResource == DCM_MAPPING_RESOURCE
    # 文档 Concept Code 取 DCID 7021
    assert ds.ConceptNameCodeSequence[0].CodeValue == codes.DCM.ImagingMeasurementReport.value == "126000"
    assert ds.ConceptNameCodeSequence[0].CodeMeaning == DOCUMENT_TITLE_CODE.CodeMeaning
    # 本次与历史两组影像都要进 CurrentRequestedProcedureEvidence
    evidence = ds.CurrentRequestedProcedureEvidenceSequence
    assert len(evidence) == 2
    assert read_verdict(ds) == item.verdict
    assert read_description(ds) == SAFE_REVIEW_TEXT


def test_SR可落盘并读回判定与提示语():
    item = _make_item()
    ds = encode_measurement_report(item, description=SAFE_REVIEW_TEXT)
    path = os.path.join(tempfile.gettempdir(), "cxrc_tid1500_roundtrip.dcm")
    dcmwrite(path, ds, enforce_file_format=True)
    reread = dcmread(path)
    try:
        assert reread.SOPClassUID == SR_SOP_CLASS_UID
        assert reread.ContentTemplateSequence[0].TemplateIdentifier == "1500"
        assert read_verdict(reread) == item.verdict
        assert read_description(reread) == SAFE_REVIEW_TEXT
    finally:
        if os.path.exists(path):
            os.remove(path)


def test_SR实例不含患者身份标签():
    ds = encode_measurement_report(_make_item(), description=SAFE_REVIEW_TEXT)
    tags = set(iter_tag_names(ds))
    assert "PatientID" not in tags
    assert "PatientName" not in tags
    assert_no_patient_identity(ds)  # 命中即抛 AssertionError


def test_重复编码得到同一SOPInstanceUID():
    """STOW-RS 重发幂等：同一条目重复编码 SOP Instance UID 不变。"""
    item = _make_item()
    first = encode_measurement_report(item, description=SAFE_REVIEW_TEXT)
    second = encode_measurement_report(item, description=SAFE_REVIEW_TEXT)
    assert first.SOPInstanceUID == second.SOPInstanceUID
    assert first.SeriesInstanceUID == second.SeriesInstanceUID