"""M3 SR 内容模型与 DCID 7021 / BCID 100 校验测试。

对应 task.json id 32 的四条 steps：

1. **内容模型**：`MeasurementGroup` 挂观察项 / 发现项 / 参照帧引用，
   `MeasurementReportModel` 挂根主题与若干测量组。
2. **码表校验**：根主题与测量组概念码须落在 **DCID 7021**，模板分组码须落在
   **BCID 100**；非法码由校验层抛 `SRContentError`，**不静默换成默认码**。
3. **参照帧引用**：按帧的 SOP Instance UID（可带 `Referenced Frame Number`）
   写进 `CurrentRequestedProcedureEvidenceSequence`，并与内容模型逐条对账。
4. **编码结果合规**：`encode_measurement_report` 产出的实例读回后，
   `SOPClassUID` 为 Comprehensive SR、报告主题码为 `126000`（DCID 7021）、
   测量组容器为 `126010`、模板标识为 `1500`、参照帧 ≥ 2 条。

注意：SOP Class UID `1.2.840.10008.5.1.4.1.1.88.33` 与根容器概念码 `126000`
是两回事——前者是存储 SOP 类，后者是 DCID 7021 的报告主题码，断言里分开写。
"""

from __future__ import annotations

import numpy as np
import pytest

from cxrc.compare.delta import build_item
from cxrc.dicomweb.wado import Window
from cxrc.sr.model import (
    BCID_100_PROCEDURE_CODES,
    DCID_7021_MEASUREMENT_GROUPS,
    DCID_7021_REPORT_TITLES,
    ROLE_NOW,
    ROLE_PRIOR,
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
from cxrc.sr.tid1500 import SR_SOP_CLASS_UID, encode_measurement_report, read_frame_references

STUDY_UID = "1.2.826.0.1.3680043.10.100.1.20260101"
PRIOR_STUDY_UID = "1.2.826.0.1.3680043.10.100.1.20251201"
NOW_SOP_UID = f"{STUDY_UID}.1.1"
PRIOR_SOP_UID = f"{PRIOR_STUDY_UID}.1.1"


def _frames(*, now_frame: int | None = None, prior_frame: int | None = None) -> list[FrameReference]:
    return [
        FrameReference(
            role=ROLE_NOW,
            sop_instance_uid=NOW_SOP_UID,
            study_instance_uid=STUDY_UID,
            series_instance_uid=f"{STUDY_UID}.1",
            frame_number=now_frame,
        ),
        FrameReference(
            role=ROLE_PRIOR,
            sop_instance_uid=PRIOR_SOP_UID,
            study_instance_uid=PRIOR_STUDY_UID,
            series_instance_uid=f"{PRIOR_STUDY_UID}.1",
            frame_number=prior_frame,
        ),
    ]


def _item():
    prior = np.full((64, 64), 30, dtype=np.uint16)
    now = prior.copy()
    now[20:40, 20:40] = 90
    return build_item(
        accession_no="EX-SAMPLE-0001",
        now_study_uid=STUDY_UID,
        now_series_uid=f"{STUDY_UID}.1",
        now_sop_uid=NOW_SOP_UID,
        prior_study_uid=PRIOR_STUDY_UID,
        prior_series_uid=f"{PRIOR_STUDY_UID}.1",
        prior_sop_uid=PRIOR_SOP_UID,
        window=Window(center=40.0, width=400.0),
        pixels_now=now,
        pixels_prior=prior,
        near_threshold=0.05,
        detection_threshold=0.20,
        created_at="2026-01-01T09:00:00+08:00",
    )


def _group(**kwargs) -> MeasurementGroup:
    base = {
        "observations": [
            ObservationItem(
                name_code="CXRC-M001",
                meaning="变化像素占比",
                value=12.5,
                unit_code="%",
                unit_meaning="Percent",
            )
        ],
        "findings": [
            FindingItem(name_code="CXRC-V01", meaning="明确变化", text="右下肺纹理增粗，请复核。")
        ],
        "frames": _frames(),
    }
    base.update(kwargs)
    return MeasurementGroup(**base)


# --------------------------------------------------------------------------
# 1. 内容模型：观察项 / 发现项 / 参照帧
# --------------------------------------------------------------------------

def test_measurement_report_model_accepts_valid_content():
    model = MeasurementReportModel(groups=[_group()]).validate()
    assert model.title_code == "126000"
    assert model.template_id == "1500"
    group = model.groups[0]
    assert [o.meaning for o in group.observations] == ["变化像素占比"]
    assert [f.meaning for f in group.findings] == ["明确变化"]
    assert [fr.role for fr in group.frames] == [ROLE_NOW, ROLE_PRIOR]


def test_measurement_group_requires_frames_and_content():
    with pytest.raises(SRContentError, match="缺少参照帧引用"):
        _group(frames=[]).validate()
    with pytest.raises(SRContentError, match="既无观察项也无发现项"):
        _group(observations=[], findings=[]).validate()


def test_duplicate_frame_reference_rejected():
    with pytest.raises(SRContentError, match="参照帧重复引用"):
        _group(frames=[_frames()[0], _frames()[0]]).validate()


# --------------------------------------------------------------------------
# 2. 码表校验：合法码放行、非法码拒绝
# --------------------------------------------------------------------------

def test_legal_codes_pass_dcid7021_and_bcid100():
    for code in DCID_7021_REPORT_TITLES:
        assert validate_report_title(code) == code
    for code in DCID_7021_MEASUREMENT_GROUPS:
        assert validate_measurement_group_name(code) == code
    for code in BCID_100_PROCEDURE_CODES:
        assert validate_procedure_code(code) == code


@pytest.mark.parametrize(
    "bad_code",
    ["126999", "999999999", "", "126010", "ImagingMeasurementReport"],
)
def test_illegal_report_title_code_rejected(bad_code):
    """126010 是测量组码，拿它当报告主题必须被拒（码表不串用）。"""
    with pytest.raises(SRContentError, match="不在 DCID 7021"):
        validate_report_title(bad_code)


@pytest.mark.parametrize("bad_code", ["126000", "12601", "0000", "TBD"])
def test_illegal_measurement_group_code_rejected(bad_code):
    with pytest.raises(SRContentError, match="不在 DCID 7021"):
        validate_measurement_group_name(bad_code)


def test_illegal_procedure_code_rejected():
    with pytest.raises(SRContentError, match="不在 BCID 100"):
        validate_procedure_code("111111")


def test_illegal_codes_rejected_at_model_level():
    with pytest.raises(SRContentError, match="不在 DCID 7021"):
        MeasurementReportModel(title_code="126999", groups=[_group()]).validate()
    with pytest.raises(SRContentError, match="不在 DCID 7021"):
        _group(name_code="126000").validate()
    with pytest.raises(SRContentError, match="不在 BCID 100"):
        _group(procedure_code="363679006").validate()
    with pytest.raises(SRContentError, match="模板标识必须是 1500"):
        MeasurementReportModel(template_id="1400", groups=[_group()]).validate()


def test_illegal_frame_reference_rejected():
    with pytest.raises(SRContentError, match="角色非法"):
        FrameReference(role="unknown", sop_instance_uid=NOW_SOP_UID)
    with pytest.raises(SRContentError, match="不是合法 DICOM UID"):
        FrameReference(role=ROLE_NOW, sop_instance_uid="not-a-uid")
    with pytest.raises(SRContentError, match="必须 ≥1"):
        FrameReference(role=ROLE_NOW, sop_instance_uid=NOW_SOP_UID, frame_number=0)


# --------------------------------------------------------------------------
# 3. 参照帧引用写入与一致性校验
# --------------------------------------------------------------------------

def test_encode_writes_frame_references_into_evidence_sequence():
    item = _item()
    ds = encode_measurement_report(
        item,
        description="右下肺纹理较前增粗，建议结合本次症状复核。",
        frame_references=_frames(now_frame=3, prior_frame=7),
    )
    frames = read_frame_references(ds)
    assert [(f["sop_instance_uid"], f["frame_number"]) for f in frames] == [
        (NOW_SOP_UID, 3),
        (PRIOR_SOP_UID, 7),
    ]
    assert {f["study_instance_uid"] for f in frames} == {STUDY_UID, PRIOR_STUDY_UID}
    # 参照帧层不得带患者身份序列
    for study in ds.CurrentRequestedProcedureEvidenceSequence:
        assert "ReferencedPatientSequence" not in study


def test_encode_without_frame_numbers_keeps_both_references():
    ds = encode_measurement_report(_item(), description="右下肺纹理较前增粗。")
    frames = list(iter_evidence_frames(ds))
    assert len(frames) == 2
    assert all(f["frame_number"] is None for f in frames)


def test_frame_consistency_detects_mismatch():
    ds = encode_measurement_report(_item(), description="右下肺纹理较前增粗。")
    # 声明里多一条模型没有的帧 → 一致性校验必须报错，而不是静默放行
    with pytest.raises(SRContentError, match="参照帧引用与内容模型不一致"):
        validate_frame_consistency(ds, _frames(now_frame=1) + [
            FrameReference(role=ROLE_PRIOR, sop_instance_uid=f"{PRIOR_STUDY_UID}.1.9")
        ])
    with pytest.raises(SRContentError, match="参照帧引用与内容模型不一致"):
        validate_frame_consistency(ds, _frames(now_frame=1))


# --------------------------------------------------------------------------
# 4. 编码结果符合 spec：SOP Class、根概念、测量组概念、模板标识
# --------------------------------------------------------------------------

def test_encoded_report_conforms_to_spec():
    ds = encode_measurement_report(
        _item(),
        description="右下肺纹理较前增粗，建议结合本次症状复核。",
        frame_references=_frames(now_frame=2, prior_frame=5),
    )
    summary = validate_encoded_measurement_report(ds)

    assert ds.SOPClassUID == SR_SOP_CLASS_UID == "1.2.840.10008.5.1.4.1.1.88.33"
    # 根容器概念码是 DCID 7021 的报告主题，不是 SOP Class UID
    assert summary["report_title_code"] == "126000"
    assert summary["report_title_code"] in DCID_7021_REPORT_TITLES
    assert summary["template_id"] == "1500"
    assert summary["procedure_code"] == "363679005"
    assert summary["measurement_groups"] == ["126010"]
    assert summary["measurement_groups"][0] in DCID_7021_MEASUREMENT_GROUPS
    assert len(summary["frames"]) == 2


def test_encoded_report_illegal_frame_number_rejected():
    """模型层拒绝非法帧号；这里验证校验层也能拦住被手工塞进去的坏实例。"""
    from pydicom import Dataset

    bad = Dataset()
    sop = Dataset()
    sop.ReferencedSOPInstanceUID = NOW_SOP_UID
    sop.ReferencedFrameNumber = "0"
    series = Dataset()
    series.SeriesInstanceUID = f"{STUDY_UID}.1"
    series.ReferencedSOPSequence = [sop]
    study = Dataset()
    study.StudyInstanceUID = STUDY_UID
    study.ReferencedSeriesSequence = [series]

    other = Dataset()
    sop2 = Dataset()
    sop2.ReferencedSOPInstanceUID = PRIOR_SOP_UID
    series2 = Dataset()
    series2.SeriesInstanceUID = f"{PRIOR_STUDY_UID}.1"
    series2.ReferencedSOPSequence = [sop2]
    study2 = Dataset()
    study2.StudyInstanceUID = PRIOR_STUDY_UID
    study2.ReferencedSeriesSequence = [series2]

    ds = encode_measurement_report(_item(), description="右下肺纹理较前增粗。")
    ds.CurrentRequestedProcedureEvidenceSequence = [study, study2]
    with pytest.raises(SRContentError, match="Referenced Frame Number 非法"):
        validate_encoded_measurement_report(ds)