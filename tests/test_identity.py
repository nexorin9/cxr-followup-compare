"""M1 身份绑定：四键一致才配对，任一键缺失/不一致即拒，多解即 AMBIGUOUS。

本文件是 ``matching/identity.py`` 的验收面，覆盖三条硬纪律：

    1. 四键（EMPI ↔ 检查号 ↔ StudyInstanceUID ↔ SeriesInstanceUID）全一致
       才算同一实体的前后片；任一键不一致 → 拒配。
    2. 键**缺失**按「不足以绑定」处理，不放宽成弱匹配（``is_missing_key``）。
    3. 多解歧义 → ``PairingReasonCode.AMBIGUOUS``，且**产出 0 条条目**
       （用真实出站链路 + 真实 SQLite 核对，不只是单元断言）。

脱敏纪律同批验证：拒配文案、异常字符串、落库内容均不含 ``PatientID`` / EMPI 原值。
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from pydicom import dcmread, dcmwrite

from cxrc.config import load_config
from cxrc.dicomweb.qido import SeriesCandidate
from cxrc.mainpath import run_mainpath
from cxrc.matching.identity import (
    MISSING_KEY_REASONS,
    EntityHandle,
    PairedSeries,
    PairingReasonCode,
    PairingRejected,
    StudyCandidate,
    bind_four_keys,
    resolve_prior_study,
)
from cxrc.state.db import ItemStore

from dicomweb_stub import SAMPLES_DIR, STUB_TOKEN, DicomwebStub

EMPI = "DEMO-EMPI-0001"
ACCESSION_NOW = "DEMO-ACC-NOW"
NOW_STUDY = "1.2.826.0.1.3680043.9.7431.1.1"
PRIOR_STUDY = "1.2.826.0.1.3680043.9.7431.1.2"


# --------------------------------------------------------------------------- #
# 纯函数层：四键与歧义
# --------------------------------------------------------------------------- #


def _series(
    *,
    study_uid: str,
    series_uid: str,
    view: str = "PA",
    modality: str = "CR",
    body_part: str = "CHEST",
) -> SeriesCandidate:
    return SeriesCandidate(
        study_instance_uid=study_uid,
        series_instance_uid=series_uid,
        modality=modality,
        body_part_examined=body_part,
        view_position=view,
        study_date="20260101",
        instance_count=1,
    )


def _bind(**overrides: object) -> PairedSeries:
    kwargs: dict[str, object] = {
        "prior_handle": EntityHandle(EMPI),
        "accession_no": ACCESSION_NOW,
        "now_candidates": [_series(study_uid=NOW_STUDY, series_uid="1.1")],
        "prior_candidates": [_series(study_uid=PRIOR_STUDY, series_uid="1.2")],
        "now_study_uid": NOW_STUDY,
        "prior_study_uid": PRIOR_STUDY,
    }
    kwargs.update(overrides)
    return bind_four_keys(EntityHandle(EMPI), **kwargs)  # type: ignore[arg-type]


def test_four_keys_consistent_pairs_ok() -> None:
    """四键全一致 → 唯一配对，前后序列 UID 不同且检查号透传。"""
    paired = _bind()
    assert paired.accession_no == ACCESSION_NOW
    assert paired.now.series_instance_uid == "1.1"
    assert paired.prior.series_instance_uid == "1.2"
    assert paired.now.study_instance_uid == NOW_STUDY
    assert paired.prior.study_instance_uid == PRIOR_STUDY


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"prior_handle": EntityHandle("")}, PairingReasonCode.EMPI_MISSING),
        ({"prior_handle": EntityHandle("OTHER-EMPI")}, PairingReasonCode.EMPI_MISMATCH),
        ({"accession_no": "   "}, PairingReasonCode.ACCESSION_MISSING),
        ({"now_study_uid": ""}, PairingReasonCode.STUDY_UID_MISSING),
        ({"prior_study_uid": NOW_STUDY}, PairingReasonCode.SAME_STUDY),
        ({"now_candidates": []}, PairingReasonCode.NO_NOW_CANDIDATE),
        ({"prior_candidates": []}, PairingReasonCode.NO_PRIOR_CANDIDATE),
        (
            {"prior_candidates": [_series(study_uid="9.9", series_uid="1.2")]},
            PairingReasonCode.FOREIGN_SERIES_MIXED,
        ),
        (
            {"prior_candidates": [_series(study_uid=PRIOR_STUDY, series_uid="1.1")]},
            PairingReasonCode.SAME_SERIES_UID,
        ),
        (
            {"prior_candidates": [_series(study_uid=PRIOR_STUDY, series_uid="1.2", view="AP")]},
            PairingReasonCode.VIEW_CONDITION_MISMATCH,
        ),
    ],
)
def test_any_key_problem_rejected_with_code(
    overrides: dict[str, object], expected: PairingReasonCode
) -> None:
    """任一键不一致 / 缺失 / 混入他检查 → 拒配，且原因码可枚举。"""
    with pytest.raises(PairingRejected) as exc:
        _bind(**overrides)
    assert exc.value.reason_code is expected
    assert exc.value.layer


def test_missing_key_is_rejected_not_relaxed() -> None:
    """键缺失走「不足以绑定」通道，**不**降级成弱匹配（宁缺毋错）。"""
    for overrides in (
        {"prior_handle": EntityHandle("")},
        {"accession_no": ""},
        {"now_study_uid": ""},
    ):
        with pytest.raises(PairingRejected) as exc:
            _bind(**overrides)
        assert exc.value.is_missing_key is True
        assert exc.value.reason_code in MISSING_KEY_REASONS


def test_ambiguous_prior_series_is_ambiguous_code() -> None:
    """同条件序列多解 → AMBIGUOUS，绝不「挑一个凑数」。"""
    with pytest.raises(PairingRejected) as exc:
        _bind(
            prior_candidates=[
                _series(study_uid=PRIOR_STUDY, series_uid="1.2"),
                _series(study_uid=PRIOR_STUDY, series_uid="1.7"),
            ]
        )
    assert exc.value.reason_code is PairingReasonCode.AMBIGUOUS
    assert exc.value.is_ambiguous is True
    assert "歧义" in exc.value.reason


def test_ambiguous_now_series_is_ambiguous_code() -> None:
    with pytest.raises(PairingRejected) as exc:
        _bind(
            now_candidates=[
                _series(study_uid=NOW_STUDY, series_uid="1.1"),
                _series(study_uid=NOW_STUDY, series_uid="1.5"),
            ]
        )
    assert exc.value.reason_code is PairingReasonCode.AMBIGUOUS


def test_ambiguous_empi_multi_study_rejected() -> None:
    """同一 EMPI 命中多个历史检查号 → AMBIGUOUS（多解拒配的最高一层）。"""
    candidates = [
        StudyCandidate(accession_no="A1", study_instance_uid=PRIOR_STUDY, study_date="20260101"),
        StudyCandidate(accession_no="A2", study_instance_uid="9.9.9", study_date="20260201"),
    ]
    with pytest.raises(PairingRejected) as exc:
        resolve_prior_study(EntityHandle(EMPI), EntityHandle(EMPI), candidates)
    assert exc.value.reason_code is PairingReasonCode.AMBIGUOUS
    assert EMPI not in str(exc.value)


def test_resolve_prior_study_single_candidate_is_deterministic() -> None:
    """单解时返回那一次，且不依赖列表顺序。"""
    only = StudyCandidate(accession_no="A1", study_instance_uid=PRIOR_STUDY, study_date="20260101")
    assert resolve_prior_study(EntityHandle(EMPI), EntityHandle(EMPI), [only]) is only
    assert resolve_prior_study(EntityHandle(EMPI), EntityHandle(EMPI), [only, only]) is only


def test_resolve_prior_study_empi_mismatch() -> None:
    with pytest.raises(PairingRejected) as exc:
        resolve_prior_study(
            EntityHandle(EMPI),
            EntityHandle("OTHER"),
            [StudyCandidate(accession_no="A1", study_instance_uid=PRIOR_STUDY)],
        )
    assert exc.value.reason_code is PairingReasonCode.EMPI_MISMATCH


# --------------------------------------------------------------------------- #
# 端到端层：歧义时产出 0 条条目（真实出站链路 + 真实 SQLite）
# --------------------------------------------------------------------------- #


@pytest.fixture()
def stub() -> DicomwebStub:
    with DicomwebStub() as s:
        yield s


def _env(full_env: dict[str, str], base_url: str, db_path: str) -> dict[str, str]:
    env = dict(full_env)
    env["PACS_DICOMWEB_BASE_URL"] = base_url
    env["PACS_DICOMWEB_AUTH_TOKEN"] = STUB_TOKEN
    env["DB_PATH"] = db_path
    return env


def _study_uids() -> dict[str, str]:
    studies: dict[str, str] = {}
    for path in sorted(SAMPLES_DIR.glob("*.dcm")):
        ds = dcmread(str(path), stop_before_pixels=True)
        studies.setdefault(str(ds.StudyInstanceUID), str(ds.StudyDate))
    ordered = sorted(studies, key=lambda uid: studies[uid])
    assert len(ordered) == 2, "样例应含两次检查"
    return {"now": ordered[1], "prior": ordered[0]}


def _samples_with_ambiguous_prior(tmp_path: Path) -> Path:
    """把历史检查复制出一个同条件（CR/CHEST/PA）新序列，制造真实多解。"""
    target = tmp_path / "ambiguous-samples"
    shutil.copytree(SAMPLES_DIR, target)
    uids = _study_uids()
    prior_series = None
    for path in sorted(target.glob("*.dcm")):
        ds = dcmread(str(path), stop_before_pixels=True)
        if str(ds.StudyInstanceUID) == uids["prior"]:
            prior_series = (path, str(ds.SeriesInstanceUID))
            break
    assert prior_series is not None, "样例里应能认出历史序列"
    path, series_uid = prior_series
    clone = dcmread(str(path))
    clone.SeriesInstanceUID = "2.25.9900000000000000900000001"
    clone.SOPInstanceUID = "2.25.9900000000000000900000002"
    dcmwrite(str(path.with_name("ambiguous-clone.dcm")), clone)
    return target


def test_ambiguous_prior_series_end_to_end_produces_zero_items(
    full_env, tmp_path, tmp_db
) -> None:
    """歧义 EMPI 场景走完真实链路：抛 AMBIGUOUS，且 SQLite 里 0 条条目。"""
    uids = _study_uids()
    samples = _samples_with_ambiguous_prior(tmp_path)
    with DicomwebStub(samples) as stub:
        config = load_config(_env(full_env, stub.base_url, tmp_db))
        with pytest.raises(PairingRejected) as exc:
            run_mainpath(
                config=config,
                handle=EntityHandle(EMPI),
                prior_handle=EntityHandle(EMPI),
                accession_no=ACCESSION_NOW,
                now_study_uid=uids["now"],
                prior_study_uid=uids["prior"],
                created_at="2026-10-12T10:00:00+08:00",
            )

    assert exc.value.reason_code is PairingReasonCode.AMBIGUOUS
    with ItemStore(tmp_db) as store:
        assert store.count() == 0, "歧义拒配不得留下任何条目"


def test_empi_mismatch_end_to_end_produces_zero_items(full_env, stub, tmp_db) -> None:
    """跨患者配对同样 0 条：拒配不落库、不留半条记录。"""
    uids = _study_uids()
    config = load_config(_env(full_env, stub.base_url, tmp_db))
    with pytest.raises(PairingRejected) as exc:
        run_mainpath(
            config=config,
            handle=EntityHandle(EMPI),
            prior_handle=EntityHandle("OTHER-EMPI"),
            accession_no=ACCESSION_NOW,
            now_study_uid=uids["now"],
            prior_study_uid=uids["prior"],
            created_at="2026-10-12T10:00:00+08:00",
        )
    assert exc.value.reason_code is PairingReasonCode.EMPI_MISMATCH
    with ItemStore(tmp_db) as store:
        assert store.count() == 0


def test_consistent_end_to_end_pairs_one_item(full_env, stub, tmp_db) -> None:
    """对照组：四键一致 → 恰好 1 条，说明上一条 0 条来自歧义而非链路坏了。"""
    uids = _study_uids()
    config = load_config(_env(full_env, stub.base_url, tmp_db))
    result = run_mainpath(
        config=config,
        handle=EntityHandle(EMPI),
        prior_handle=EntityHandle(EMPI),
        accession_no=ACCESSION_NOW,
        now_study_uid=uids["now"],
        prior_study_uid=uids["prior"],
        created_at="2026-10-12T10:00:00+08:00",
    )
    assert result.inserted is True
    assert result.paired.now.series_instance_uid != result.paired.prior.series_instance_uid
    with ItemStore(tmp_db) as store:
        assert store.count() == 1


# --------------------------------------------------------------------------- #
# 脱敏：PatientID / EMPI 不出内存句柄
# --------------------------------------------------------------------------- #


def test_entity_handle_never_exposes_empi() -> None:
    handle = EntityHandle(EMPI)
    assert EMPI not in repr(handle)
    assert EMPI not in str(handle)
    assert EMPI not in f"{handle}"
    assert EMPI not in handle.redacted
    assert handle.matches(EntityHandle(EMPI))


@pytest.mark.parametrize(
    "overrides",
    [
        {"prior_handle": EntityHandle("OTHER-EMPI")},
        {"accession_no": "  "},
        {
            "prior_candidates": [
                _series(study_uid=PRIOR_STUDY, series_uid="1.2"),
                _series(study_uid=PRIOR_STUDY, series_uid="1.7"),
            ]
        },
    ],
)
def test_rejection_text_carries_no_patient_identity(overrides: dict[str, object]) -> None:
    with pytest.raises(PairingRejected) as exc:
        _bind(**overrides)
    blob = f"{exc.value} {exc.value.reason} {exc.value.layer} {exc.value.reason_code}"
    assert EMPI not in blob
    assert "PatientID" not in blob


def test_series_candidate_schema_has_no_patient_identifier() -> None:
    """QIDO 候选对象本身就没有患者身份列——配对前已断掉。"""
    fields = set(SeriesCandidate.__dataclass_fields__)
    assert not fields & {"PatientID", "PatientName", "patient_id", "empi"}
    assert "empi" not in SeriesCandidate("s", "r", "CR", "CHEST", "PA", "20260101", 1).as_dict()


def test_stored_item_has_no_patient_identity(full_env, stub, tmp_db) -> None:
    """条目落库后：没有身份列，库文件里搜不到 EMPI 原值。"""
    uids = _study_uids()
    config = load_config(_env(full_env, stub.base_url, tmp_db))
    run_mainpath(
        config=config,
        handle=EntityHandle(EMPI),
        prior_handle=EntityHandle(EMPI),
        accession_no=ACCESSION_NOW,
        now_study_uid=uids["now"],
        prior_study_uid=uids["prior"],
        created_at="2026-10-12T10:00:00+08:00",
    )
    with ItemStore(tmp_db) as store:
        assert EMPI not in str(store.column_names())
        store.assert_no_patient_identity()
    assert EMPI.encode("utf-8") not in Path(tmp_db).read_bytes()