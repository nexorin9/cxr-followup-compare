"""最窄端到端主路径：QIDO 召回 → 四键配对 → WADO 取帧 → 1 条差异条目落 SQLite。

一次命令跑完真实出站链路（httpx → 本机 DICOMweb 替身），并断言：
    1. 恰好产出 1 条条目，打印含条目 id 与 状态=待医师确认；
    2. 条目确实落在 SQLite 里（不是只打印）；
    3. 库里没有任何患者身份列，文件里也搜不到 EMPI 原值；
    4. 同一幂等键重跑不产生第二条记录。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydicom import dcmread

from cxrc.compare.delta import STATUS_PENDING_CONFIRMATION
from cxrc.config import load_config
from cxrc.mainpath import run_mainpath
from cxrc.matching.identity import EntityHandle, PairingRejected
from cxrc.state.db import ItemStore

from dicomweb_stub import SAMPLES_DIR, STUB_TOKEN, DicomwebStub

EMPI = "DEMO-EMPI-0001"
ACCESSION_NOW = "DEMO-ACC-NOW"
ACCESSION_PRIOR = "DEMO-ACC-PRIOR"


def _sample_studies() -> tuple[str, str]:
    """按日期与体位从样例里认出「本次」「历史」两次检查的 StudyInstanceUID。"""
    studies: dict[str, set[str]] = {}
    for path in sorted(SAMPLES_DIR.glob("*.dcm")):
        ds = dcmread(str(path), stop_before_pixels=True)
        studies.setdefault(str(ds.StudyInstanceUID), set()).add(str(ds.StudyDate))
    ordered = sorted(studies, key=lambda uid: min(studies[uid]))
    assert len(ordered) == 2, f"样例应含两次检查，实际 {len(ordered)} 次"
    return ordered[1], ordered[0]  # (now, prior)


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


def test_mainpath_lands_one_item(full_env, tmp_db, stub, capsys):
    now_study, prior_study = _sample_studies()
    config = load_config(_env(full_env, stub.base_url, tmp_db))

    result = run_mainpath(
        config=config,
        handle=EntityHandle(EMPI),
        prior_handle=EntityHandle(EMPI),
        accession_no=ACCESSION_NOW,
        now_study_uid=now_study,
        prior_study_uid=prior_study,
        created_at="2026-10-12T09:30:00+08:00",
    )

    line = result.render_line()
    print(line)
    capsys.readouterr()  # 先收走第一次打印，避免与下面的核对输出交错
    print(f"条目行 = {line}")
    print(f"条目 id = {result.item.item_id}")
    print(f"状态 = {result.item.status}")
    print(f"本次序列 = {result.paired.now.series_instance_uid}（体位 {result.paired.now.view_position}）")
    print(f"历史序列 = {result.paired.prior.series_instance_uid}（体位 {result.paired.prior.view_position}）")
    print(f"统一窗 = {result.item.window_center}/{result.item.window_width}")

    assert result.inserted is True
    assert "状态" in line and STATUS_PENDING_CONFIRMATION in line
    assert result.item.item_id in line
    assert result.item.status == STATUS_PENDING_CONFIRMATION

    with ItemStore(tmp_db) as store:
        assert store.count() == 1
        row = store.get(result.item.item_id)
        assert row is not None
        assert row["accession_no"] == ACCESSION_NOW
        assert row["prior_series_uid"] == result.paired.prior.series_instance_uid
        assert row["status"] == STATUS_PENDING_CONFIRMATION

    # 同幂等键重跑：不产生第二条，也不覆盖原结论
    again = run_mainpath(
        config=config,
        handle=EntityHandle(EMPI),
        prior_handle=EntityHandle(EMPI),
        accession_no=ACCESSION_NOW,
        now_study_uid=now_study,
        prior_study_uid=prior_study,
        created_at="2026-10-12T09:31:00+08:00",
    )
    assert again.inserted is False
    assert again.item.item_id == result.item.item_id
    with ItemStore(tmp_db) as store:
        assert store.count() == 1


def test_db_has_no_patient_identity(full_env, tmp_db, stub):
    now_study, prior_study = _sample_studies()
    config = load_config(_env(full_env, stub.base_url, tmp_db))
    run_mainpath(
        config=config,
        handle=EntityHandle(EMPI),
        prior_handle=EntityHandle(EMPI),
        accession_no=ACCESSION_NOW,
        now_study_uid=now_study,
        prior_study_uid=prior_study,
    )
    with ItemStore(tmp_db) as store:
        store.assert_no_patient_identity()
    raw = Path(tmp_db).read_bytes()
    assert EMPI.encode("utf-8") not in raw


def test_cross_view_position_is_not_paired(full_env, tmp_db, stub):
    """历史侧只有 AP 时不得与本次 PA 配对（交叉体位不默认配对）。"""
    now_study, prior_study = _sample_studies()
    config = load_config(_env(full_env, stub.base_url, tmp_db))
    from cxrc.dicomweb.qido import QidoClient

    with QidoClient(config.pacs_dicomweb_base_url, config.pacs_dicomweb_auth_token) as qido:
        now_candidates = qido.recall_series(now_study)
        prior_candidates = qido.recall_series(prior_study)
    assert {c.view_position for c in now_candidates} == {"PA", "AP"}
    assert {c.view_position for c in prior_candidates} == {"PA"}

    with pytest.raises(PairingRejected) as excinfo:
        from cxrc.matching.identity import bind_four_keys

        bind_four_keys(
            EntityHandle(EMPI),
            prior_handle=EntityHandle(EMPI),
            accession_no=ACCESSION_PRIOR,
            now_candidates=[c for c in now_candidates if c.view_position == "AP"],
            prior_candidates=prior_candidates,
            now_study_uid=now_study,
            prior_study_uid=prior_study,
        )
    assert excinfo.value.layer == "模态与部位/体位"