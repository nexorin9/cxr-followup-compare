"""M8 审计台账按检查号查询与导出（task.json id 42）。

四组断言，对应 task 的四条 steps：

1. **按检查号聚合**：查一个检查号，只拿到这次复查的条目；另一个检查号的条目、
   确认、工具链一律不混进来。
2. **各段齐全 + 时间序非递减**：条目 / 状态迁移 / 工具链 / 模型调用 / 确认 /
   防护 / 写回回执 / 写回失败八段都在，且合并出的时间线按时间非递减、seq 连号。
3. **导出的结构化文件**：JSON 可解析、格式标识正确、字段齐备，落盘路径可复核。
4. **全链路无 PatientID**：查询结果、导出载荷、导出文件正文三层都过正则扫描；
   库里硬塞一个身份列时导出直接拒绝落盘。
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from cxrc.compare.delta import STATUS_PENDING_CONFIRMATION, build_item
from cxrc.dicomweb.wado import Window
from cxrc.sr.guardrails import GuardrailAuditRecord
from cxrc.state import (
    ACTION_CONFIRM,
    ACTION_REWRITE,
    LEDGER_SCHEMA,
    SEGMENT_ORDER,
    AuditLedger,
    ConfirmationAction,
    ItemStore,
    PatientIdentityLeak,
    Transition,
    assert_no_patient_identity_in,
    safe_filename_component,
    scan_for_patient_identity,
    scan_keys_for_patient_identity,
)
from cxrc.state.db import FORBIDDEN_COLUMNS

STUDY_UID = "1.2.826.0.1.3680043.10.100.2.20260101"
OTHER_STUDY_UID = "1.2.826.0.1.3680043.10.100.2.20260102"
ACCESSION = "EX-SAMPLE-0421"
OTHER_ACCESSION = "EX-SAMPLE-0422"
PHYSICIAN = "放射科医师B"

#: 各环节的时间戳。乱序写入是故意的——台账必须按时间重排，而不是按写入顺序。
T_ITEM = "2026-01-02T10:00:00+08:00"
T_BINDING = "2026-01-02T10:00:05+08:00"
T_MODEL = "2026-01-02T10:00:08+08:00"
T_GUARD = "2026-01-02T10:00:09+08:00"
T_CONFIRM = "2026-01-02T11:20:00+08:00"
T_TRANSITION = "2026-01-02T11:21:00+08:00"
T_RECEIPT = "2026-01-02T11:30:12+08:00"


def _item(accession_no: str, *, study_uid: str = STUDY_UID, series: str, at: str = T_ITEM):
    """走真实 build_item 造确定性条目（不手搓字段、不碰患者身份）。"""
    prior = np.full((64, 64), 30, dtype=np.uint16)
    now = prior.copy()
    now[20:40, 20:40] = 90
    return build_item(
        accession_no=accession_no,
        now_study_uid=study_uid,
        now_series_uid=f"{study_uid}.{series}",
        now_sop_uid=f"{study_uid}.{series}.1",
        prior_study_uid=f"{study_uid}.0",
        prior_series_uid=f"{study_uid}.0",
        prior_sop_uid=f"{study_uid}.0.1",
        window=Window(center=40.0, width=400.0),
        pixels_now=now,
        pixels_prior=prior,
        near_threshold=0.05,
        detection_threshold=0.20,
        created_at=at,
    )


@pytest.fixture()
def ledger_scenario(tmp_db):
    """一个检查号的完整链条（八段齐全）+ 另一个检查号的干扰数据。"""
    store = ItemStore(tmp_db)
    mine = dataclasses.replace(
        _item(ACCESSION, series="42"), status=STATUS_PENDING_CONFIRMATION
    )
    theirs = dataclasses.replace(
        _item(OTHER_ACCESSION, study_uid=OTHER_STUDY_UID, series="43"),
        status=STATUS_PENDING_CONFIRMATION,
    )
    assert store.insert_item(mine) is True
    assert store.insert_item(theirs) is True
    item_id = mine.item_id

    # 工具调用链：两次工具 + 推理耗时，绑定回本条目
    store.record_binding(
        item_id=item_id,
        tool_call_ids=["call-1", "call-2"],
        tool_names=["fetch_prior", "measure_geometry"],
        inference_ms=812.5,
        idempotency_key=mine.idempotency_key,
        chain_fingerprint="fp-ex-sample",
        created_at=T_BINDING,
    )
    # 模型调用审计：只有掩码凭据位
    store.record_model_call(
        {
            "item_id": item_id,
            "idempotency_key": mine.idempotency_key,
            "protocol": "openai-compatible",
            "endpoint_host": "llm.intranet.example",
            "model_name": "hospital-vlm",
            "api_key_masked": "mo****ef",
            "status": "ok",
            "attempts": 1,
            "duration_ms": 640.0,
            "total_tokens": 512,
            "created_at": T_MODEL,
        }
    )
    # 防护命中：诊断性措辞被拦回落
    store.record_guardrail(
        GuardrailAuditRecord(
            audit_id="audit-ex-sample-01",
            item_id=item_id,
            rule_ids=("R-DIAG-01",),
            rule_labels=("诊断性措辞",),
            matched_terms=("考虑肺炎",),
            original_verdict="明确变化",
            fallback_verdict="无法判定",
            original_excerpt="考虑肺炎可能",
            final_description="右下肺纹理较前增粗。",
            created_at=T_GUARD,
            matched_spans=("R-DIAG-01:考虑肺炎@4-8",),
        )
    )
    # 医师先改写后确认：两行留痕，署名人不同
    store.record_confirmation(
        ConfirmationAction(
            item_id=item_id,
            action=ACTION_REWRITE,
            original_summary="右下肺纹理较前增粗，考虑肺炎可能。",
            final_summary="右下肺纹理较前增粗，建议结合症状复核。",
            actor=PHYSICIAN,
            reason="措辞需中性化",
            created_at="2026-01-02T11:10:00+08:00",
        )
    )
    store.record_confirmation(
        ConfirmationAction(
            item_id=item_id,
            action=ACTION_CONFIRM,
            original_summary="右下肺纹理较前增粗，建议结合症状复核。",
            final_summary="右下肺纹理较前增粗，建议结合症状复核。",
            actor=PHYSICIAN,
            created_at=T_CONFIRM,
        )
    )
    store.record_transition(
        Transition(
            item_id=item_id,
            from_status=STATUS_PENDING_CONFIRMATION,
            to_status=STATUS_PENDING_CONFIRMATION,
            reason="确认留痕",
            actor=PHYSICIAN,
            created_at=T_TRANSITION,
        )
    )
    # 写回失败一次 + 成功回执一次：失败原因与回执都要能查到
    store.record_writeback_failure(
        item_id=item_id,
        result_code="STOW_UNAUTHORIZED",
        http_status=401,
        idempotency_key=mine.idempotency_key,
        study_instance_uid=mine.now_study_uid,
        peer_message="缺少写权限凭据",
        outbound_attempts=1,
        retryable=True,
        item_status_before=STATUS_PENDING_CONFIRMATION,
        item_status_after=STATUS_PENDING_CONFIRMATION,
        rolled_back=False,
        created_at="2026-01-02T11:25:00+08:00",
    )
    store.record_writeback(
        idempotency_key=mine.idempotency_key,
        item_id=item_id,
        study_instance_uid=mine.now_study_uid,
        sop_instance_uid=mine.now_sop_uid,
        result_code="STOW_STORED",
        http_status=200,
        outbound_attempts=1,
        peer_message="已接收",
        receipted_at=T_RECEIPT,
        confirmed_by=PHYSICIAN,
        confirmed_at=T_CONFIRM,
        written_at=T_RECEIPT,
    )
    # 干扰数据：另一个检查号的条目与确认，本查询不该看到
    store.record_confirmation(
        ConfirmationAction(
            item_id=theirs.item_id,
            action=ACTION_CONFIRM,
            final_summary="另一张片子的结论。",
            actor="放射科医师C",
            created_at="2026-01-03T09:00:00+08:00",
        )
    )
    yield store, AuditLedger(store), item_id
    store.close()


# ---------------------------------------------------------------------------
# 1. 按检查号聚合
# ---------------------------------------------------------------------------


def test_query_scopes_to_one_accession(ledger_scenario) -> None:
    """查一个检查号，只拿得到这次复查的记录。"""
    store, ledger, item_id = ledger_scenario
    view = ledger.query(ACCESSION)

    assert view.accession_no == ACCESSION
    assert [row["item_id"] for row in view.items] == [item_id]
    assert all(row["item_id"] == item_id for row in view.segments["transition"])
    assert all(row["item_id"] == item_id for row in view.segments["confirmation"])
    # 另一个检查号的条目、确认、时间线事件都不在本次结果里
    assert all(event.item_id == item_id for event in view.events)
    assert all(
        "另一张片子的结论" != str(row.get("final_summary"))
        for row in view.segments["confirmation"]
    )


def test_query_unknown_accession_is_empty(ledger_scenario) -> None:
    """查不存在的检查号返回空视图，不抛错。"""
    _store, ledger, _item_id = ledger_scenario
    view = ledger.query("EX-SAMPLE-NOT-EXIST")
    assert view.items == []
    assert view.events == []
    assert all(view.segment(name) == [] for name in SEGMENT_ORDER)


# ---------------------------------------------------------------------------
# 2. 各段齐全 + 时间序非递减
# ---------------------------------------------------------------------------


def test_query_returns_every_segment_with_payload(ledger_scenario) -> None:
    """八段都有记录，且失败原因与回执都能查到。"""
    _store, ledger, item_id = ledger_scenario
    view = ledger.query(ACCESSION)

    for name in SEGMENT_ORDER:
        assert view.segment(name), f"{name} 段为空"
    assert len(view.segment("confirmation")) == 2
    assert view.segment("writeback")[0]["result_code"] == "STOW_STORED"
    assert view.segment("writeback")[0]["peer_message"] == "已接收"
    assert view.segment("writeback_failure")[0]["http_status"] == 401
    assert view.segment("writeback_failure")[0]["peer_message"] == "缺少写权限凭据"
    assert view.segment("tool_chain")[0]["tool_names"] == [
        "fetch_prior",
        "measure_geometry",
    ]
    # 确认人落在时间线的 actor 上（写回段取确认人，医师段取署名人）
    confirm_events = [e for e in view.events if e.segment == "confirmation"]
    assert [e.actor for e in confirm_events] == [PHYSICIAN, PHYSICIAN]
    assert all(e.item_id == item_id for e in view.events)


def test_timeline_is_time_ordered_and_non_decreasing(ledger_scenario) -> None:
    """时间线按事件时间非递减、seq 从 1 连号，乱序写入也能重排回来。"""
    _store, ledger, _item_id = ledger_scenario
    view = ledger.query(ACCESSION)

    times = [event.at for event in view.events]
    assert times == sorted(times), f"时间序被打乱：{times}"
    assert [e.seq for e in view.events] == list(range(1, len(view.events) + 1))
    # 关键因果：条目建立 → 工具链 → 确认 → 写回失败 → 写回回执
    kinds = [e.segment for e in view.events]
    assert kinds.index("item") < kinds.index("tool_chain")
    assert kinds.index("tool_chain") < kinds.index("confirmation")
    assert kinds.index("confirmation") < kinds.index("writeback_failure")
    assert kinds.index("writeback_failure") < kinds.index("writeback")


def test_export_is_reproducible(ledger_scenario, tmp_path) -> None:
    """同一份库导两次，文件内容逐字节一致（内审要对得上账）。"""
    _store, ledger, _item_id = ledger_scenario
    first = ledger.export(ACCESSION, tmp_path / "a.json", exported_by="内审", exported_at=T_RECEIPT)
    second = ledger.export(ACCESSION, tmp_path / "b.json", exported_by="内审", exported_at=T_RECEIPT)
    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 3. 结构化导出文件
# ---------------------------------------------------------------------------


def test_export_writes_structured_file(ledger_scenario, tmp_path) -> None:
    """导出文件是合法 JSON，格式标识与关键字段齐备，供内审留档。"""
    _store, ledger, item_id = ledger_scenario
    dest = tmp_path / "ledgers" / f"{safe_filename_component(ACCESSION)}.json"
    path = ledger.export(ACCESSION, dest, exported_by=PHYSICIAN, exported_at=T_RECEIPT)

    assert path.is_file()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema"] == LEDGER_SCHEMA
    assert payload["accession_no"] == ACCESSION
    assert payload["exported_by"] == PHYSICIAN
    assert payload["item_count"] == 1
    assert payload["event_count"] == len(payload["timeline"])
    assert payload["items"][0]["item_id"] == item_id
    assert set(payload["segments"]) == set(SEGMENT_ORDER)
    assert payload["segments"]["writeback"][0]["result_code"] == "STOW_STORED"
    # 时间线连号且带序号，可直接当审计轨迹读
    assert [e["seq"] for e in payload["timeline"]] == list(
        range(1, len(payload["timeline"]) + 1)
    )


def test_safe_filename_component_blocks_path_traversal() -> None:
    """检查号来自外部输入，压不成路径穿越片段。"""
    assert safe_filename_component("../../etc/passwd") == "etc_passwd"
    assert safe_filename_component("EX SAMPLE/0001") == "EX_SAMPLE_0001"
    assert safe_filename_component("///") == "unknown-accession"


# ---------------------------------------------------------------------------
# 4. 全链路无 PatientID
# ---------------------------------------------------------------------------


def test_query_and_export_carry_no_patient_identity(ledger_scenario, tmp_path) -> None:
    """查询结果、导出载荷、导出文件正文三层都过正则扫描，无 PatientID。"""
    _store, ledger, _item_id = ledger_scenario
    view = ledger.query(ACCESSION)
    path = ledger.export(ACCESSION, tmp_path / "ledger.json", exported_by=PHYSICIAN)

    # 4.1 查询结果：键名与正文都不含身份标识，且不出现任何禁止列名
    text = json.dumps(view.as_dict(), ensure_ascii=False)
    assert scan_for_patient_identity(text) == []
    for row in view.items:
        assert not {k.lower() for k in row} & FORBIDDEN_COLUMNS
    assert scan_keys_for_patient_identity(view.as_dict()) == []

    # 4.2 导出文件正文扫描（内审拿到的就是这份文件）
    raw = path.read_text(encoding="utf-8")
    assert scan_for_patient_identity(raw) == []
    assert "PatientID" not in raw
    assert "empi" not in raw.lower()

    # 4.3 载荷键扫描：递归走键，命中的应该是空
    payload = json.loads(raw)
    assert scan_for_patient_identity(json.dumps(payload, ensure_ascii=False)) == []
    for name in SEGMENT_ORDER:
        for row in payload["segments"][name]:
            assert not {k.lower() for k in row} & FORBIDDEN_COLUMNS


def test_export_refuses_when_identity_leaks_into_payload() -> None:
    """载荷里混入身份键 → 硬闸拒绝落盘，不产文件。"""
    with pytest.raises(PatientIdentityLeak):
        assert_no_patient_identity_in({"items": [{"PatientID": "P-0001"}]})
    with pytest.raises(PatientIdentityLeak):
        assert_no_patient_identity_in({"note": "对照 patient_name 完成复核"})


def test_query_refuses_when_schema_has_identity_column(tmp_db) -> None:
    """库被人手加了身份列 → 查询路径直接失败，不装作没事发生。"""
    store = ItemStore(tmp_db)
    store._conn.execute("ALTER TABLE difference_item ADD COLUMN patient_id TEXT DEFAULT ''")
    store._conn.commit()
    ledger = AuditLedger(store)
    with pytest.raises(AssertionError):
        ledger.query(ACCESSION)
    store.close()


def test_export_refuses_to_write_when_schema_has_identity_column(tmp_db, tmp_path) -> None:
    """有身份列的库连导出都不给落盘——留档文件只能来自可信库。"""
    store = ItemStore(tmp_db)
    store._conn.execute("ALTER TABLE confirmation_record ADD COLUMN empi TEXT DEFAULT ''")
    store._conn.commit()
    dest = tmp_path / "should-not-exist.json"
    with pytest.raises(AssertionError):
        AuditLedger(store).export(ACCESSION, dest)
    assert not Path(dest).exists()
    store.close()
