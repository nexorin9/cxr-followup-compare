"""M5 医师逐条确认门禁测试。

三组断言，对应 task.json id 12 的三条 steps：

1. **三个动作的接口与状态推进**：确认 / 改写都**不**迁移状态（确认是带署名的
   动作，不是状态）；否掉推进到「已驳回」终态；改写同时留下模型原文与改写人。
   三个动作都必须署名，否掉还必须填原因——否则无法复核。
2. **写回报文装配前的门禁过滤**：四条待确认条目里只确认 2 条，装配出的报文
   **恰好含这 2 条**；未确认的第 3 条与已驳回的第 4 条都不出现在报文里。
   断言落在**真实 SR 字节**上（``encode_measurement_report`` 产出的 Dataset），
   不是只数 Python 列表——报文里真没有那些检查号才算数。
3. **报文内容取定稿文字**：改写条目进 SR 的是医师改写后的句子，模型原话
   只留在留痕表里；确认人与确认动作随条目一起带出。
"""

from __future__ import annotations

import dataclasses
import io

import numpy as np
import pydicom
import pytest

from cxrc.compare.delta import STATUS_PENDING_CONFIRMATION, build_item
from cxrc.dicomweb.wado import Window
from cxrc.sr.tid1500 import encode_measurement_report, read_description
from cxrc.state import (
    ACTION_CONFIRM,
    ACTION_REJECT,
    ACTION_REWRITE,
    ConfirmationGate,
    ConfirmationRequired,
    ItemLifecycle,
    ItemStore,
    STATUS_REJECTED,
)

STUDY_UID = "1.2.826.0.1.3680043.10.100.1.20260101"
PHYSICIAN = "放射科医师A"

#: 四条待确认条目：1、2 待确认；3 未确认；4 已驳回
FOUR_ITEMS = ("EX-SAMPLE-0001", "EX-SAMPLE-0002", "EX-SAMPLE-0003", "EX-SAMPLE-0004")
#: 医师改写后落在报文里的文字
REWRITTEN = "右下肺纹理较前增粗，建议结合本次症状复核。"


def _item(accession_no: str, *, created_at: str = "2026-01-01T09:00:00+08:00"):
    """走真实 build_item 造一条确定性差异条目（不手搓字段）。"""
    # UID 分量不允许前导零，用序号去掉零填充
    series = str(int(accession_no.rsplit("-", 1)[-1]))
    prior = np.full((64, 64), 30, dtype=np.uint16)
    now = prior.copy()
    now[20:40, 20:40] = 90
    return build_item(
        accession_no=accession_no,
        now_study_uid=STUDY_UID,
        now_series_uid=f"{STUDY_UID}.{series}",
        now_sop_uid=f"{STUDY_UID}.{series}.1",
        prior_study_uid=f"{STUDY_UID}.0",
        prior_series_uid=f"{STUDY_UID}.0",
        prior_sop_uid=f"{STUDY_UID}.0.1",
        window=Window(center=40.0, width=400.0),
        pixels_now=now,
        pixels_prior=prior,
        near_threshold=0.05,
        detection_threshold=0.20,
        created_at=created_at,
    )


@pytest.fixture()
def scenario(tmp_db):
    """四条待确认条目入库，返回 (store, gate, lifecycle, 条目列表)。"""
    store = ItemStore(tmp_db)
    items = [
        dataclasses.replace(_item(acc), status=STATUS_PENDING_CONFIRMATION)
        for acc in FOUR_ITEMS
    ]
    for item in items:
        assert store.insert_item(item) is True
    lifecycle = ItemLifecycle(store)
    yield store, ConfirmationGate(store, lifecycle=lifecycle), lifecycle, items
    store.close()


def _payload_datasets(gate: ConfirmationGate, items):
    """把门禁放行的条目真的编成 SR——断言落在报文字节上。"""
    return [
        encode_measurement_report(entry.item, description=entry.description)
        for entry in gate.build_payload(items)
    ]


def _bytes(dataset) -> bytes:
    """把 SR 序列化成真正会 POST 出去的那串字节（不是 Dataset 的 JSON 视图）。"""
    buf = io.BytesIO()
    pydicom.dcmwrite(buf, dataset, enforce_file_format=True)
    return buf.getvalue()


def _descriptions(datasets) -> list[str]:
    """从 SR 里把复核提示语读回来——验证报文文字，而不是回读内存里的入参。"""
    return [read_description(ds) for ds in datasets]


# ---------------------------------------------------------------------------
# 1. 三个动作的接口与状态推进
# ---------------------------------------------------------------------------


def test_confirm_records_an_action_without_moving_state(scenario) -> None:
    """确认是带署名的动作而非状态迁移：条目留在待确认，写回成功才是状态迁移。"""
    store, gate, lifecycle, items = scenario
    item = items[0]

    action = gate.confirm(item.item_id, actor=PHYSICIAN, reason="已核对前后两帧")

    assert action.action == ACTION_CONFIRM
    assert action.actor == PHYSICIAN
    assert action.final_summary == item.summary  # 确认即采纳原文
    assert lifecycle.status_of(item.item_id) == STATUS_PENDING_CONFIRMATION
    assert store.list_transitions(item.item_id) == []  # 确认不产生状态跃迁
    assert store.count_confirmations(item.item_id) == 1
    assert gate.is_confirmed(item.item_id) is True


def test_rewrite_keeps_the_model_text_and_the_rewriter(scenario) -> None:
    """改写必须同时留下「机器说的」与「医师签的」，供事后复核。"""
    store, gate, _lifecycle, items = scenario
    item = items[0]

    action = gate.rewrite(
        item.item_id, actor=PHYSICIAN, summary=REWRITTEN, reason="模型原话偏笼统"
    )

    assert action.original_summary == item.summary and item.summary != REWRITTEN
    assert action.final_summary == REWRITTEN
    assert action.actor == PHYSICIAN
    # 留痕表里两版文字都在，改写人署得住
    row = store.last_confirmation(item.item_id)
    assert (row["original_summary"], row["final_summary"]) == (item.summary, REWRITTEN)
    assert row["actor"] == PHYSICIAN
    assert gate.description_of(item) == REWRITTEN
    assert gate.is_confirmed(item.item_id) is True


def test_reject_advances_to_a_terminal_state_and_blocks_the_payload(scenario) -> None:
    """否掉是临床判断：要原因、要署名，且条目就此终止、永不进报文。"""
    store, gate, lifecycle, items = scenario
    item = items[3]

    gate.reject(item.item_id, actor=PHYSICIAN, reason="体位伪影所致，不采纳")

    assert lifecycle.status_of(item.item_id) == STATUS_REJECTED
    assert [t["to_status"] for t in store.list_transitions(item.item_id)] == [STATUS_REJECTED]
    assert gate.is_confirmed(item.item_id) is False
    with pytest.raises(ConfirmationRequired):
        gate.assert_confirmed(item.item_id)


def test_last_action_wins_so_a_revert_cannot_smuggle_into_the_payload(scenario) -> None:
    """先确认又改主意否掉时，以**最后一次**动作为准——历史确认行不作数。"""
    store, gate, lifecycle, items = scenario
    item = items[0]

    gate.confirm(item.item_id, actor=PHYSICIAN)
    assert gate.is_confirmed(item.item_id) is True

    gate.reject(item.item_id, actor=PHYSICIAN, reason="复核后不采纳")

    assert store.count_confirmations(item.item_id) == 2
    assert gate.last_action(item.item_id) == ACTION_REJECT
    assert gate.is_confirmed(item.item_id) is False
    assert lifecycle.status_of(item.item_id) == STATUS_REJECTED
    assert gate.build_payload([item]) == []


def test_actions_require_a_signed_actor(scenario) -> None:
    """确认动作要经得起复核：无署名的三动作一律拒绝，且不留痕。"""
    store, gate, lifecycle, items = scenario
    item = items[0]

    with pytest.raises(ValueError, match="操作人"):
        gate.confirm(item.item_id, actor="  ")
    with pytest.raises(ValueError, match="操作人"):
        gate.rewrite(item.item_id, actor="", summary=REWRITTEN)
    with pytest.raises(ValueError):
        gate.reject(item.item_id, actor=PHYSICIAN, reason="")  # 否掉必须填原因

    assert store.count_confirmations(item.item_id) == 0
    assert lifecycle.status_of(item.item_id) == STATUS_PENDING_CONFIRMATION


def test_actions_on_a_settled_item_are_refused(scenario) -> None:
    """终态条目不许补签一次「确认」把它捞回报文。"""
    _store, gate, lifecycle, items = scenario
    settled = items[3]
    gate.reject(settled.item_id, actor=PHYSICIAN, reason="不采纳")

    with pytest.raises(ConfirmationRequired, match="已驳回"):
        gate.confirm(settled.item_id, actor=PHYSICIAN)

    assert lifecycle.status_of(settled.item_id) == STATUS_REJECTED


# ---------------------------------------------------------------------------
# 2. 门禁过滤：只确认 2 条 → 报文恰好 2 条
# ---------------------------------------------------------------------------


def test_payload_holds_exactly_the_two_confirmed_items(scenario) -> None:
    """四条待确认里确认 2 条，装配出的写回报文恰好含这 2 条。"""
    store, gate, lifecycle, items = scenario
    gate.confirm(items[0].item_id, actor=PHYSICIAN, reason="已核对前后两帧")
    gate.rewrite(items[1].item_id, actor=PHYSICIAN, summary=REWRITTEN, reason="措辞调整")
    # items[2] 未确认；items[3] 待会儿否掉

    payload = gate.build_payload(items)
    assert len(payload) == 2
    assert [entry.accession_no for entry in payload] == ["EX-SAMPLE-0001", "EX-SAMPLE-0002"]
    assert [entry.action for entry in payload] == [ACTION_CONFIRM, ACTION_REWRITE]
    assert all(entry.confirmed_by == PHYSICIAN for entry in payload)

    # 报文字节层面复核：只有这两个检查号，缺一个都不行
    datasets = _payload_datasets(gate, items)
    assert len(datasets) == 2
    accessions = {str(ds.AccessionNumber) for ds in datasets}
    assert accessions == {"EX-SAMPLE-0001", "EX-SAMPLE-0002"}

    # 未确认的第 3 条确实不在报文里（按真正出站的字节核对）
    blob = b"".join(_bytes(ds) for ds in datasets)
    assert b"EX-SAMPLE-0003" not in blob
    store.close()


def test_unconfirmed_and_rejected_items_never_appear_in_the_payload(scenario) -> None:
    """未确认与已驳回都不进报文——一条都没确认时，报文就是空的。"""
    _store, gate, _lifecycle, items = scenario
    rejected = items[3]
    gate.reject(rejected.item_id, actor=PHYSICIAN, reason="体位伪影所致，不采纳")

    # 全都不确认：一条都不该有报文（而不是「全发出去等医师回头看」）
    assert gate.build_payload(items) == []
    assert _payload_datasets(gate, items) == []

    gate.confirm(items[0].item_id, actor=PHYSICIAN)
    payload = gate.build_payload(items)
    assert [e.item_id for e in payload] == [items[0].item_id]
    assert rejected.item_id not in {e.item_id for e in payload}

    blocked = gate.blocked(items)
    assert set(blocked) == {items[1].item_id, items[2].item_id, items[3].item_id}
    assert "尚未逐条确认" in blocked[items[1].item_id]
    assert "已驳回" in blocked[items[3].item_id]


def test_payload_carries_the_signed_off_text_not_the_raw_model_line(scenario) -> None:
    """报文里写的是医师定稿的文字；模型原话只留在确认留痕表里。"""
    store, gate, _lifecycle, items = scenario
    gate.rewrite(items[1].item_id, actor=PHYSICIAN, summary=REWRITTEN, reason="措辞调整")

    ds = _payload_datasets(gate, [items[1]])[0]
    assert _descriptions([ds]) == [REWRITTEN]
    assert items[1].summary not in REWRITTEN
    assert items[1].summary.encode("utf-8") not in _bytes(ds)  # 模型原话没混进报文字节
    # 模型原话仍在留痕里，没有被改写冲掉
    assert store.last_confirmation(items[1].item_id)["original_summary"] == items[1].summary


def test_rewriting_twice_only_the_final_text_reaches_the_payload(scenario) -> None:
    """二次改写后只有最终定稿进报文，留痕保留完整修改轨迹。"""
    store, gate, _lifecycle, items = scenario
    gate.rewrite(items[1].item_id, actor=PHYSICIAN, summary="第一版改写")
    gate.rewrite(items[1].item_id, actor="放射科医师B", summary=REWRITTEN)

    ds = _payload_datasets(gate, [items[1]])[0]
    assert _descriptions([ds]) == [REWRITTEN]
    assert "第一版改写" not in _bytes(ds).decode("utf-8", errors="ignore")
    assert store.count_confirmations(items[1].item_id) == 2
    assert store.last_confirmation(items[1].item_id)["actor"] == "放射科医师B"


def test_retried_click_leaves_a_single_confirmation_row(scenario) -> None:
    """同一动作重复提交（前端重试）只留一行——confirm_id 确定性派生。"""
    store, gate, _lifecycle, items = scenario
    first = gate.confirm(items[0].item_id, actor=PHYSICIAN, created_at="2026-01-01T09:10:00+08:00")
    second = gate.confirm(items[0].item_id, actor=PHYSICIAN, created_at="2026-01-01T09:10:00+08:00")

    assert first.confirm_id == ""
    assert store.count_confirmations(items[0].item_id) == 1
    assert len(gate.build_payload([items[0]])) == 1


# ---------------------------------------------------------------------------
# 3. 确认留痕表的表结构（无 PatientID 列）
# ---------------------------------------------------------------------------


def test_confirmation_record_carries_no_patient_identity(scenario) -> None:
    """逐列核对确认留痕表：有动作与署名人，没有患者身份列。"""
    store, gate, _lifecycle, items = scenario
    gate.confirm(items[0].item_id, actor=PHYSICIAN)

    columns = store.column_names("confirmation_record")
    assert {"item_id", "action", "original_summary", "final_summary", "actor"} <= set(columns)
    assert not {c.lower() for c in columns} & {"patientid", "patient_id", "patientname", "empi"}
    store.assert_no_patient_identity()