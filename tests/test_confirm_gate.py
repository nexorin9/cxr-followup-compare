"""M5 医师确认 / 改写 / 驳回三动作与写回门禁（task.json id 37）。

与 ``test_confirmation_gate.py`` 的分工：那一份测的是**报文里有什么**，
这一份测的是**三个动作各自留下什么、什么情况下整批发不出去**。

四组断言，对应 task 的四条 steps：

1. **三动作的状态约束**：认可（沿用结论）与改写都不迁移状态——确认是带署名的
   动作，写回才是迁移；驳回推进到「已驳回」终态，缺原因或缺署名的动作压根不
   落库（表里不留半条记录）。
2. **门禁 · 拒绝口径**：一次「全部写回」里只要有一条没过门禁，整批拒绝并回显每条
   挡住的原因；断言落在**真实 SR 字节**上，未确认条目的检查号不出现在报文字节里。
3. **门禁 · 过滤口径**：医师「只发这两条」时，未确认与已驳回的条目被挑出去，报文
   恰好含签过字的那几条。
4. **改写留痕**：台账（``gate.history``）里**模型原文与医师改写文本两条都在**，
   而 SR 报文里只出现医师改写后的那句；确认人与确认时间随动作留痕并带进报文条目。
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
    BatchNotReleased,
    ConfirmationGate,
    ConfirmationRequired,
    ItemLifecycle,
    ItemStore,
    STATUS_REJECTED,
)

STUDY_UID = "1.2.826.0.1.3680043.10.100.2.20260101"
PHYSICIAN = "放射科医师B"

#: 三条待确认条目：第 1、2 条签过字，第 3 条始终不签
THREE_ITEMS = ("EX-SAMPLE-0001", "EX-SAMPLE-0002", "EX-SAMPLE-0003")
#: 医师改写后落在报文里的文字
REWRITTEN = "右下肺纹理较前增粗，建议结合本次症状复核。"


def _item(accession_no: str, *, created_at: str = "2026-01-02T10:00:00+08:00"):
    """走真实 build_item 造一条确定性差异条目（不手搓字段）。"""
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
    """三条待确认条目入库，返回 (store, gate, lifecycle, 条目列表)。"""
    store = ItemStore(tmp_db)
    items = [
        dataclasses.replace(_item(acc), status=STATUS_PENDING_CONFIRMATION)
        for acc in THREE_ITEMS
    ]
    for item in items:
        assert store.insert_item(item) is True
    lifecycle = ItemLifecycle(store)
    yield store, ConfirmationGate(store, lifecycle=lifecycle), lifecycle, items
    store.close()


def _bytes(dataset) -> bytes:
    """把 SR 序列化成真正会 POST 出去的那串字节（不是 Dataset 的 JSON 视图）。"""
    buf = io.BytesIO()
    pydicom.dcmwrite(buf, dataset, enforce_file_format=True)
    return buf.getvalue()


def _wire_bytes(gate: ConfirmationGate, items) -> list[bytes]:
    """按写回主路径放行并编码：只有 release() 返回的条目才会变成报文字节。"""
    return [_bytes(encode_measurement_report(e.item, description=e.description))
            for e in gate.release(items)]


# ---------------------------------------------------------------------------
# 1. 三动作的状态迁移约束
# ---------------------------------------------------------------------------


def test_confirm_records_actor_and_time_without_moving_state(scenario) -> None:
    """认可：带署名的动作，不是状态迁移；确认人与确认时间都要留痕。"""
    store, gate, lifecycle, items = scenario
    item = items[0]

    action = gate.confirm(
        item.item_id, actor=PHYSICIAN, reason="已核对前后两帧", created_at="2026-01-02T11:00:00+08:00"
    )

    assert action.action == ACTION_CONFIRM
    assert (action.actor, action.created_at) == (PHYSICIAN, "2026-01-02T11:00:00+08:00")
    assert lifecycle.status_of(item.item_id) == STATUS_PENDING_CONFIRMATION
    assert store.list_transitions(item.item_id) == []


def test_confirm_without_actor_is_rejected_before_anything_is_written(scenario) -> None:
    """空署名的动作不该在台账里留下半条记录。"""
    store, gate, _lifecycle, items = scenario

    with pytest.raises(ValueError, match="操作人"):
        gate.confirm(items[0].item_id, actor="  ")

    assert store.count_confirmations(items[0].item_id) == 0


def test_rewrite_is_an_action_not_a_state_change(scenario) -> None:
    """改写：采纳结论但换掉提示语，状态仍留在待确认。"""
    _store, gate, lifecycle, items = scenario

    action = gate.rewrite(items[1].item_id, actor=PHYSICIAN, summary=REWRITTEN)

    assert action.action == ACTION_REWRITE
    assert lifecycle.status_of(items[1].item_id) == STATUS_PENDING_CONFIRMATION
    assert gate.is_confirmed(items[1].item_id) is True


def test_reject_needs_a_reason_and_moves_to_a_terminal_state(scenario) -> None:
    """驳回：必须同时有原因与署名人，且条目就此终止。"""
    store, gate, lifecycle, items = scenario
    item = items[1]

    with pytest.raises(ValueError, match="原因"):
        gate.reject(item.item_id, actor=PHYSICIAN, reason="  ")
    assert store.count_confirmations(item.item_id) == 0
    assert lifecycle.status_of(item.item_id) == STATUS_PENDING_CONFIRMATION

    gate.reject(item.item_id, actor=PHYSICIAN, reason="体位伪影所致，不采纳")

    assert lifecycle.status_of(item.item_id) == STATUS_REJECTED
    assert store.list_confirmations(item.item_id)[0]["action"] == ACTION_REJECT
    assert gate.is_confirmed(item.item_id) is False


def test_actions_are_refused_on_items_that_left_the_pending_state(scenario) -> None:
    """终态条目没有出边：驳回之后不能再补签一次认可把它捞回报文。"""
    _store, gate, lifecycle, items = scenario
    item = items[1]
    gate.reject(item.item_id, actor=PHYSICIAN, reason="不采纳")

    for call in (
        lambda: gate.confirm(item.item_id, actor=PHYSICIAN),
        lambda: gate.rewrite(item.item_id, actor=PHYSICIAN, summary=REWRITTEN),
        lambda: gate.reject(item.item_id, actor=PHYSICIAN, reason="再否一次"),
    ):
        with pytest.raises(ConfirmationRequired, match="已驳回"):
            call()

    assert lifecycle.status_of(item.item_id) == STATUS_REJECTED


# ---------------------------------------------------------------------------
# 2. 门禁 · 拒绝口径：缺任一确认则整批拒绝写回
# ---------------------------------------------------------------------------


def test_one_unconfirmed_item_refuses_the_whole_batch(scenario) -> None:
    """医师点「全部写回」而清单里混着一条没签过字的条目时，整批都不发。"""
    _store, gate, _lifecycle, items = scenario
    gate.confirm(items[0].item_id, actor=PHYSICIAN)
    gate.rewrite(items[1].item_id, actor=PHYSICIAN, summary=REWRITTEN)
    # items[2] 始终未确认

    with pytest.raises(BatchNotReleased) as excinfo:
        gate.release(items)

    assert list(excinfo.value.blocked) == [items[2].item_id]
    assert "尚未逐条确认" in excinfo.value.blocked[items[2].item_id]


def test_refused_batch_produces_no_sr_bytes_for_the_signed_items(scenario) -> None:
    """被拒的批次一条报文都不产出——已确认的那两条同样不出现在报文字节里。"""
    store, gate, lifecycle, items = scenario
    gate.confirm(items[0].item_id, actor=PHYSICIAN)
    gate.rewrite(items[1].item_id, actor=PHYSICIAN, summary=REWRITTEN)

    with pytest.raises(BatchNotReleased):
        gate.release(items)

    assert store.count_writebacks() == 0
    assert lifecycle.status_of(items[0].item_id) == STATUS_PENDING_CONFIRMATION
    assert lifecycle.status_of(items[1].item_id) == STATUS_PENDING_CONFIRMATION


def test_a_rejected_item_also_blocks_an_otherwise_signed_batch(scenario) -> None:
    """已驳回条目同样算「未过门禁」，且原因回显的是终态而不是「没确认」。"""
    _store, gate, _lifecycle, items = scenario
    gate.confirm(items[0].item_id, actor=PHYSICIAN)
    gate.confirm(items[1].item_id, actor=PHYSICIAN)
    gate.reject(items[2].item_id, actor=PHYSICIAN, reason="体位伪影所致")

    with pytest.raises(BatchNotReleased) as excinfo:
        gate.release(items)

    assert "已驳回" in excinfo.value.blocked[items[2].item_id]


def test_fully_signed_batch_is_released_with_signed_payload(scenario) -> None:
    """三条都签过字时整批放行，报文恰好三条。"""
    _store, gate, _lifecycle, items = scenario
    for item in items:
        gate.confirm(item.item_id, actor=PHYSICIAN)

    payloads = _wire_bytes(gate, items)

    assert len(payloads) == 3
    blob = b"".join(payloads)
    for item in items:
        assert item.accession_no.encode() in blob


# ---------------------------------------------------------------------------
# 3. 门禁 · 过滤口径：只发签过字的那几条
# ---------------------------------------------------------------------------


def test_filtered_payload_excludes_every_unconfirmed_item(scenario) -> None:
    """「只发这两条」时，未确认的条目既不进列表也不进 SR 字节。"""
    _store, gate, _lifecycle, items = scenario
    gate.confirm(items[0].item_id, actor=PHYSICIAN)
    gate.rewrite(items[1].item_id, actor=PHYSICIAN, summary=REWRITTEN)

    entries = gate.select_confirmed(items)

    assert [e.accession_no for e in entries] == ["EX-SAMPLE-0001", "EX-SAMPLE-0002"]
    blob = b"".join(
        _bytes(encode_measurement_report(e.item, description=e.description)) for e in entries
    )
    assert b"EX-SAMPLE-0003" not in blob


def test_an_unsigned_item_alone_yields_an_empty_payload(scenario) -> None:
    """一条都没签字时装配出空列表——空报文本身也是合法结果。"""
    _store, gate, _lifecycle, items = scenario

    assert gate.build_payload(items) == []
    with pytest.raises(BatchNotReleased):
        gate.release(items)


# ---------------------------------------------------------------------------
# 4. 改写留痕：模型原文与医师改写文本两条都在台账
# ---------------------------------------------------------------------------


def test_rewrite_leaves_both_texts_in_the_ledger(scenario) -> None:
    """台账里同时查得到模型原文与医师改写文本，报文里只有后者。"""
    _store, gate, _lifecycle, items = scenario
    item = items[1]
    model_text = item.summary
    assert model_text != REWRITTEN  # 前提：改写确实换了文字

    gate.rewrite(item.item_id, actor=PHYSICIAN, summary=REWRITTEN, reason="模型原话偏笼统")

    history = gate.history(item.item_id)
    assert len(history) == 1
    recorded = history[0]
    assert recorded.action == ACTION_REWRITE
    assert recorded.original_summary == model_text
    assert recorded.final_summary == REWRITTEN
    assert recorded.actor == PHYSICIAN

    # 报文取定稿文字：模型原话不出现在 SR 的复核提示语里
    entries = gate.select_confirmed([item])
    assert read_description(encode_measurement_report(
        entries[0].item, description=entries[0].description
    )) == REWRITTEN


def test_ledger_keeps_the_whole_action_trail_in_order(scenario) -> None:
    """认可 → 改写 → 驳回：三条留痕按发生顺序可回放，谁在什么时候签的都查得到。"""
    store, gate, _lifecycle, items = scenario
    item = items[1]

    gate.confirm(item.item_id, actor="放射科医师B", created_at="2026-01-02T11:00:00+08:00")
    gate.rewrite(
        item.item_id, actor="放射科医师C",
        summary=REWRITTEN, created_at="2026-01-02T11:05:00+08:00",
    )
    gate.reject(
        item.item_id, actor="放射科医师D",
        reason="复核后认为不采纳", created_at="2026-01-02T11:09:00+08:00",
    )

    trail = gate.history(item.item_id)
    assert [a.action for a in trail] == [ACTION_CONFIRM, ACTION_REWRITE, ACTION_REJECT]
    assert [a.actor for a in trail] == ["放射科医师B", "放射科医师C", "放射科医师D"]
    assert [a.created_at for a in trail] == [
        "2026-01-02T11:00:00+08:00",
        "2026-01-02T11:05:00+08:00",
        "2026-01-02T11:09:00+08:00",
    ]
    # 两次签名 + 一次否掉 = 三行台账，且 confirm_id 各不相同
    assert store.count_confirmations(item.item_id) == 3
    assert len({a.confirm_id for a in trail}) == 3
    # 最后一次动作是否掉 → 该条目已被挡在报文外
    assert gate.is_confirmed(item.item_id) is False


def test_a_repeated_click_leaves_one_row_not_two(scenario) -> None:
    """前端重试同一次点击，台账只留一行，复核轨迹不被冲成两份。"""
    store, gate, _lifecycle, items = scenario
    item = items[0]

    for _ in range(3):
        gate.confirm(
            item.item_id, actor=PHYSICIAN, created_at="2026-01-02T11:00:00+08:00"
        )

    assert store.count_confirmations(item.item_id) == 1
    assert len(gate.history(item.item_id)) == 1


def test_payload_entry_carries_the_signing_physician_and_time(scenario) -> None:
    """报文条目上带着确认人与确认时间，供写回台账与接口回显核对。"""
    _store, gate, _lifecycle, items = scenario
    gate.rewrite(
        items[1].item_id, actor=PHYSICIAN, summary=REWRITTEN,
        created_at="2026-01-02T11:05:00+08:00",
    )

    entry = gate.build_payload([items[1]])[0]

    assert entry.confirmed_by == PHYSICIAN
    assert entry.confirmed_at == "2026-01-02T11:05:00+08:00"
    assert entry.action == ACTION_REWRITE
    assert entry.description == REWRITTEN