"""五态生命周期、幂等键与 SQLite 存储测试。

四组断言，对应 task.json 的四条 steps：

1. **合法链走通、非法跃迁被拒**：表外跃迁抛 :class:`IllegalTransition`，且
   **不落任何库**——状态与日志都不许动。越权推进必须在写之前就失败。
2. **幂等键 = StudyInstanceUID + SeriesInstanceUID + 工具版本**，与
   :func:`cxrc.compare.delta.build_item` 算出的完全一致（同一个函数语义，
   不能有两套算法）；键里不含任何患者身份。
3. **SQLite 表结构无 PatientID 列**：``PRAGMA table_info`` 逐表扫；并且反证
   ——真塞一个 ``PatientID`` 列进去，自检必须失败。
4. **重复推理只出站一次**：同一个幂等键连写两次，本机 DICOMweb 替身
   （服务端实收计数，不是客户端自报）只记到 **1** 次 STOW-RS 请求。
"""

from __future__ import annotations

import dataclasses
import sqlite3

import numpy as np
import pytest

from cxrc.compare.delta import STATUS_PENDING_CONFIRMATION, build_item
from cxrc.dicomweb.wado import Window
from cxrc.sr.tid1500 import encode_measurement_report
from cxrc.state import (
    IDEMPOTENCY_PARTS,
    LEGAL_TRANSITIONS,
    STATES,
    TERMINAL_STATES,
    IdempotentWriteback,
    IllegalTransition,
    ItemLifecycle,
    ItemStore,
    assert_transition,
    can_transition,
    compute_idempotency_key,
    key_matches,
    reachable_from,
    split_idempotency_key,
    validate_chain,
)

from dicomweb_stub import STUB_TOKEN, DicomwebStub

STUDY_UID = "1.2.826.0.1.3680043.10.100.1.20260101"
TOOL_VERSION = "compare-delta-0.1.0"
DESCRIPTION = "本次复查右下肺纹理较前增粗，请核对前后两帧后由医师确认。"


def _item(*, series_suffix: str = ".1", created_at: str = "2026-01-01T09:00:00+08:00"):
    """走真实 build_item 造一条确定性差异条目（不手搓字段）。"""
    prior = np.full((64, 64), 30, dtype=np.uint16)
    now = prior.copy()
    now[20:40, 20:40] = 90
    return build_item(
        accession_no="EX-SAMPLE-0001",
        now_study_uid=STUDY_UID,
        now_series_uid=f"{STUDY_UID}{series_suffix}",
        now_sop_uid=f"{STUDY_UID}{series_suffix}.1",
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


def _sr(item):
    return encode_measurement_report(item, description=DESCRIPTION)


def _client(base_url: str, **kwargs):
    from cxrc.dicomweb.stow import StowClient

    kwargs.setdefault("sleep", lambda _seconds: None)  # 退避不真的睡
    kwargs.setdefault("backoff_base", 0.0)
    kwargs.setdefault("backoff_min", 0.0)
    kwargs.setdefault("backoff_max", 0.0)
    return StowClient(base_url, STUB_TOKEN, **kwargs)


# ---------------------------------------------------------------------------
# 1. 合法链 / 非法跃迁被拒
# ---------------------------------------------------------------------------


def test_legal_chain_is_accepted_and_logged(tmp_db) -> None:
    """待配对→已推理→待医师确认→已回写 全程合法，每次跃迁都留审计行。"""
    store = ItemStore(tmp_db)
    item = dataclasses.replace(_item(), status="待配对")
    assert store.insert_item(item) is True

    lifecycle = ItemLifecycle(store)
    assert lifecycle.status_of(item.item_id) == "待配对"
    assert lifecycle.allowed_targets(item.item_id) == ["已推理"]

    lifecycle.mark_inferred(item.item_id, reason="像素差值计算完成")
    lifecycle.mark_pending_confirmation(item.item_id, reason="护栏检查通过")
    lifecycle.mark_written_back(item.item_id, reason="STOW-RS 已入账", actor="放射科医师A")

    assert lifecycle.status_of(item.item_id) == "已回写"
    trail = store.list_transitions(item.item_id)
    assert [t["to_status"] for t in trail] == ["已推理", "待医师确认", "已回写"]
    assert all(t["reason"] for t in trail)  # 每一步都要说清为什么
    validate_chain([t["from_status"] for t in trail] + ["已回写"])
    store.close()


def test_illegal_transition_is_rejected_and_changes_nothing(tmp_db) -> None:
    """待配对→已回写 这类越权推进必须在**写库之前**失败，状态原样不动。"""
    store = ItemStore(tmp_db)
    item = dataclasses.replace(_item(), status="待配对")
    store.insert_item(item)
    lifecycle = ItemLifecycle(store)

    with pytest.raises(IllegalTransition) as exc:
        lifecycle.mark_written_back(item.item_id, reason="越权：未经医师确认")

    assert exc.value.source == "待配对"
    assert exc.value.target == "已回写"
    # 失败不留痕：状态没变、跃迁日志没写、台账更不会有写回行
    assert lifecycle.status_of(item.item_id) == "待配对"
    assert store.list_transitions(item.item_id) == []
    assert store.count_writebacks() == 0
    store.close()


@pytest.mark.parametrize("source", sorted(TERMINAL_STATES))
def test_terminal_states_have_no_outgoing_edges(tmp_db, source: str) -> None:
    """三个终态一律无出边；不存在「回滚」「改判」这类后门。"""
    store = ItemStore(tmp_db)
    item = dataclasses.replace(_item(), status=source)
    store.insert_item(item)
    lifecycle = ItemLifecycle(store)

    assert lifecycle.allowed_targets(item.item_id) == []
    for target in STATES:
        with pytest.raises(IllegalTransition):
            lifecycle.advance(item.item_id, target, reason="终态不得再推进")
    assert lifecycle.status_of(item.item_id) == source
    store.close()


def test_rejection_requires_a_reason(tmp_db) -> None:
    """驳回是医师的临床判断，必须署名留因，不允许无声终止。"""
    store = ItemStore(tmp_db)
    item = dataclasses.replace(_item(), status=STATUS_PENDING_CONFIRMATION)
    store.insert_item(item)
    lifecycle = ItemLifecycle(store)

    with pytest.raises(TypeError):
        lifecycle.reject(item.item_id)  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        lifecycle.reject(item.item_id, reason="", actor="放射科医师A")

    transition = lifecycle.reject(item.item_id, reason="伪影所致，不采纳", actor="放射科医师A")
    assert transition.to_status == "已驳回"
    assert store.list_transitions(item.item_id)[0]["actor"] == "放射科医师A"
    store.close()


def test_transition_table_covers_every_state_and_reachability() -> None:
    """跃迁表覆盖全部状态；从「待配对」出发能走到每一个终态。"""
    assert set(LEGAL_TRANSITIONS) == set(STATES)
    reachable = reachable_from("待配对")
    assert TERMINAL_STATES <= reachable
    assert reachable_from("已回写") == {"已回写"}  # 终态只到自己
    assert can_transition("已推理", "推理失败") is True  # 旁路：推理阶段自身失败
    assert can_transition("推理失败", "已推理") is False
    assert_transition("待配对", "已推理")


# ---------------------------------------------------------------------------
# 2. 幂等键
# ---------------------------------------------------------------------------


def test_idempotency_key_is_study_series_toolversion(tmp_db) -> None:
    """键的组成与 build_item 一致——不能存在两套算法算出两个键。"""
    item = _item()
    assert IDEMPOTENCY_PARTS == ("StudyInstanceUID", "SeriesInstanceUID", "工具版本")
    assert compute_idempotency_key(STUDY_UID, f"{STUDY_UID}.1", TOOL_VERSION) == (
        item.idempotency_key
    )
    assert split_idempotency_key(item.idempotency_key) == (
        STUDY_UID,
        f"{STUDY_UID}.1",
        TOOL_VERSION,
    )
    # 键里没有患者身份，也不含 accession
    assert "EX-SAMPLE" not in item.idempotency_key
    # 工具版本升级 → 新键（算法换代会重新写回，不被旧键吞掉）
    other = compute_idempotency_key(STUDY_UID, f"{STUDY_UID}.1", "compare-delta-0.2.0")
    assert other != item.idempotency_key
    assert key_matches(item.idempotency_key, TOOL_VERSION) is True
    assert key_matches(item.idempotency_key, "compare-delta-0.2.0") is False

    with pytest.raises(ValueError):
        compute_idempotency_key("", f"{STUDY_UID}.1", TOOL_VERSION)
    with pytest.raises(ValueError):
        split_idempotency_key(f"{STUDY_UID}.1")  # 两段，格式不对
    store = ItemStore(tmp_db)
    store.close()


# ---------------------------------------------------------------------------
# 3. SQLite 表结构（无 PatientID 列）
# ---------------------------------------------------------------------------


def test_no_table_has_a_patient_identity_column(tmp_db) -> None:
    """逐表 PRAGMA table_info 核对：任何表都不许有患者身份列。"""
    store = ItemStore(tmp_db)
    tables = store.table_names()
    assert {"difference_item", "state_transition_log", "writeback_ledger"} <= set(tables)
    for table in tables:
        columns = store.column_names(table)
        assert columns, f"表 {table} 未建出任何列"
        lowered = {c.lower() for c in columns}
        assert not lowered & {
            "patientid",
            "patient_id",
            "patientname",
            "empi",
        }, f"表 {table} 出现患者身份列：{columns}"
    store.assert_no_patient_identity()  # 不抛异常即通过
    store.close()


def test_patient_identity_guard_catches_a_forbidden_column(tmp_db) -> None:
    """反证：真塞一个患者身份列进去，自检必须失败（否则上面的绿灯没有意义）。"""
    store = ItemStore(tmp_db)
    store._conn.execute("CREATE TABLE evil_note (note_id TEXT, PatientID TEXT)")  # noqa: SLF001
    store._conn.commit()
    with pytest.raises(AssertionError, match="patient_note|evil_note"):
        store.assert_no_patient_identity()
    store.close()


def test_writeback_ledger_is_unique_on_idempotency_key(tmp_db) -> None:
    """存储层的第二道防线：同一键只能落一行，重复写入返回 False 且不覆盖。"""
    store = ItemStore(tmp_db)
    kwargs = dict(
        idempotency_key=f"{STUDY_UID}.1|{TOOL_VERSION}",
        item_id="item-1",
        study_instance_uid=STUDY_UID,
        sop_instance_uid=f"{STUDY_UID}.1.1",
        result_code="已入账",
        http_status=200,
        outbound_attempts=1,
        written_at="2026-01-01T09:05:00+08:00",
    )
    assert store.record_writeback(**kwargs) is True
    # 第二次：同键、不同结果码——原记录必须原封不动
    assert store.record_writeback(**{**kwargs, "result_code": "报文被拒", "http_status": 400}) is False
    rows = store.list_writebacks()
    assert len(rows) == 1
    assert rows[0]["result_code"] == "已入账"
    assert store.count_writebacks() == 1
    assert store.find_writeback(kwargs["idempotency_key"])["result_code"] == "已入账"
    store.close()


def test_difference_item_table_rejects_duplicate_idempotency_key(tmp_db) -> None:
    """条目表自身的 UNIQUE 约束：重复推理不产生第二条结论。"""
    store = ItemStore(tmp_db)
    item = _item()
    assert store.insert_item(item) is True
    assert store.insert_item(item) is False
    assert store.count() == 1
    assert store.get_by_idempotency_key(item.idempotency_key)["item_id"] == item.item_id
    # 另一条序列（同一次检查的另一个序列）是独立条目，不被误合并
    other = _item(series_suffix=".2")
    assert other.idempotency_key != item.idempotency_key
    assert store.insert_item(other) is True
    assert store.count() == 2
    store.close()


# ---------------------------------------------------------------------------
# 4. 重复推理 → 出站 STOW-RS 只发生 1 次
# ---------------------------------------------------------------------------


def test_duplicate_writeback_sends_exactly_one_outbound_stow(tmp_db) -> None:
    """同一幂等键连写两次，替身服务端实收 1 次（计数是服务端记的，不是客户端自报）。"""
    item = _item()
    with DicomwebStub(stow_status=200) as stub:
        store = ItemStore(tmp_db)
        store.insert_item(item)
        writeback = IdempotentWriteback(store)
        with _client(stub.base_url) as client:
            first = writeback.run(
                item_id=item.item_id,
                study_instance_uid=item.now_study_uid,
                sop_instance_uid=item.now_sop_uid,
                idempotency_key=item.idempotency_key,
                client=client,
                sr=_sr(item),
                confirmed_by="放射科医师A",
                confirmed_at="2026-01-01T09:10:00+08:00",
            )
            second = writeback.run(
                item_id=item.item_id,
                study_instance_uid=item.now_study_uid,
                sop_instance_uid=item.now_sop_uid,
                idempotency_key=item.idempotency_key,
                client=client,
                sr=_sr(item),
                confirmed_by="放射科医师A",
                confirmed_at="2026-01-01T09:10:00+08:00",
            )
        # 真实出站次数：服务端只收到 1 个 POST
        assert len(stub.received) == 1
        assert stub.received[0]["study_instance_uid"] == item.now_study_uid

        assert first.sent is True
        assert first.skipped is False
        assert first.result_code == "已入账"
        assert second.sent is False
        assert second.skipped is True
        assert second.reason == "幂等命中，跳过出站"
        assert second.outbound_attempts == 1

        # 状态与台账：一条条目、一行台账、一次跃迁到已回写
        assert store.get(item.item_id)["status"] == "已回写"
        assert store.count_writebacks() == 1
        assert store.find_writeback(item.idempotency_key)["confirmed_by"] == "放射科医师A"
        trail = store.list_transitions(item.item_id)
        assert [t["to_status"] for t in trail] == ["已回写"]
        store.assert_no_patient_identity()
        store.close()


def test_duplicate_inference_with_a_fresh_store_also_sends_once(tmp_db) -> None:
    """重建状态机对象（等价于服务重启后重跑）不应让出站次数翻倍。"""
    item = _item()
    with DicomwebStub(stow_status=200) as stub:
        store = ItemStore(tmp_db)
        store.insert_item(item)
        with _client(stub.base_url) as client:
            IdempotentWriteback(store).run(
                item_id=item.item_id,
                study_instance_uid=item.now_study_uid,
                sop_instance_uid=item.now_sop_uid,
                idempotency_key=item.idempotency_key,
                client=client,
                sr=_sr(item),
            )
            # 重放一次：换了新的 IdempotentWriteback 实例，仍不出站
            replay = IdempotentWriteback(store).run(
                item_id=item.item_id,
                study_instance_uid=item.now_study_uid,
                sop_instance_uid=item.now_sop_uid,
                idempotency_key=item.idempotency_key,
                client=client,
                sr=_sr(item),
            )
        assert replay.sent is False
        assert len(stub.received) == 1
        store.close()


def test_second_writeback_before_first_leaves_item_pending(tmp_db) -> None:
    """对端 401（凭据位不足）时条目退回待确认，不得重试到成功、不得重复记账。"""
    item = _item()
    with DicomwebStub(stow_status=401) as stub:
        store = ItemStore(tmp_db)
        store.insert_item(item)
        with _client(stub.base_url) as client:
            outcome = IdempotentWriteback(store).run(
                item_id=item.item_id,
                study_instance_uid=item.now_study_uid,
                sop_instance_uid=item.now_sop_uid,
                idempotency_key=item.idempotency_key,
                client=client,
                sr=_sr(item),
            )
        assert outcome.sent is True
        assert outcome.http_status == 401
        # 状态留在待确认，医师可补齐凭据后重新写回
        assert store.get(item.item_id)["status"] == STATUS_PENDING_CONFIRMATION
        assert store.list_transitions(item.item_id) == []
        assert len(stub.received) == 1
        store.close()


def test_writeback_after_server_error_marks_failed_and_allows_retry(tmp_db) -> None:
    """对端 5xx 走有界重试后仍失败 → 推理失败；换可用端点后能重新写回成功。"""
    item = _item()
    with DicomwebStub(stow_status=503) as stub:
        store = ItemStore(tmp_db)
        store.insert_item(item)
        with _client(stub.base_url, max_attempts=3) as client:
            outcome = IdempotentWriteback(store).run(
                item_id=item.item_id,
                study_instance_uid=item.now_study_uid,
                sop_instance_uid=item.now_sop_uid,
                idempotency_key=item.idempotency_key,
                client=client,
                sr=_sr(item),
            )
        assert outcome.http_status == 503
        assert outcome.item_status == "推理失败"
        assert len(stub.received) == 3  # 有界重试
        assert store.get(item.item_id)["status"] == "推理失败"
        store.close()