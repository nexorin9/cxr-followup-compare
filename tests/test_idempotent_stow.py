"""幂等写回测试：同键不重发、409 不重发、权限不足禁止重试。

对应 M4 的最后一道防线。三条产品级不变量，全部以**服务端计到的出站次数**
为证据（`DicomwebStub.received`），不是客户端自报：

1. **同幂等键写两次 → 出站恰好 1 次**，第二次回放首次回执（结果码、对端消息、
   SR 实例 UID、回执时间），不覆盖台账原记录。
2. **对端 409 判重 = 已写回**：第一次 409 之后，同键再触发**不再出站**，
   条目落到「已回写」且跃迁原因写明是判重而不是一次新的成功。
3. **401/403 禁止重试到成功**：权限类失败只发一次，条目退回「待医师确认」，
   交回人工关口；且这次失败**不污染幂等拦截**——凭据补齐后同一键仍能写成功。

端点是本机 HTTP 替身（测试数据层）。替身可切换 `stow_status` 来模拟
凭据修好后的对端，因此「一次 401 之后能否再写成功」是可验证的，而不是推断的。
"""

from __future__ import annotations

import os

import numpy as np
from pydicom.dataset import Dataset

from cxrc.compare.delta import STATUS_PENDING_CONFIRMATION, build_item
from cxrc.dicomweb.stow import (
    STATUS_WRITTEN_BACK,
    STOW_DUPLICATE,
    StowClient,
)
from cxrc.dicomweb.wado import Window
from cxrc.sr.tid1500 import encode_measurement_report
from cxrc.state.db import ItemStore
from cxrc.state.idempotency import (
    SETTLED_RESULT_CODES,
    IdempotentWriteback,
    compute_idempotency_key,
    is_settled_writeback,
)
from cxrc.state.lifecycle import ItemLifecycle

from dicomweb_stub import STUB_TOKEN, DicomwebStub

STUDY_UID = "1.2.826.0.1.3680043.10.100.1.20260101"
TOOL_VERSION = "compare-delta-0.4.0"
DESCRIPTION = "本次复查右下肺纹理较前增粗，请核对前后两帧后由医师确认。"


def _item(tool_version: str = TOOL_VERSION, *, series_suffix: str = ".1") -> object:
    """构造一条确定性差异条目（走真实的 build_item，不手搓字段）。

    ``series_suffix`` 用来造**另一条结论**：不同序列 → 不同幂等键 → 独立条目，
    状态从「待医师确认」重新起算。已在终态（已回写 / 推理失败）的条目不会被
    二次推进——终态无出边，这是状态机刻意的不变量，测试不能靠改它来图省事。
    """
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
        tool_version=tool_version,
        created_at="2026-01-01T09:00:00+08:00",
    )


def _sr(item) -> Dataset:
    return encode_measurement_report(item, description=DESCRIPTION)


def _client(base_url: str, **kwargs) -> StowClient:
    kwargs.setdefault("sleep", lambda _seconds: None)  # 退避不真的睡
    kwargs.setdefault("backoff_base", 0.0)
    kwargs.setdefault("backoff_min", 0.0)
    # 凭据位来自环境变量；测试里注入的是**替身**口令，不接触任何真实 PACS
    kwargs.setdefault("token", os.environ.get("PACS_STOW_TOKEN") or STUB_TOKEN)
    return StowClient(base_url=base_url, **kwargs)


def _run(store, writeback, client, item, **kwargs):
    return writeback.run(
        item_id=item.item_id,
        study_instance_uid=item.now_study_uid,
        sop_instance_uid=item.now_sop_uid,
        idempotency_key=item.idempotency_key,
        client=client,
        sr=_sr(item),
        **kwargs,
    )


# ---------------------------------------------------------------------------
# 1. 同幂等键重复触发 → 出站恰为 1，且回放原回执
# ---------------------------------------------------------------------------


def test_same_key_twice_sends_exactly_one_outbound_and_replays_receipt(tmp_db) -> None:
    item = _item()
    with DicomwebStub(stow_status=200) as stub:
        store = ItemStore(tmp_db)
        store.insert_item(item)
        writeback = IdempotentWriteback(store)
        with _client(stub.base_url) as client:
            first = _run(store, writeback, client, item, confirmed_by="放射科医师A")
            second = _run(store, writeback, client, item, confirmed_by="放射科医师B")

        # 服务端计数：只收到 1 个 POST
        assert len(stub.received) == 1

        assert first.sent is True and first.result_code == "已入账"
        assert second.sent is False and second.skipped is True
        assert second.reason == "幂等命中，跳过出站"
        assert second.idempotent_hit is True
        assert second.retry_forbidden is True

        # 回放的是**首次**回执：SR 实例 UID 与回执时间与第一次一致，
        # 而不是本次没能发出的那份
        assert second.sop_instance_uid == item.now_sop_uid == first.sop_instance_uid
        assert second.receipted_at == first.receipted_at
        assert second.peer_message == first.peer_message
        assert second.http_status == first.http_status == 200
        assert second.settled is True

        # 台账只有一行，原记录未被覆盖（确认人仍是第一次那位）
        assert store.count_writebacks() == 1
        row = store.find_writeback(item.idempotency_key)
        assert row["confirmed_by"] == "放射科医师A"
        assert store.get(item.item_id)["status"] == STATUS_WRITTEN_BACK
        assert [t["to_status"] for t in store.list_transitions(item.item_id)] == [STATUS_WRITTEN_BACK]
        store.assert_no_patient_identity()
        store.close()


def test_fresh_process_replay_still_sends_once(tmp_db) -> None:
    """服务重启后重跑（同键、不同 IdempotentWriteback 实例）仍不出站。"""
    item = _item()
    with DicomwebStub(stow_status=200) as stub:
        store = ItemStore(tmp_db)
        store.insert_item(item)
        with _client(stub.base_url) as client:
            _run(store, IdempotentWriteback(store), client, item)
            replay = _run(store, IdempotentWriteback(store), client, item)
        assert replay.sent is False
        assert len(stub.received) == 1
        store.close()


def test_tool_version_change_is_a_new_key_and_may_write_again(tmp_db) -> None:
    """算法升级 = 新结论：工具版本不同 → 键不同 → 允许重新写回。

    升级后的推理产出的是**另一条条目**（新键、新 item_id、状态从待医师确认
    起算），不是在已回写的条目上重推——那既做不到，状态机也不允许。
    """
    old_item = _item()
    new_item = _item("compare-delta-0.5.0")
    assert new_item.idempotency_key != old_item.idempotency_key
    assert new_item.item_id != old_item.item_id
    assert compute_idempotency_key(
        old_item.now_study_uid, old_item.now_series_uid, "compare-delta-0.5.0"
    ) == new_item.idempotency_key

    with DicomwebStub(stow_status=200) as stub:
        store = ItemStore(tmp_db)
        store.insert_item(old_item)
        store.insert_item(new_item)
        with _client(stub.base_url) as client:
            first = _run(store, IdempotentWriteback(store), client, old_item)
            again = _run(store, IdempotentWriteback(store), client, new_item)

        assert first.sent is True and again.sent is True
        assert len(stub.received) == 2  # 两次结论，两个键，两次出站
        assert store.count_writebacks() == 2
        assert store.get(old_item.item_id)["status"] == STATUS_WRITTEN_BACK
        assert store.get(new_item.item_id)["status"] == STATUS_WRITTEN_BACK
        store.close()


# ---------------------------------------------------------------------------
# 2. 409 判重 = 已写回，不重发
# ---------------------------------------------------------------------------


def test_duplicate_409_is_settled_and_never_resent(tmp_db) -> None:
    """对端判重是落定结果：第一次 409 之后同键再触发，一个字节都不发。"""
    item = _item()
    with DicomwebStub(stow_status=409) as stub:
        store = ItemStore(tmp_db)
        store.insert_item(item)
        lifecycle = ItemLifecycle(store)
        writeback = IdempotentWriteback(store, lifecycle=lifecycle)
        with _client(stub.base_url) as client:
            first = _run(store, writeback, client, item, confirmed_by="放射科医师A")
            second = _run(store, writeback, client, item, confirmed_by="放射科医师A")

        assert len(stub.received) == 1  # 判重也只发一次
        assert first.result_code == STOW_DUPLICATE
        assert first.sent is True
        assert first.idempotent_hit is True
        assert "409" in first.reason
        assert lifecycle.status_of(item.item_id) == STATUS_WRITTEN_BACK

        assert second.sent is False
        assert second.result_code == STOW_DUPLICATE
        assert second.http_status == 409
        assert second.idempotent_hit is True
        assert second.sop_instance_uid == item.now_sop_uid

        trail = store.list_transitions(item.item_id)
        assert [t["to_status"] for t in trail] == [STATUS_WRITTEN_BACK]
        assert "409" in trail[0]["reason"]
        store.close()


# ---------------------------------------------------------------------------
# 3. 401 / 403：显式失败、禁止重试、条目退回待确认
# ---------------------------------------------------------------------------


def test_auth_failure_returns_item_to_pending_and_forbids_retry(tmp_db) -> None:
    """401：只发一次，条目留在待确认，明确禁止重试。"""
    item = _item()
    with DicomwebStub(stow_status=401) as stub:
        store = ItemStore(tmp_db)
        store.insert_item(item)
        writeback = IdempotentWriteback(store)
        # 即便把重试上限调到 3，权限类失败也不得重发
        with _client(stub.base_url, max_attempts=3) as client:
            outcome = _run(store, writeback, client, item)

        assert len(stub.received) == 1
        assert outcome.sent is True
        assert outcome.http_status == 401
        assert outcome.retry_forbidden is True
        assert "禁止重试" in outcome.reason
        assert outcome.settled is False
        assert store.get(item.item_id)["status"] == STATUS_PENDING_CONFIRMATION
        # 原本就停在待确认，不产生空跃迁
        assert store.list_transitions(item.item_id) == []
        store.close()


def test_forbidden_is_also_single_shot_and_no_retry(tmp_db) -> None:
    """403 与 401 同纪律：权限不足不靠重发解决。"""
    item = _item()
    with DicomwebStub(stow_status=403) as stub:
        store = ItemStore(tmp_db)
        store.insert_item(item)
        with _client(stub.base_url, max_attempts=3) as client:
            outcome = _run(store, IdempotentWriteback(store), client, item)
        assert len(stub.received) == 1
        assert outcome.http_status == 403
        assert outcome.retry_forbidden is True
        assert store.get(item.item_id)["status"] == STATUS_PENDING_CONFIRMATION
        store.close()


def test_auth_failure_does_not_poison_a_later_successful_writeback(tmp_db) -> None:
    """凭据补齐后，同一幂等键必须还能写成功——一次 401 不把结论判死。

    台账按幂等键唯一，失败的那一行仍占着键。写成功时它必须被**升级**为落定事实：
    否则台账继续说「没写过」，下一次触发就会再发一遍 —— 而 SR 其实已经在 PACS 里了。
    """
    item = _item()
    store = ItemStore(tmp_db)
    store.insert_item(item)
    writeback = IdempotentWriteback(store)

    with DicomwebStub(stow_status=401) as denied:
        with _client(denied.base_url, max_attempts=3) as client:
            first = _run(store, writeback, client, item)
        assert len(denied.received) == 1
        assert first.retry_forbidden is True

    # 台账里有那一行失败记录，但它不算「已落定」
    row = store.find_writeback(item.idempotency_key)
    assert row is not None
    assert is_settled_writeback(row) is False

    # 管理员补好凭据位后重试（**由人发起**，不是自动重试）
    with DicomwebStub(stow_status=200) as allowed:
        with _client(allowed.base_url) as client:
            second = _run(store, writeback, client, item, confirmed_by="放射科医师A")
        assert len(allowed.received) == 1
        assert second.sent is True
        assert second.result_code == "已入账"
        assert store.get(item.item_id)["status"] == STATUS_WRITTEN_BACK

    # 同一个键仍只有一行，但那一行现在说的是落定事实：
    # 结果码已升级、出站次数累计、前一次失败的对端原文还在（排障要看它）
    assert store.count_writebacks() == 1
    row = store.find_writeback(item.idempotency_key)
    assert row["result_code"] == "已入账"
    assert row["outbound_attempts"] == 2  # 401 一次 + 成功一次
    assert "401" in row["peer_message"]
    assert "00081199" in row["peer_message"]  # 200 应答里的 00081199（Stored SOP Sequence）
    assert row["confirmed_by"] == "放射科医师A"

    # 升级后幂等拦截重新生效：再来一次，一个字节都不发
    with DicomwebStub(stow_status=200) as again_stub:
        with _client(again_stub.base_url) as client:
            replay = _run(store, writeback, client, item)
        assert len(again_stub.received) == 0
    assert replay.idempotent_hit is True
    assert replay.sent is False
    assert replay.result_code == "已入账"
    store.close()


def test_server_error_row_also_does_not_block_a_later_retry(tmp_db) -> None:
    """5xx 同理：有界重试用尽后条目落到推理失败，对端恢复后仍可写回。"""
    item = _item()
    store = ItemStore(tmp_db)
    store.insert_item(item)
    with DicomwebStub(stow_status=503) as broken:
        with _client(broken.base_url, max_attempts=2) as client:
            failed = _run(store, IdempotentWriteback(store), client, item)
        assert len(broken.received) == 2
        assert failed.retry_forbidden is False
        assert is_settled_writeback(store.find_writeback(item.idempotency_key)) is False
        assert store.get(item.item_id)["status"] == "推理失败"

    # 推理失败是终态，条目不再被任何路径推进；重新推理出一条**新条目**
    # （另一序列 → 新键）后，对端恢复即可写回
    retry_item = _item(series_suffix=".2")
    store.insert_item(retry_item)
    assert retry_item.idempotency_key != item.idempotency_key
    with DicomwebStub(stow_status=200) as healthy:
        with _client(healthy.base_url) as client:
            ok = _run(store, IdempotentWriteback(store), client, retry_item)
        assert len(healthy.received) == 1
        assert ok.sent is True
        assert store.get(retry_item.item_id)["status"] == STATUS_WRITTEN_BACK
    store.close()


# ---------------------------------------------------------------------------
# 4. 幂等键与回执的身份边界
# ---------------------------------------------------------------------------


def test_settled_result_codes_exclude_auth_and_failure_codes() -> None:
    """落定集合只收「确实写进去了」的结果码。"""
    assert "已入账" in SETTLED_RESULT_CODES
    assert "重复入库" in SETTLED_RESULT_CODES
    for code in ("凭据位不足", "无写权限", "报文被拒", "对端故障", "对端不可达"):
        assert code not in SETTLED_RESULT_CODES
    assert is_settled_writeback(None) is False


def test_replayed_receipt_carries_no_patient_identity(tmp_db) -> None:
    """幂等回放的是原回执全文，仍不得带出患者身份。"""
    item = _item()
    with DicomwebStub(stow_status=200) as stub:
        store = ItemStore(tmp_db)
        store.insert_item(item)
        with _client(stub.base_url) as client:
            _run(store, IdempotentWriteback(store), client, item)
            replay = _run(store, IdempotentWriteback(store), client, item)
        blob = " ".join(str(v) for v in replay.as_dict().values())
        for marker in ("PatientID", "patient_name", "EMPI-"):
            assert marker not in blob
        assert "幂等命中" in blob
        assert stub.received[0]["study_instance_uid"] == item.now_study_uid
        store.assert_no_patient_identity()
        store.close()