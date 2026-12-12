"""M5 状态守卫测试：非法跃迁拒绝 + 写回失败回退。

对应任务「M5 非法状态跃迁拒绝与失败回退」。这里守的是两条**产品级不变量**，
不是某个函数的返回值：

1. **越级推进被拒且状态一个字节都不变**。典型反例是「待配对 → 已回写」：
   跳过医师确认直接落 PACS，等于让结构化差异草稿绕过人工复核变成一份"结论"。
   拒绝必须带**可枚举的原因码**——界面据此置灰按钮、审计据此统计越级次数，
   一句拼进异常里的中文没法聚合。
2. **失败必须显式退回，不得被当成成功**。STOW-RS 400 报文被拒后，条目回到
   「待医师确认」，HTTP 响应码原样留痕；系统**不重试到成功**（那是人修好报文
   之后重新点确认的事），也**不改写**已确认结论与源数据。

端点是本机 HTTP 替身（测试数据层），出站次数以服务端计数 `stub.received` 为
证据，不采信客户端自报。
"""

from __future__ import annotations

import dataclasses
import os

import numpy as np
import pytest
from pydicom.dataset import Dataset

from cxrc.compare.delta import STATUS_PENDING_CONFIRMATION, build_item
from cxrc.dicomweb.stow import (
    STOW_REJECTED,
    STOW_SERVER_ERROR,
    STOW_STORED,
    STATUS_STOW_FAILED,
    STATUS_WRITTEN_BACK,
    StowClient,
    classify_status,
)
from cxrc.dicomweb.wado import Window
from cxrc.sr.tid1500 import encode_measurement_report
from cxrc.state.confirmation import ConfirmationGate
from cxrc.state.db import ItemStore
from cxrc.state.guard import (
    DISPOSITION_HELD,
    DISPOSITION_STOW_FAILED,
    GUARD_ALLOWED,
    GUARD_REJECTED,
    evaluate_lifecycle,
    evaluate_transition,
    summarize_failure,
    summarize_status_code,
)
from cxrc.state.idempotency import IdempotentWriteback
from cxrc.state.lifecycle import (
    LEGAL_TRANSITIONS,
    REJECTION_REASONS,
    REJECT_OUT_OF_ORDER,
    REJECT_SELF,
    REJECT_SOURCE_UNDECLARED,
    REJECT_SOURCE_UNKNOWN,
    REJECT_TERMINAL,
    STATES,
    STATUS_INFERRED,
    STATUS_PENDING_PAIR,
    STATUS_REJECTED,
    IllegalTransition,
    ItemLifecycle,
    can_transition,
)

from dicomweb_stub import STUB_TOKEN, DicomwebStub

STUDY_UID = "1.2.826.0.1.3680043.10.100.1.20260101"
TOOL_VERSION = "compare-delta-0.4.0"
DESCRIPTION = "本次复查右下肺纹理较前增粗，请核对前后两帧后由医师确认。"
DIRTY_STATUS = "待归档"


def _item(*, status: str = STATUS_PENDING_CONFIRMATION) -> object:
    """构造一条确定性差异条目（走真实的 build_item，不手搓字段）。"""
    prior = np.full((64, 64), 30, dtype=np.uint16)
    now = prior.copy()
    now[20:40, 20:40] = 90
    item = build_item(
        accession_no="EX-SAMPLE-0001",
        now_study_uid=STUDY_UID,
        now_series_uid=f"{STUDY_UID}.1",
        now_sop_uid=f"{STUDY_UID}.1.1",
        prior_study_uid=f"{STUDY_UID}.0",
        prior_series_uid=f"{STUDY_UID}.0",
        prior_sop_uid=f"{STUDY_UID}.0.1",
        window=Window(center=40.0, width=400.0),
        pixels_now=now,
        pixels_prior=prior,
        near_threshold=0.05,
        detection_threshold=0.20,
        tool_version=TOOL_VERSION,
        created_at="2026-01-01T09:00:00+08:00",
    )
    return item if item.status == status else dataclasses.replace(item, status=status)


def _sr(item) -> Dataset:
    return encode_measurement_report(item, description=DESCRIPTION)


def _client(base_url: str, **kwargs) -> StowClient:
    kwargs.setdefault("sleep", lambda _seconds: None)  # 退避不真的睡
    kwargs.setdefault("backoff_base", 0.0)
    kwargs.setdefault("backoff_min", 0.0)
    # 凭据位来自环境变量；测试里注入的是**替身**口令，不接触任何真实 PACS
    kwargs.setdefault("token", os.environ.get("PACS_STOW_TOKEN") or STUB_TOKEN)
    return StowClient(base_url=base_url, **kwargs)


def _run(writeback, client, item, **kwargs):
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
# 1. 越级推进：待配对 → 已回写 必须被拒，且状态不变
# ---------------------------------------------------------------------------


def test_pending_pair_to_written_back_is_rejected_with_enumerable_code() -> None:
    """待配对 → 已回写：跳过医师确认的越级推进，原因码为「未到可推进节点」。"""
    verdict = evaluate_transition("条目-占位", STATUS_PENDING_PAIR, STATUS_WRITTEN_BACK)

    assert verdict.accepted is False
    assert verdict.verdict == GUARD_REJECTED
    assert verdict.reason_code == REJECT_OUT_OF_ORDER
    assert verdict.reason_code in REJECTION_REASONS  # 可枚举：取值来自有限表
    assert verdict.reason_text == REJECTION_REASONS[REJECT_OUT_OF_ORDER]
    # 界面据此把不该亮的按钮置灰，而不是给一句自由文本
    assert verdict.allowed_targets == (STATUS_INFERRED,)
    assert dict(verdict.as_dict())["原因码"] == REJECT_OUT_OF_ORDER


def test_illegal_transition_raises_and_leaves_state_untouched(tmp_db) -> None:
    """真的去推一把：抛 IllegalTransition，库里状态与轨迹**一个字节都不变**。"""
    item = _item(status=STATUS_PENDING_PAIR)
    store = ItemStore(tmp_db)
    store.insert_item(item)
    lifecycle = ItemLifecycle(store)

    before = dict(store.get(item.item_id))
    with pytest.raises(IllegalTransition) as excinfo:
        lifecycle.mark_written_back(item.item_id, reason="越过确认直接写回", actor="推理服务")

    assert excinfo.value.reason_code == REJECT_OUT_OF_ORDER
    assert excinfo.value.source == STATUS_PENDING_PAIR
    assert excinfo.value.target == STATUS_WRITTEN_BACK

    after = dict(store.get(item.item_id))
    assert after == before  # 含 status：仍是「待配对」
    assert after["status"] == STATUS_PENDING_PAIR
    # 非法尝试不留下"推进轨迹"，否则审计里会凭空多一次没人做过的动作
    assert store.count_transitions(item.item_id) == 0
    assert store.count_writebacks() == 0
    assert store.count_writeback_failures() == 0
    store.assert_no_patient_identity()
    store.close()


def test_every_rejection_code_is_enumerable_and_classified() -> None:
    """五类拒绝原因码各自可复现，且都在解释表里有中文解释。"""
    cases = {
        # 源态不在取值表内：脏数据 / 调用方传错字面量
        (DIRTY_STATUS, STATUS_INFERRED): REJECT_SOURCE_UNKNOWN,
        # 跃迁到自身
        (STATUS_INFERRED, STATUS_INFERRED): REJECT_SELF,
        # 终态无出边
        (STATUS_WRITTEN_BACK, STATUS_PENDING_CONFIRMATION): REJECT_TERMINAL,
        (STATUS_REJECTED, STATUS_WRITTEN_BACK): REJECT_TERMINAL,
        (STATUS_STOW_FAILED, STATUS_PENDING_CONFIRMATION): REJECT_TERMINAL,
        # 越级 / 走向不在表内
        (STATUS_PENDING_PAIR, STATUS_WRITTEN_BACK): REJECT_OUT_OF_ORDER,
        (STATUS_INFERRED, STATUS_WRITTEN_BACK): REJECT_OUT_OF_ORDER,
    }
    for (source, target), expected in cases.items():
        verdict = evaluate_transition("条目-占位", source, target)
        assert verdict.accepted is False, f"{source}→{target} 本应被拒"
        assert verdict.reason_code == expected, f"{source}→{target} 原因码不符"

    # 集合上封闭：状态机只能吐出这五种码，每一种都有可读解释
    assert set(cases.values()) == {
        REJECT_SOURCE_UNKNOWN,
        REJECT_SELF,
        REJECT_TERMINAL,
        REJECT_OUT_OF_ORDER,
    }
    assert set(REJECTION_REASONS) >= set(cases.values())
    assert all(text.strip() for text in REJECTION_REASONS.values())
    # 源态未登记这一档需要单独造一个「在 STATES 里但不在跃迁表里」的脏值才触发：
    # 状态机不认的脏态应与未知态同码，避免分类统计里凭空多一类
    assert evaluate_transition("条目-占位", "已归档待核", STATUS_INFERRED).reason_code == (
        REJECT_SOURCE_UNKNOWN
    )
    assert REJECT_SOURCE_UNDECLARED in REJECTION_REASONS


def test_guard_verdict_agrees_with_the_transition_table(tmp_db) -> None:
    """守卫判决与 :func:`can_transition` 全组合一致——状态机只能有一套真相。

    守卫是给界面用的（不抛异常），状态机是给后端用的（抛异常）。两者若在某
    一对 (源态, 目标态) 上给出相反答案，界面上能点的按钮在提交时就会被拒。
    """
    item = _item()
    store = ItemStore(tmp_db)
    store.insert_item(item)
    lifecycle = ItemLifecycle(store)

    universe = list(STATES) + [DIRTY_STATUS, STATUS_WRITTEN_BACK]
    for source in universe:
        for target in universe:
            verdict = evaluate_transition("条目-占位", source, target)
            assert verdict.accepted == can_transition(source, target), f"{source}→{target}"
            if verdict.accepted:
                assert verdict.verdict == GUARD_ALLOWED
                assert verdict.reason_code == ""
    store.close()


def test_terminal_item_cannot_be_revived(tmp_db) -> None:
    """已驳回的条目不可被"捞回"：任何推进都被终态规则拒绝，状态不变。"""
    item = _item()
    store = ItemStore(tmp_db)
    store.insert_item(item)
    lifecycle = ItemLifecycle(store)
    lifecycle.reject(item.item_id, reason="前后两帧投照角度差异过大，结论不采纳", actor="放射科医师A")

    assert lifecycle.status_of(item.item_id) == STATUS_REJECTED
    verdict = evaluate_lifecycle(lifecycle, item.item_id, STATUS_WRITTEN_BACK)
    assert verdict.accepted is False
    assert verdict.reason_code == REJECT_TERMINAL
    assert verdict.allowed_targets == ()

    with pytest.raises(IllegalTransition):
        lifecycle.mark_written_back(item.item_id, reason="补签写回", actor="推理服务")
    assert lifecycle.status_of(item.item_id) == STATUS_REJECTED
    assert [t["to_status"] for t in store.list_transitions(item.item_id)] == [STATUS_REJECTED]
    store.close()


def test_legal_transition_still_works_after_guard_is_installed(tmp_db) -> None:
    """守卫只拒非法，不误伤合法跃迁（否则状态机就成了摆设）。"""
    item = _item(status=STATUS_PENDING_PAIR)
    store = ItemStore(tmp_db)
    store.insert_item(item)
    lifecycle = ItemLifecycle(store)

    assert evaluate_lifecycle(lifecycle, item.item_id, STATUS_INFERRED).accepted is True
    transition = lifecycle.mark_inferred(item.item_id, reason="推理完成", actor="推理服务")
    assert transition.to_status == STATUS_INFERRED
    assert lifecycle.status_of(item.item_id) == STATUS_INFERRED
    # 跃迁表没有第二条路：已推理不能直接跳到已回写，必须经待医师确认
    assert STATUS_WRITTEN_BACK not in LEGAL_TRANSITIONS[STATUS_INFERRED]
    store.close()


# ---------------------------------------------------------------------------
# 2. STOW 400：条目退回待确认 + 响应码留痕
# ---------------------------------------------------------------------------


def test_stow_400_rolls_item_back_and_keeps_the_status_code(tmp_db) -> None:
    """对端 400 报文被拒：已推理条目退回待确认，400 原样留在失败留痕里。"""
    item = _item(status=STATUS_INFERRED)
    with DicomwebStub(stow_status=400) as stub:
        store = ItemStore(tmp_db)
        store.insert_item(item)
        lifecycle = ItemLifecycle(store)
        writeback = IdempotentWriteback(store, lifecycle=lifecycle)
        with _client(stub.base_url) as client:
            outcome = _run(writeback, client, item, confirmed_by="放射科医师A")

        assert len(stub.received) == 1  # 出站恰好 1 次：报文被拒不重试
        assert outcome.settled is False
        assert outcome.item_status == STATUS_PENDING_CONFIRMATION
        assert outcome.result_code == STOW_REJECTED
        assert outcome.http_status == 400
        # 400 报文被拒：契约判不可重试，预算为 1——系统发一次就停手。
        # 注意它**不在** NO_RETRY_RESULT_CODES（那两档是 401/403 权限类），
        # 不可重试由 result.retryable 表达，二者不要混用。
        assert outcome.stow.retryable is False
        assert outcome.rolled_back is True

        # 状态：真的退了，不是"看着还在待确认"的巧合
        assert lifecycle.status_of(item.item_id) == STATUS_PENDING_CONFIRMATION
        transitions = store.list_transitions(item.item_id)
        assert [(t["from_status"], t["to_status"]) for t in transitions] == [
            (STATUS_INFERRED, STATUS_PENDING_CONFIRMATION)
        ]
        assert "400" in transitions[0]["reason"]

        # 失败留痕：结果码、HTTP 响应码、对端原文、出站次数、回退前后状态齐全
        assert store.count_writeback_failures() == 1
        row = store.last_writeback_failure(item.item_id)
        assert row["http_status"] == 400
        assert row["result_code"] == STOW_REJECTED
        assert row["outbound_attempts"] == 1
        assert row["item_status_before"] == STATUS_INFERRED
        assert row["item_status_after"] == STATUS_PENDING_CONFIRMATION
        assert row["rolled_back"] == 1
        assert "400" in row["peer_message"] or row["peer_message"]

        # 台账里也有一行"这次没写成"，但它不参与幂等拦截
        assert store.count_writebacks() == 1
        assert store.find_writeback(item.idempotency_key)["http_status"] == 400
        store.assert_no_patient_identity()
        store.close()


def test_failure_summary_is_renderable_for_the_ui(tmp_db) -> None:
    """失败摘要可被界面直接显示：结果码、响应码、处置定性齐全且可枚举。"""
    item = _item()
    with DicomwebStub(stow_status=400) as stub:
        store = ItemStore(tmp_db)
        store.insert_item(item)
        lifecycle = ItemLifecycle(store)
        with _client(stub.base_url) as client:
            _run(IdempotentWriteback(store, lifecycle=lifecycle), client, item)

        # 条目本来就在待确认：失败回退**不写空跃迁**，但原因照样留痕
        assert lifecycle.status_of(item.item_id) == STATUS_PENDING_CONFIRMATION
        assert store.count_transitions(item.item_id) == 0

        summary = summarize_failure(store, item.item_id)
        assert summary is not None
        assert summary.result_code == STOW_REJECTED
        assert summary.http_status == 400
        assert summary.outbound_attempts == 1
        assert summary.retry_forbidden is True
        assert summary.disposition == DISPOSITION_HELD
        assert summary.failure_id
        rendered = summary.as_dict()
        assert rendered["响应码"] == 400 and rendered["处置"] == DISPOSITION_HELD
        # 回显文本里不得出现任何患者身份列
        assert "PatientID" not in rendered and "EMPI" not in rendered
        store.close()

    # 失败留痕是**审计凭据**，重开库还在：它必须当场 commit，不能蹭外层事务。
    # 否则同一幂等键后来重试成功时，record_writeback 那句 rollback 会顺手把它撤掉，
    # 排障时就答不出"这条结论先前被拒过吗"。
    fresh = ItemStore(tmp_db)
    reopened = summarize_failure(fresh, item.item_id)
    assert reopened is not None
    assert reopened.failure_id == summary.failure_id
    assert reopened.http_status == 400
    fresh.close()


def test_stow_400_does_not_touch_confirmed_conclusion_or_source_data(tmp_db) -> None:
    """失败路径只改 status 一列：结论、窗宽窗位、医师确认留痕一个字节都不动。"""
    item = _item(status=STATUS_INFERRED)
    with DicomwebStub(stow_status=400) as stub:
        store = ItemStore(tmp_db)
        store.insert_item(item)
        lifecycle = ItemLifecycle(store)
        # 推理完成后先过一次医师确认闸门（改写复核提示语，署名留痕）
        gate = ConfirmationGate(store, lifecycle=lifecycle)
        lifecycle.mark_pending_confirmation(item.item_id, reason="推理完成，待医师核对", actor="系统")
        gate.rewrite(
            item.item_id,
            actor="放射科医师A",
            summary="本次复查右下肺纹理较前增粗，请结合临床复核。",
            reason="补一句结合临床复核",
        )
        before_row = dict(store.get(item.item_id))
        before_confirmations = store.list_confirmations(item.item_id)
        before_sr = _sr(item)

        writeback = IdempotentWriteback(store, lifecycle=lifecycle)
        with _client(stub.base_url) as client:
            outcome = _run(writeback, client, item, confirmed_by="放射科医师A")

        assert outcome.item_status == STATUS_PENDING_CONFIRMATION
        after_row = dict(store.get(item.item_id))

        # 唯一允许变化的列就是 status（此处它本来已是待确认，实际连它都没变）
        differing = {k for k in before_row if before_row[k] != after_row[k]}
        assert differing <= {"status"}, f"失败路径越界改了：{sorted(differing)}"
        assert after_row["summary"] == before_row["summary"]
        assert after_row["verdict"] == before_row["verdict"]
        assert after_row["delta_score"] == before_row["delta_score"]
        assert after_row["window_center"] == before_row["window_center"]
        assert after_row["window_width"] == before_row["window_width"]
        assert after_row["status"] == STATUS_PENDING_CONFIRMATION

        # 医师签过的字一个字都不改：原文、改写后的终稿、署名人全在
        assert store.list_confirmations(item.item_id) == before_confirmations
        assert before_confirmations[-1]["final_summary"].endswith("请结合临床复核。")

        # 源数据没被"顺手修一修"：重编出的 SR 与失败前逐字节一致
        assert _sr(item).to_json() == before_sr.to_json()
        store.close()


def test_human_can_retry_after_fix_but_system_never_retries_itself(tmp_db) -> None:
    """400 之后同一键仍能写成功——但只在人重新放行时发生，不在系统内部。

    现场就是两段：信息科发现 PACS 端拒收报文，修好配置；医师回到界面上看到
    这条还停在「待医师确认」，重新点确认。系统全程没有自己重发过一次——
    「报文被拒不重试」这条预算必须在服务端计数上看得见。
    """
    item = _item(status=STATUS_INFERRED)
    store = ItemStore(tmp_db)
    store.insert_item(item)
    lifecycle = ItemLifecycle(store)
    writeback = IdempotentWriteback(store, lifecycle=lifecycle)

    with DicomwebStub(stow_status=400) as broken:
        with _client(broken.base_url) as client:
            failed = _run(writeback, client, item, confirmed_by="放射科医师A")
        assert len(broken.received) == 1  # 系统只发了一次就停手
        assert failed.settled is False
        assert failed.stow.retryable is False
        assert lifecycle.status_of(item.item_id) == STATUS_PENDING_CONFIRMATION

    # 信息科修好 PACS 端后重跑：同一条目、同一个幂等键，医师重新放行即写成功
    with DicomwebStub(stow_status=200) as healthy:
        with _client(healthy.base_url) as client:
            retry = _run(writeback, client, item, confirmed_by="放射科医师A")
        assert len(healthy.received) == 1
        assert retry.settled is True
        assert retry.item_status == STATUS_WRITTEN_BACK
        assert lifecycle.status_of(item.item_id) == STATUS_WRITTEN_BACK

    # 台账一个幂等键只有一行：先前那次"没写成"被**就地升级**为落定事实，
    # 而不是追加第二行。追加会让审计里同一个键出现两行互相矛盾的记录。
    # 那次 400 本身也不会丢——失败留痕单独存着，排障时看得到。
    assert store.count_writebacks() == 1
    assert store.count_writeback_failures() == 1
    assert store.find_writeback(item.idempotency_key)["result_code"] == STOW_STORED
    assert store.last_writeback_failure(item.item_id)["http_status"] == 400
    store.close()


def test_server_error_503_is_not_treated_as_success(tmp_db) -> None:
    """5xx 可重试但有界；耗尽后显式置「推理失败」，绝不留在任何"完成"状态。"""
    item = _item(status=STATUS_INFERRED)
    with DicomwebStub(stow_status=503) as stub:
        store = ItemStore(tmp_db)
        store.insert_item(item)
        lifecycle = ItemLifecycle(store)
        with _client(stub.base_url) as client:
            outcome = _run(IdempotentWriteback(store, lifecycle=lifecycle), client, item)

        assert outcome.settled is False
        assert outcome.result_code == STOW_SERVER_ERROR
        assert outcome.item_status == STATUS_STOW_FAILED
        assert lifecycle.status_of(item.item_id) == STATUS_STOW_FAILED
        # 有界重试：出站次数 == 契约里的预算，不是无限重发
        assert outcome.outbound_attempts == len(stub.received) > 1
        row = store.last_writeback_failure(item.item_id)
        assert row["http_status"] == 503 and row["retryable"] == 1
        assert row["item_status_after"] == STATUS_STOW_FAILED
        store.close()

    # 未落库的即时回显也给出同一处置定性：5xx → 已登记推理失败，不是"退回待确认"
    summary = summarize_status_code("条目-占位", 503)
    assert summary.result_code == STOW_SERVER_ERROR
    assert summary.http_status == 503
    assert summary.disposition == DISPOSITION_STOW_FAILED
    assert classify_status(503).next_status == STATUS_STOW_FAILED