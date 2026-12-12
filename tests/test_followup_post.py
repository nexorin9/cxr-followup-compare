"""M8 随访文档写回（第二真实写回面）的验收测试。

四条纪律各对应一组用例，都以**对端真的数过请求**为准：

1. **2xx 入账回执**——文档被受理后，每个条目在 ``writeback_ledger`` 留一行，
   行键带 ``随访文档/`` 前缀，与 SR 写回面互不覆盖。
2. **4xx 显式报错、零重试**——401/403/400 各出站恰好一次，结果带结果码与
   响应码，条目留在「待医师确认」，绝不静默吞掉。
3. **5xx 退避后仍显式报错**——重试预算用尽即返回失败，出站次数等于预算。
4. **报文不含身份、不含诊断性措辞**——扫描**对端实际收到的字节**，
   而不是客户端自报的字段。

替身是本地真 socket 的 HTTP 服务（``tests/emr_followup_stub.py``），
真实部署的端点来自环境变量 ``EMR_FOLLOWUP_DOC_BASE_URL``。
"""

from __future__ import annotations

import re

import httpx
import pytest

from cxrc.compare.delta import VERDICT_CLEAR, VERDICT_INDETERMINATE
from cxrc.dicomweb.stow import (
    STATUS_STOW_FAILED,
    STATUS_WRITTEN_BACK,
    STOW_AUTH_FAILED,
    STOW_REJECTED,
    STOW_SERVER_ERROR,
    STOW_STORED,
    contract_for,
)
from cxrc.sr.guardrails import SAFE_FALLBACK_TEXT
from cxrc.state.db import ItemStore
from cxrc.state.lifecycle import STATUS_PENDING_CONFIRMATION
from cxrc.writeback.followup import (
    FOLLOWUP_RECEIPT_PREFIX,
    FOLLOWUP_UNREACHABLE,
    FollowupDocClient,
    followup_contract,
    list_followup_receipts,
    prefixed,
    receipt_from_followup_result,
    record_followup_receipt,
)
from cxrc.writeback.payload import (
    FollowupDocRequest,
    FollowupEntry,
    FollowupIdentityLeak,
    PacsWritebackRef,
    assert_body_has_no_identity,
    build_request,
    entry_from_difference,
    evidence_frames_from_uids,
)
from emr_followup_stub import STUB_TOKEN, EmrFollowupStub

#: 报文里禁止出现的身份记号（与工具调用留痕同一口径）
IDENTITY = re.compile(r"patient_?id|patientname|patient_name|empi", re.IGNORECASE)

NOW_STUDY = "1.2.840.10008.5.1.4.1.1.2.101"
NOW_SERIES = "1.2.840.10008.5.1.4.1.1.2.101.1"
NOW_SOP = "1.2.840.10008.5.1.4.1.1.2.101.1.1"
PRIOR_STUDY = "1.2.840.10008.5.1.4.1.1.2.77"
PRIOR_SOP = "1.2.840.10008.5.1.4.1.1.2.77.1.1"


def _entry(item_id: str = "itm-001", description: str = "右下肺纹理较前增粗，建议人工复核。") -> FollowupEntry:
    return FollowupEntry(
        item_id=item_id,
        verdict=VERDICT_CLEAR,
        description=description,
        delta_score=0.42,
        changed_pixel_ratio=0.081,
        now_study_uid=NOW_STUDY,
        now_sop_uid=NOW_SOP,
        prior_study_uid=PRIOR_STUDY,
        prior_sop_uid=PRIOR_SOP,
    )


def _request(entries=None, *, key: str = "followup-idem-0001") -> FollowupDocRequest:
    return build_request(
        idempotency_key=key,
        study_instance_uid=NOW_STUDY,
        entries=entries if entries is not None else [_entry()],
        evidence_frames=evidence_frames_from_uids(
            [NOW_SOP, PRIOR_SOP], view_position="PA", study_date="2026-10-01"
        ),
        pacs_writebacks=[PacsWritebackRef(sop_instance_uid="1.2.3.4.5", result_code=STOW_STORED)],
        accession_no="<EXAMPLE_ACCESSION>",
        study_date="2026-10-01",
        confirmed_by="放射科医师 A",
        confirmed_at="2026-10-02T09:15:00+08:00",
    )


def _client(base_url: str, **kwargs) -> FollowupDocClient:
    kwargs.setdefault("sleep", lambda _s: None)
    return FollowupDocClient(base_url, STUB_TOKEN, **kwargs)


# ---------------------------------------------------------------------------
# 报文规范
# ---------------------------------------------------------------------------


def test_payload_carries_idempotency_entries_and_evidence_frames():
    body = _request().to_body()
    assert body["idempotency_key"] == "followup-idem-0001"
    assert body["confirmed_by"] == "放射科医师 A"
    assert body["confirmed_at"].startswith("2026-10-02")
    assert [e["item_id"] for e in body["entries"]] == ["itm-001"]
    assert body["entries"][0]["verdict"] == VERDICT_CLEAR
    # 依据帧引用：医师据此点回原图核
    assert [f["sop_instance_uid"] for f in body["evidence_frames"]] == [NOW_SOP, PRIOR_SOP]
    assert body["evidence_frames"][0]["view_position"] == "PA"
    # 第二写回面的追溯点
    assert body["pacs_writebacks"][0]["result_code"] == STOW_STORED


def test_identity_leak_blocked_before_outbound():
    """含 PatientID 的条目在**出站前**就拦下，对端一个字节都收不到。"""
    with pytest.raises(FollowupIdentityLeak):
        build_request(
            idempotency_key="k-identity",
            study_instance_uid=NOW_STUDY,
            entries=[_entry(description="对比结果 patient_id=P000123 已同步。")],
        )
    # 直接调扫描函数同样拦得住（EMPI 记号走的是另一条正则）
    with pytest.raises(FollowupIdentityLeak):
        assert_body_has_no_identity({"note": "EMPI-000123"})


def test_diagnostic_wording_replaced_by_safe_fallback():
    """诊断性措辞在构造阶段被护栏拦下，出站的是兜底文案而不是原句。"""
    request = _request(
        [_entry(description="明确诊断为右下肺感染，建议立即抗感染治疗。")]
    )
    entry = request.entries[0]
    assert entry.guarded is True
    assert entry.verdict == VERDICT_INDETERMINATE
    assert entry.description == SAFE_FALLBACK_TEXT
    assert "诊断" not in entry.description


def test_clean_wording_passes_through_unchanged():
    entry = _request().entries[0]
    assert entry.guarded is False
    assert entry.verdict == VERDICT_CLEAR
    assert "建议人工复核" in entry.description


# ---------------------------------------------------------------------------
# 2xx：入账回执
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", [200, 201, 202])
def test_success_receipt_landed_in_ledger(tmp_path, status):
    with EmrFollowupStub(status=status) as stub:
        client = _client(stub.base_url)
        try:
            result = client.post_document(_request())
        finally:
            client.close()

    assert result.accepted is True
    assert result.next_status == STATUS_WRITTEN_BACK
    assert result.http_status == status
    assert result.attempts == 1
    assert result.result_code == f"{FOLLOWUP_RECEIPT_PREFIX}文档已写入"
    # 出站次数由对端计数，不是客户端自报
    assert len(stub.received) == 1
    assert stub.received[0]["headers"]["Idempotency-Key"] == "followup-idem-0001"
    assert stub.received[0]["headers"]["Authorization"] == f"Bearer {STUB_TOKEN}"

    store = ItemStore(tmp_path / "ledger.db")
    rows = [
        receipt_from_followup_result(
            result, item_id="itm-001", study_instance_uid=NOW_STUDY, sop_instance_uid="1.2.3.4.5"
        )
    ]
    assert record_followup_receipt(store, rows) == [True]

    receipts = list_followup_receipts(store, item_id="itm-001")
    assert len(receipts) == 1
    assert receipts[0]["结果码"] == f"{FOLLOWUP_RECEIPT_PREFIX}文档已写入"
    assert receipts[0]["响应码"] == status
    assert receipts[0]["条目状态"] == STATUS_WRITTEN_BACK
    assert receipts[0]["可重试"] is False
    assert receipts[0]["幂等键"].startswith(FOLLOWUP_RECEIPT_PREFIX)
    assert "已写入" in receipts[0]["交班说明"]


def test_multi_entry_document_lands_one_row_per_item(tmp_path):
    """一份文档含多条条目 → 台账每条一行，重发不新增行。"""
    request = _request([_entry("itm-001"), _entry("itm-002")])
    with EmrFollowupStub(status=200) as stub:
        client = _client(stub.base_url)
        try:
            result = client.post_document(request)
            again = client.post_document(request)
        finally:
            client.close()
    assert result.accepted and again.accepted

    store = ItemStore(tmp_path / "ledger.db")
    rows = [
        receipt_from_followup_result(
            result, item_id=item_id, study_instance_uid=NOW_STUDY, sop_instance_uid=""
        )
        for item_id in ("itm-001", "itm-002")
    ]
    assert record_followup_receipt(store, rows) == [True, True]
    # 重发同一份文档：幂等键已落定，原记录绝不覆盖，台账不膨胀
    assert record_followup_receipt(store, rows) == [False, False]
    assert store.count_writebacks() == 2


# ---------------------------------------------------------------------------
# 4xx：显式报错、零重试
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "status, base_code, next_status",
    [
        (400, STOW_REJECTED, STATUS_PENDING_CONFIRMATION),
        (401, STOW_AUTH_FAILED, STATUS_PENDING_CONFIRMATION),
        (403, "无写权限", STATUS_PENDING_CONFIRMATION),
        (422, STOW_REJECTED, STATUS_PENDING_CONFIRMATION),
    ],
)
def test_client_error_is_explicit_and_never_retried(tmp_path, status, base_code, next_status):
    sleeps: list[float] = []
    with EmrFollowupStub(status=status) as stub:
        client = _client(stub.base_url, max_attempts=3, sleep=sleeps.append)
        try:
            result = client.post_document(_request())
        finally:
            client.close()

    assert result.accepted is False
    assert result.failed is True
    assert result.http_status == status
    assert result.result_code == prefixed(base_code)
    assert result.next_status == next_status
    assert result.retryable is False
    assert result.detail, "4xx 必须带对端原文，不能静默吞掉"
    # 关键断言：**恰好一次出站**，退避一次都没发生
    assert len(stub.received) == 1
    assert result.attempts == 1
    assert sleeps == []

    # 失败不入账回执——台账里出现的每一行都代表对端确实收到了
    store = ItemStore(tmp_path / "ledger.db")
    record_followup_receipt(
        store,
        [receipt_from_followup_result(result, item_id="itm-001", study_instance_uid=NOW_STUDY)],
    )
    assert store.count_writebacks() == 0


def test_401_wrong_token_is_reported_not_retried(tmp_path):
    """凭据位不对（真实环境里最常见的失败）只试一次，并把对端原文带回来。"""
    with EmrFollowupStub(status=200) as stub:
        client = FollowupDocClient(stub.base_url, "wrong-token", sleep=lambda _s: None)
        try:
            result = client.post_document(_request())
        finally:
            client.close()
    assert result.http_status == 401
    assert result.result_code == prefixed(STOW_AUTH_FAILED)
    assert "凭据" in result.detail
    assert len(stub.received) == 1


# ---------------------------------------------------------------------------
# 5xx：退避重发后仍显式报错
# ---------------------------------------------------------------------------


def test_server_error_retries_with_budget_then_reports_explicitly():
    sleeps: list[float] = []
    with EmrFollowupStub(status=503, reject_message="随访文档服务内部错误，请稍后重试") as stub:
        client = _client(stub.base_url, max_attempts=3, sleep=sleeps.append)
        try:
            result = client.post_document(_request())
        finally:
            client.close()

    assert result.accepted is False
    assert result.http_status == 503
    assert result.result_code == prefixed(STOW_SERVER_ERROR)
    assert result.next_status == STATUS_STOW_FAILED
    assert result.retryable is True, "对端故障仍可人工重发，只是本轮不自动补"
    assert result.attempts == 3
    assert len(stub.received) == 3, "出站次数由对端计数"
    # 指数退避 base*2^n 并夹进 [4,10]；前两档都被下限 4.0 托住，故前两次等长
    assert sleeps == [4.0, 4.0], f"退避序列应来自指数公式，实际 {sleeps}"


def test_server_error_recovers_midway():
    """第一次 503、第二次 200：重试是有效的，不是白打对端。"""
    with EmrFollowupStub(status=503) as stub:
        client = _client(stub.base_url, sleep=lambda _s: None)
        try:
            first = client.post_document(_request())
            assert first.accepted is False
            stub.status = 200
            second = client.post_document(_request())
        finally:
            client.close()
    assert second.accepted is True
    assert len(stub.received) == 4


# ---------------------------------------------------------------------------
# 与 STOW 共用同一张响应契约
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", [400, 401, 403, 404, 409, 500, 502, 503])
def test_triage_semantics_match_stow_contract(status):
    """分流与 STOW 走同一张表：去向与可否重发逐项相等，只有结果码多了写入面前缀。"""
    stow = contract_for(status)
    followup = followup_contract(status)
    assert followup.next_status == stow.next_status
    assert followup.retryable == stow.retryable
    assert followup.result_code == prefixed(stow.result_code)


def test_unreachable_is_explicit_not_silent():
    """端点根本不通时返回带结果码的失败，不抛异常也不假装成功。"""
    # trust_env=False：这台机器的 Windows 系统代理会让 httpx 把请求转给代理，
    # 代理回 5xx 就变成了「对端故障」，测的就不是「连不上」这条路径了。
    transport_client = httpx.Client(trust_env=False)
    client = FollowupDocClient(
        "http://127.0.0.1:1", STUB_TOKEN, max_attempts=2, sleep=lambda _s: None, client=transport_client
    )
    try:
        result = client.post_document(_request())
    finally:
        client.close()
        transport_client.close()
    assert result.accepted is False
    assert result.result_code == FOLLOWUP_UNREACHABLE
    assert result.http_status is None
    assert result.next_status == STATUS_STOW_FAILED
    assert result.attempts == 2


# ---------------------------------------------------------------------------
# 报文扫描：对端收到的字节里没有身份
# ---------------------------------------------------------------------------


def test_received_payload_contains_no_patient_identity():
    with EmrFollowupStub(status=200) as stub:
        client = _client(stub.base_url)
        try:
            client.post_document(_request([_entry("itm-001"), _entry("itm-002")]))
        finally:
            client.close()

    raw = stub.received[0]["raw"]
    assert raw, "对端必须真的收到报文"
    assert IDENTITY.search(raw) is None, f"报文里出现身份记号：{raw}"
    assert re.search(r"EMPI-\d{3,}", raw) is None
    # 断言的另一半：确实写了东西进去，不能靠空报文蒙混过关
    assert '"idempotency_key"' in raw
    assert '"evidence_frames"' in raw
    assert '"confirmed_by"' in raw


def test_entry_from_difference_keeps_only_clinical_summary_fields():
    from cxrc.compare.delta import DifferenceItem

    item = DifferenceItem(
        item_id="itm-009",
        idempotency_key="cmp-0009",
        accession_no="<EXAMPLE_ACCESSION>",
        now_study_uid=NOW_STUDY,
        now_series_uid=NOW_SERIES,
        now_sop_uid=NOW_SOP,
        prior_study_uid=PRIOR_STUDY,
        prior_series_uid="1.2.840.10008.5.1.4.1.1.2.77.1",
        prior_sop_uid=PRIOR_SOP,
        window_center=40.0,
        window_width=400.0,
        changed_pixel_ratio=0.081,
        delta_score=0.42,
        verdict=VERDICT_CLEAR,
        summary="右下肺纹理较前增粗，建议人工复核。",
        status=STATUS_PENDING_CONFIRMATION,
        created_at="2026-10-02T09:10:00+08:00",
    )
    entry = entry_from_difference(item)
    assert entry.item_id == "itm-009"
    assert entry.delta_score == 0.42
    wire = entry.as_wire()
    # 窗口参数等纯计算中间量不进病历
    assert "window_center" not in wire
    assert "window_width" not in wire
    assert wire["now_sop_uid"] == NOW_SOP