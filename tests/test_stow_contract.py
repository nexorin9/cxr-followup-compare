"""STOW-RS 写回契约测试。

覆盖 M4 的两件事：
1. multipart/related 组包与字段规范（路径 UID、SOP Class、ContentDate、字符集）；
2. 七类响应（200/202/400/409/401/403/5xx）各自的结果码、**出站调用次数**与
   **条目状态迁移**。出站次数由服务端（`tests/dicomweb_stub.py`）记录，
   不是客户端自报；401/403 必须恰好 1 次且不重试到成功。

端点是本机 HTTP 替身（测试数据层）；产品代码走的是与真实 PACS 完全
相同的出站路径、请求头与报文体。
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from pydicom import dcmread
from pydicom.dataset import Dataset
from pydicom.filebase import DicomBytesIO

from cxrc.compare.delta import STATUS_PENDING_CONFIRMATION, build_item
from cxrc.dicomweb.stow import (
    RESPONSE_CONTRACT,
    STATUS_STOW_FAILED,
    STATUS_WRITTEN_BACK,
    STOW_ACCEPTED,
    STOW_AUTH_FAILED,
    STOW_DUPLICATE,
    STOW_FORBIDDEN,
    STOW_REJECTED,
    STOW_SERVER_ERROR,
    STOW_STORED,
    StowClient,
    build_multipart_related,
    build_stow_request,
    classify_status,
    contract_for,
    make_boundary,
    validate_instance,
)
from cxrc.dicomweb.errors import DicomwebBadRequest
from cxrc.dicomweb.receipt import (
    ReceiptIdentityLeak,
    contract_action,
    list_receipts,
    receipt_from_result,
    record_receipt,
)
from cxrc.dicomweb.wado import Window
from cxrc.sr.tid1500 import SR_SOP_CLASS_UID, encode_measurement_report
from cxrc.state.db import FORBIDDEN_COLUMNS, ItemStore

from dicomweb_stub import STUB_TOKEN, DicomwebStub

STUDY_UID = "1.2.826.0.1.3680043.10.100.1.20260101"
DESCRIPTION = "本次复查右下肺纹理较前增粗，请核对前后两帧后由医师确认。"

#: 契约表每个 key 对应的探测状态码。server_error 单独取 503（其余 5xx 同类）。
_PROBE_STATUS = {
    "stored": 200,
    "accepted": 202,
    "rejected": 400,
    "duplicate": 409,
    "auth_failed": 401,
    "forbidden": 403,
}


def _item() -> object:
    """构造一条确定性差异条目（走真实的 build_item，不手搓字段）。"""
    prior = np.full((64, 64), 30, dtype=np.uint16)
    now = prior.copy()
    now[20:40, 20:40] = 90
    return build_item(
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
        created_at="2026-01-01T09:00:00+08:00",
    )


def _sr() -> Dataset:
    return encode_measurement_report(_item(), description=DESCRIPTION)


def _client(base_url: str, **kwargs) -> StowClient:
    kwargs.setdefault("sleep", lambda _seconds: None)  # 退避不真的睡
    kwargs.setdefault("backoff_base", 0.0)
    kwargs.setdefault("backoff_min", 0.0)
    kwargs.setdefault("backoff_max", 0.0)
    return StowClient(base_url, STUB_TOKEN, **kwargs)


def _read_sent_sr(body: bytes) -> Dataset:
    """把替身收到的 multipart 报文体解回 SR 实例——验证「真的打出了合规字节」。"""
    payload = body.split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n--", 1)[0]
    return dcmread(DicomBytesIO(payload))


# ---------------------------------------------------------------------------
# 组包与字段规范
# ---------------------------------------------------------------------------


def test_multipart_body_carries_part_headers_and_sop_class() -> None:
    sr = _sr()
    boundary = make_boundary(STUDY_UID, [str(sr.SOPInstanceUID)])
    body, content_type = build_multipart_related([sr], boundary=boundary)

    assert content_type == (
        'multipart/related; type="application/dicom"; boundary=' + boundary
    )
    assert body.startswith(f"--{boundary}\r\n".encode("ascii"))
    assert body.endswith(f"--{boundary}--\r\n".encode("ascii"))
    assert b"Content-Type: application/dicom\r\n" in body

    # 分段里确实是可读回、字段合规的 Comprehensive SR
    payload = body.split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n--", 1)[0]
    # Content-Length 声明的就是这一段 DICOM 字节数（PS3.18 §10.5）
    declared = int(body.split(b"Content-Length: ")[1].split(b"\r\n")[0])
    assert declared == len(payload)

    ds = _read_sent_sr(body)
    assert str(ds.SOPClassUID) == SR_SOP_CLASS_UID
    assert str(ds.StudyInstanceUID) == STUDY_UID
    assert str(ds.ContentDate)


def test_boundary_is_deterministic_and_carries_no_identity() -> None:
    sr = _sr()
    first = make_boundary(STUDY_UID, [str(sr.SOPInstanceUID)])
    second = make_boundary(STUDY_UID, [str(sr.SOPInstanceUID)])
    assert first == second
    assert first.startswith("cxrc-")
    assert STUDY_UID not in first  # 边界里不出现原始 UID，更不出现患者身份


def test_validate_rejects_wrong_sop_class_and_study_mismatch() -> None:
    sr = _sr()
    validate_instance(sr, STUDY_UID)  # 正例：字段齐备

    wrong_class = _sr()
    wrong_class.SOPClassUID = "1.2.840.10008.5.1.4.1.1.7"
    with pytest.raises(DicomwebBadRequest, match="Comprehensive SR"):
        validate_instance(wrong_class, STUDY_UID)

    with pytest.raises(DicomwebBadRequest, match="不一致"):
        validate_instance(sr, "1.2.826.0.1.3680043.10.100.1.99999999")


def test_validate_rejects_missing_content_date() -> None:
    sr = _sr()
    del sr.ContentDate
    with pytest.raises(DicomwebBadRequest, match="ContentDate"):
        validate_instance(sr, STUDY_UID)


def test_local_validation_failure_sends_nothing() -> None:
    """字段不合规必须在出站前拦下——不留「打出去才知道错」的报文。"""
    with DicomwebStub() as stub:
        sr = _sr()
        del sr.ContentDate
        with _client(stub.base_url) as client:
            with pytest.raises(DicomwebBadRequest):
                client.store_report(STUDY_UID, sr)
        assert stub.received == []


# ---------------------------------------------------------------------------
# 七类响应契约
# ---------------------------------------------------------------------------

#: (HTTP 状态, 期望结果码, 期望条目状态, 期望出站次数)
CONTRACT = [
    (200, STOW_STORED, STATUS_WRITTEN_BACK, 1),
    (202, STOW_ACCEPTED, STATUS_WRITTEN_BACK, 1),
    (400, STOW_REJECTED, STATUS_PENDING_CONFIRMATION, 1),
    (409, STOW_DUPLICATE, STATUS_WRITTEN_BACK, 1),
    (401, STOW_AUTH_FAILED, STATUS_PENDING_CONFIRMATION, 1),
    (403, STOW_FORBIDDEN, STATUS_PENDING_CONFIRMATION, 1),
    (500, STOW_SERVER_ERROR, STATUS_STOW_FAILED, 3),  # 唯一允许重试的分支
]


@pytest.mark.parametrize(
    "status, result_code, next_status, attempts", CONTRACT, ids=[str(c[0]) for c in CONTRACT]
)
def test_response_contract(
    status: int, result_code: str, next_status: str, attempts: int
) -> None:
    with DicomwebStub(stow_status=status) as stub:
        with _client(stub.base_url) as client:
            result = client.store_report(STUDY_UID, _sr())

        assert result.result_code == result_code
        assert result.http_status == status
        assert result.next_status == next_status
        assert result.attempts == attempts
        # 服务端实收次数 = 出站调用次数（不是客户端自报）
        assert len(stub.received) == attempts
        if status in (401, 403):
            # 凭据位问题绝不重试到成功：条目退回待确认，且只发过一次
            assert result.retryable is False
            assert len(stub.received) == 1
            assert result.accepted is False


def test_409_is_idempotent_not_a_resend() -> None:
    """幂等命中：重发两次携带**同一个** SOP Instance UID，对端据此判重复。"""
    with DicomwebStub(stow_status=409) as stub:
        with _client(stub.base_url) as client:
            sr = _sr()
            first = client.store_report(STUDY_UID, sr)
            second = client.store_report(STUDY_UID, sr)
        assert first.result_code == second.result_code == STOW_DUPLICATE
        # 客户端确实发出去了两次（对端各自应答 409），语义上仍是「已入库」
        assert len(stub.received) == 2
        sent_uids = {str(_read_sent_sr(rec["body"]).SOPInstanceUID) for rec in stub.received}
        assert sent_uids == {str(sr.SOPInstanceUID)}  # 两次字节级同源，不产生第二个实例
        assert first.accepted and second.accepted


def test_auth_failure_does_not_poison_success() -> None:
    """401 之后条目仍留在待确认，可用正确凭据重新写回（凭据位在环境变量里）。"""
    with DicomwebStub(stow_status=401) as stub:
        with _client(stub.base_url) as client:
            denied = client.store_report(STUDY_UID, _sr())
        assert denied.next_status == STATUS_PENDING_CONFIRMATION
        assert len(stub.received) == 1

    with DicomwebStub(stow_status=200) as stub:
        with _client(stub.base_url) as client:
            retried = client.store_report(STUDY_UID, _sr())
        assert retried.next_status == STATUS_WRITTEN_BACK
        assert len(stub.received) == 1


def test_server_error_stops_after_bounded_attempts() -> None:
    with DicomwebStub(stow_status=503) as stub:
        with _client(stub.base_url, max_attempts=3) as client:
            result = client.store_report(STUDY_UID, _sr())
        assert result.result_code == STOW_SERVER_ERROR
        assert result.next_status == STATUS_STOW_FAILED
        assert len(stub.received) == 3  # 有界，不是无限重试


def test_unreachable_is_retried_then_failed() -> None:
    """端点不可达（连接被拒）走同一套有界退避，最终显式失败而非静默。"""
    with DicomwebStub() as stub:
        base_url = stub.base_url
    with _client(base_url, max_attempts=2, timeout=1.0) as client:
        result = client.store_report(STUDY_UID, _sr())
    assert result.http_status is None
    assert result.next_status == STATUS_STOW_FAILED
    assert result.attempts == 2


def test_outbound_request_carries_authorization_and_path_uid() -> None:
    with DicomwebStub(stow_status=200) as stub:
        with _client(stub.base_url) as client:
            client.store_report(STUDY_UID, _sr())
        assert len(stub.received) == 1
        assert stub.received[0]["study_instance_uid"] == STUDY_UID
        assert stub.received[0]["content_type"].startswith("multipart/related; type=\"application/dicom\"")
        assert b"STUB_TOKEN_NOT_ECHOED" not in stub.received[0]["body"]


def test_classifier_is_pure_and_does_not_retry_4xx() -> None:
    """分类器是纯函数：同样的状态码永远得到同样的迁移决策。"""
    assert classify_status(200).next_status == STATUS_WRITTEN_BACK
    assert classify_status(202).next_status == STATUS_WRITTEN_BACK
    assert classify_status(409).retryable is False
    assert classify_status(400).retryable is False
    assert classify_status(401).next_status == STATUS_PENDING_CONFIRMATION
    assert classify_status(403).next_status == STATUS_PENDING_CONFIRMATION
    assert classify_status(503).retryable is True
    assert classify_status(503).next_status == STATUS_STOW_FAILED


# ---------------------------------------------------------------------------
# 契约表驱动：映射表是唯一真源（不再各写一份 if 分支）
# ---------------------------------------------------------------------------


def test_contract_table_has_exactly_seven_classes() -> None:
    """七类不多不少。每类都自带出站预算与交班动作，不再靠散落的 if 推断。"""
    assert len(RESPONSE_CONTRACT) == 7
    keys = [c.key for c in RESPONSE_CONTRACT]
    assert len(set(keys)) == 7
    assert keys == [
        "stored",
        "accepted",
        "rejected",
        "duplicate",
        "auth_failed",
        "forbidden",
        "server_error",
    ]
    # 只有 5xx 一类可重试，其余六类一律 outbound_budget == 1（不重发）
    retryable = [c.key for c in RESPONSE_CONTRACT if c.retryable]
    assert retryable == ["server_error"]
    for contract in RESPONSE_CONTRACT:
        assert contract.outbound_budget == (3 if contract.key == "server_error" else 1)
        assert contract.action.strip(), f"{contract.key} 缺少交班动作"


@pytest.mark.parametrize("contract", RESPONSE_CONTRACT, ids=lambda c: c.key)
def test_every_contract_row_matches_spec(contract) -> None:
    """契约表的每一行都对着真实 HTTP 出站跑一遍：条目状态 + 出站次数。"""
    probe_status = 503 if contract.key == "server_error" else _PROBE_STATUS[contract.key]
    with DicomwebStub(stow_status=probe_status) as stub:
        with _client(stub.base_url, max_attempts=3) as client:
            result = client.store_report(STUDY_UID, _sr())

    assert result.result_code == contract.result_code
    assert result.next_status == contract.next_status
    assert result.retryable == contract.retryable
    assert result.http_status == probe_status
    assert result.attempts == contract.outbound_budget
    # 服务端实收次数（不是客户端自报）
    assert len(stub.received) == contract.outbound_budget


@pytest.mark.parametrize("contract", RESPONSE_CONTRACT, ids=lambda c: c.key)
def test_classify_status_reads_the_table(contract) -> None:
    """``classify_status`` 必须是表驱动结果——两者漂移就是契约被人改过。"""
    status = 503 if contract.key == "server_error" else _PROBE_STATUS[contract.key]
    result = classify_status(status, detail="对端说了一句")
    assert result.result_code == contract.result_code
    assert result.next_status == contract.next_status
    assert result.retryable == contract.retryable
    assert result.detail == "对端说了一句"
    assert contract_for(status) is contract_for(status)  # 纯函数
    assert classify_status(status).result_code == classify_status(status).result_code


def test_other_4xx_falls_back_to_rejected_without_retry() -> None:
    """404/405/422 不在七类里，但也不能默默当成功——按「被拒 + 不重试」处理。"""
    for status in (404, 405, 422):
        result = classify_status(status)
        assert result.result_code == STOW_REJECTED
        assert result.next_status == STATUS_PENDING_CONFIRMATION
        assert result.retryable is False


# ---------------------------------------------------------------------------
# 报文构建：一次成型的请求值对象（Content-Length 与 boundary 可核对）
# ---------------------------------------------------------------------------


def test_build_stow_request_is_internally_consistent() -> None:
    sr = _sr()
    request = build_stow_request(STUDY_UID, sr)

    assert request.url == f"/studies/{STUDY_UID}"  # PS3.18 §10.5
    assert request.boundary in request.content_type
    assert request.content_type.startswith(
        'multipart/related; type="application/dicom"; boundary='
    )
    # Content-Length 声明值 == 实际报文体字节数：声明与实体不一致是 STOW 最常见的 400
    assert request.declared_length == len(request.body)
    assert request.body.startswith(f"--{request.boundary}\r\n".encode("ascii"))
    assert request.body.endswith(f"--{request.boundary}--\r\n".encode("ascii"))
    # 报文里唯一一处 SR 就是本实例，可被 pydicom 解回
    assert str(_read_sent_sr(request.body).SOPInstanceUID) == str(sr.SOPInstanceUID)


def test_build_stow_request_validates_before_sending() -> None:
    bad = _sr()
    del bad.ContentDate
    with pytest.raises(DicomwebBadRequest, match="ContentDate"):
        build_stow_request(STUDY_UID, bad)


def test_declared_content_length_matches_what_stub_received() -> None:
    """替身按 Content-Length 读报文体——声明错了就会被读歪，这里对着真收发断言。"""
    with DicomwebStub(stow_status=200) as stub:
        with _client(stub.base_url) as client:
            result = client.store_report(STUDY_UID, _sr())
        assert result.accepted is True
        sent = stub.received[0]
        assert sent["study_instance_uid"] == STUDY_UID
        assert len(sent["body"]) > 0
        # 报文完整可解，说明 Content-Length 没有截断实体
        ds = _read_sent_sr(sent["body"])
        assert str(ds.SOPClassUID) == SR_SOP_CLASS_UID


# ---------------------------------------------------------------------------
# 回执落审计台账：响应码 / 对端消息 / 时间
# ---------------------------------------------------------------------------

_RECEIPTED_AT = "2026-01-02T10:15:30.123+08:00"


@pytest.mark.parametrize("contract", RESPONSE_CONTRACT, ids=lambda c: c.key)
def test_receipt_records_peer_message_status_and_time(contract, tmp_path) -> None:
    """七类响应各自留下可核对的回执：响应码、对端原话、落库时间一项不缺。"""
    status = 503 if contract.key == "server_error" else _PROBE_STATUS[contract.key]
    with DicomwebStub(stow_status=status) as stub:
        with _client(stub.base_url, max_attempts=3) as client:
            result = client.store_report(STUDY_UID, _sr())

    sr = _sr()
    receipt = receipt_from_result(
        result,
        idempotency_key="idemp-20260102-0001",
        item_id=str(_item().item_id),
        study_instance_uid=STUDY_UID,
        sop_instance_uid=str(sr.SOPInstanceUID),
        clock=lambda: _RECEIPTED_AT,
    )
    assert receipt.http_status == status
    assert receipt.result_code == contract.result_code
    assert receipt.next_status == contract.next_status
    assert receipt.outbound_attempts == contract.outbound_budget
    assert receipt.receipted_at == _RECEIPTED_AT
    # 5xx 有对端话术；401/403 的替身在鉴权层短路，回执里没有 body 属正常
    if status >= 500:
        assert "HTTP 503" in receipt.peer_message
    assert contract_action(receipt.result_code) == contract.action

    with ItemStore(tmp_path / "receipt.db") as store:
        assert record_receipt(store, receipt) is True
        rows = list_receipts(store)
        assert len(rows) == 1
        row = rows[0]
        assert row["响应码"] == status
        assert row["回执时间"] == _RECEIPTED_AT
        assert row["出站次数"] == contract.outbound_budget
        assert row["对端消息"] == receipt.peer_message
        assert row["条目状态"] == contract.next_status
        assert row["SR实例UID"] == str(sr.SOPInstanceUID)


def test_receipt_ledger_is_idempotent_on_key(tmp_path) -> None:
    """同一条目重发写回时按幂等键去重：第二份回执不覆盖第一份，审计不被冲掉。"""
    sr = _sr()
    item_id = str(_item().item_id)
    with DicomwebStub(stow_status=200) as stub:
        with _client(stub.base_url) as client:
            first = client.store_report(STUDY_UID, sr)
            second = client.store_report(STUDY_UID, sr)

    with ItemStore(tmp_path / "ledger.db") as store:
        assert record_receipt(
            store,
            receipt_from_result(
                first,
                idempotency_key="idem-1",
                item_id=item_id,
                study_instance_uid=STUDY_UID,
                sop_instance_uid=str(sr.SOPInstanceUID),
                clock=lambda: _RECEIPTED_AT,
            ),
        ) is True
        assert record_receipt(
            store,
            receipt_from_result(
                second,
                idempotency_key="idem-1",
                item_id=item_id,
                study_instance_uid=STUDY_UID,
                sop_instance_uid=str(sr.SOPInstanceUID),
                clock=lambda: "2026-01-02T11:00:00.000+08:00",
            ),
        ) is False  # 幂等键命中，原回执保留
        assert store.count_writebacks() == 1
        assert list_receipts(store)[0]["回执时间"] == _RECEIPTED_AT


def test_receipt_blocks_identity_leak(tmp_path) -> None:
    """回执里混进患者身份就拦下——审计台账不允许出现身份明文。"""
    sr = _sr()
    with DicomwebStub(stow_status=400) as stub:
        with _client(stub.base_url) as client:
            result = client.store_report(STUDY_UID, sr)

    clean = receipt_from_result(
        result,
        idempotency_key="idem-2",
        item_id=str(_item().item_id),
        study_instance_uid=STUDY_UID,
        sop_instance_uid=str(sr.SOPInstanceUID),
        clock=lambda: _RECEIPTED_AT,
    )
    # 结果里带 EMPI 字样（对端错误体回显）→ 落库前必须抛错，不静默替换
    leaked = dataclasses.replace(clean, peer_message="拒绝写入：PatientID EMPI-000123 不一致")
    with pytest.raises(ReceiptIdentityLeak):
        record_receipt(None, leaked)

    with ItemStore(tmp_path / "leak.db") as store:
        with pytest.raises(ReceiptIdentityLeak):
            record_receipt(store, leaked)
        assert store.count_writebacks() == 0  # 一条都没写进去


def test_ledger_declares_receipt_columns_and_no_identity(tmp_path) -> None:
    """台账逐列核对：有回执两列，且仍然没有患者身份列。"""
    with ItemStore(tmp_path / "cols.db") as store:
        cols = {
            str(r["name"]).lower()
            for r in store._conn.execute("PRAGMA table_info(writeback_ledger)")
        }
    assert {"peer_message", "receipted_at"} <= cols
    assert not (cols & FORBIDDEN_COLUMNS)