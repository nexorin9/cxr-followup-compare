"""M8 随访文档写回：第二真实写回面（STOW-RS 之外的独立 HTTP POST）。

SR 写回 PACS 解决的是「结论存进影像系统」，随访文档写回解决的是「结论进了
医师下一次打开的那份病历」。两条出站路径**互不替代**：PACS 那边以
Study/SOP Instance UID 定位对象，EMR 随访文档这边以幂等键 + 条目摘要 + 依据帧
引用定位。前者失败不影响后者已经送达，反之亦然。

本包只做三件事，边界刻意收窄：

1. :mod:`cxrc.writeback.payload` —— 报文的**字段规范与发送前硬拦截**。
   身份明文（PatientID / EMPI / 患者姓名）在出站前拦下，护栏拦下的措辞在
   出站前替换，两类问题都不靠对端兜底。
2. :mod:`cxrc.writeback.followup` —— POST 客户端与**响应分流**。分流复用
   :data:`~cxrc.dicomweb.stow.RESPONSE_CONTRACT` 那张七类响应表，4xx/5xx
   与 STOW 走同一套「结果码 / 去向 / 能不能重发」语义，不另造第二张表；
   2xx 在这张表里没有对应行（STOW 的 200/202 是 STOW 语境），单独补一行。
3. :mod:`cxrc.writeback.followup` 的回执落库 —— 复用 ``writeback_ledger``，
   幂等键加 ``followup:`` 前缀与 SR 写回隔离，两类回执互不覆盖。

不做的事：不改条目状态机、不决定医师是否确认、不替人下诊断性判断。
"""

from __future__ import annotations

from .followup import (
    FOLLOWUP_2XX_CONTRACT,
    FOLLOWUP_RECEIPT_PREFIX,
    FOLLOWUP_UNREACHABLE,
    FollowupDocClient,
    FollowupResult,
    followup_contract,
    followup_contract_action,
    list_followup_receipts,
    prefixed,
    record_followup_receipt,
    receipt_from_followup_result,
    unprefixed,
)
from .payload import (
    FollowupDocRequest,
    FollowupEntry,
    FollowupIdentityLeak,
    EvidenceFrame,
    PacsWritebackRef,
    assert_body_has_no_identity,
    build_request,
    entry_from_difference,
    evidence_frames_from_uids,
)

__all__ = [
    "FOLLOWUP_2XX_CONTRACT",
    "FOLLOWUP_RECEIPT_PREFIX",
    "FOLLOWUP_UNREACHABLE",
    "EvidenceFrame",
    "FollowupDocClient",
    "FollowupDocRequest",
    "FollowupEntry",
    "FollowupIdentityLeak",
    "FollowupResult",
    "PacsWritebackRef",
    "assert_body_has_no_identity",
    "build_request",
    "entry_from_difference",
    "evidence_frames_from_uids",
    "followup_contract",
    "followup_contract_action",
    "list_followup_receipts",
    "prefixed",
    "receipt_from_followup_result",
    "record_followup_receipt",
    "unprefixed",
]