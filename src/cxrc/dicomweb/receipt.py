"""写回回执：STOW-RS 每次出站的「响应码 / 对端消息 / 时间」落审计台账。

一次写回只有三个问题是事后一定要答得上的：

1. **到底写没写进去？** —— 条目状态已经答了，台账里要能按条目把回执翻出来。
2. **对端当时说了什么？** —— ``StowResult.detail`` 只活在返回值里，进程一退就没了。
   PACS 报「Study already exists」和报「write not permitted」是完全不同的两件事，
   信息科排查时必须能看到原文。
3. **什么时候写的？** —— 幂等键冲突要从时间线上看，两条回执谁先谁后决定谁才是权威。

本模块把上面三件事固化成一个 :class:`StowReceipt`，经
:func:`record_receipt` 写进 ``writeback_ledger`` 表；:func:`list_receipts`
按条目回读。**回执里没有患者身份**——SR 只以 Study/SOP Instance UID 标识，
:func:`assert_receipt_has_no_identity` 在落库前扫一次，与工具调用留痕同一纪律。
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Callable, Mapping

from .stow import RESPONSE_CONTRACT, StowResult

#: 回执文本里禁止出现的身份明文记号（与 agent.toolcall_log 同口径）
IDENTITY_PATTERN = re.compile(r"patient_?id|patientname|patient_name|empi", re.IGNORECASE)
#: 本项目自用的 EMPI 样例记号前缀
_EMPI_VALUE = re.compile(r"EMPI-\d{3,}")


class ReceiptIdentityLeak(RuntimeError):
    """回执里出现了患者身份明文。落库前拦下，不做静默替换。"""


#: 结果码 → 契约行。回执回读与交班说明共用这一份，不再各遍历一次。
_CONTRACT_BY_RESULT: dict[str, Any] = {
    contract.result_code: contract for contract in RESPONSE_CONTRACT
}


def utcnow() -> str:
    """回执时间戳：带时区的 ISO-8601，毫秒精度。"""
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class StowReceipt:
    """一次 STOW-RS 出站留下的可核对回执。

    字段刻意与 ``StowResult`` 对齐但**不共用同一层**：``StowResult`` 是运行时
    决策（现在该怎么办），``StowReceipt`` 是事后证据（当时发生了什么）。
    """

    idempotency_key: str
    item_id: str
    study_instance_uid: str
    sop_instance_uid: str
    result_code: str
    http_status: int | None
    outbound_attempts: int
    #: 对端返回体原文（截断后），排障时信息科要看的就是这一句
    peer_message: str
    receipted_at: str
    #: 本次回执对应的条目迁移结果，便于台账自带结论而不必再查状态机
    next_status: str
    retryable: bool

    def as_dict(self) -> dict[str, Any]:
        """台账视图（中文键，直接进 JSON / 界面表格）。"""
        return {
            "幂等键": self.idempotency_key,
            "条目": self.item_id,
            "检查UID": self.study_instance_uid,
            "SR实例UID": self.sop_instance_uid,
            "结果码": self.result_code,
            "响应码": self.http_status,
            "出站次数": self.outbound_attempts,
            "对端消息": self.peer_message,
            "回执时间": self.receipted_at,
            "条目状态": self.next_status,
            "可重试": self.retryable,
        }


def assert_receipt_has_no_identity(receipt: StowReceipt) -> None:
    """落库前扫一遍回执全文。命中即抛错——宁可少一条台账，不写身份进审计。"""
    blob = "\n".join(f"{k}={v}" for k, v in asdict(receipt).items())
    hit = IDENTITY_PATTERN.search(blob) or _EMPI_VALUE.search(blob)
    if hit:
        raise ReceiptIdentityLeak(
            f"回执里出现疑似患者身份明文「{hit.group(0)}」，已拦截落库"
        )


def receipt_from_result(
    result: StowResult,
    *,
    idempotency_key: str,
    item_id: str,
    study_instance_uid: str,
    sop_instance_uid: str,
    clock: Callable[[], str] = utcnow,
) -> StowReceipt:
    """把一次 :class:`~cxrc.dicomweb.stow.StowResult` 转成可落库的回执。

    ``clock`` 可注入，契约测试据此拿到确定时间戳。
    """
    receipt = StowReceipt(
        idempotency_key=idempotency_key,
        item_id=item_id,
        study_instance_uid=study_instance_uid,
        sop_instance_uid=sop_instance_uid,
        result_code=result.result_code,
        http_status=result.http_status,
        outbound_attempts=result.attempts,
        peer_message=result.detail,
        receipted_at=clock(),
        next_status=result.next_status,
        retryable=result.retryable,
    )
    assert_receipt_has_no_identity(receipt)
    return receipt


def record_receipt(store: Any, receipt: StowReceipt) -> bool:
    """把回执写进审计台账。返回 False 表示幂等键已写过，**绝不覆盖原记录**。"""
    assert_receipt_has_no_identity(receipt)
    return bool(
        store.record_writeback(
            idempotency_key=receipt.idempotency_key,
            item_id=receipt.item_id,
            study_instance_uid=receipt.study_instance_uid,
            sop_instance_uid=receipt.sop_instance_uid,
            result_code=receipt.result_code,
            http_status=receipt.http_status,
            outbound_attempts=receipt.outbound_attempts,
            peer_message=receipt.peer_message,
            receipted_at=receipt.receipted_at,
            written_at=receipt.receipted_at,
        )
    )


#: 台账行 → 回执视图的字段映射。台账列名是英文，回执视图是中文，
#: 两边各留各的名字，避免一边改名牵动另一边。
_RECEIPT_COLUMNS = {
    "idempotency_key": "幂等键",
    "item_id": "条目",
    "study_instance_uid": "检查UID",
    "sop_instance_uid": "SR实例UID",
    "result_code": "结果码",
    "http_status": "响应码",
    "outbound_attempts": "出站次数",
    "peer_message": "对端消息",
    "receipted_at": "回执时间",
}


def list_receipts(
    store: Any, *, item_id: str | None = None
) -> list[dict[str, Any]]:
    """按写入顺序回读回执（可按条目过滤），供审计界面与测试直接断言。"""
    rows = store.list_writebacks(item_id=item_id)
    return [_row_to_receipt_view(row) for row in rows]


def _row_to_receipt_view(row: Mapping[str, Any]) -> dict[str, Any]:
    view = {zh: row.get(en) for en, zh in _RECEIPT_COLUMNS.items()}
    # 兼容尚未补列的旧台账行：缺列补空串，不让回读直接 KeyError
    for zh in _RECEIPT_COLUMNS.values():
        view.setdefault(zh, "")
    # 条目状态与可重试**不单独落列**——它们是结果码经契约表推导出的结论，
    # 台账只存事实（发生了什么），迁移动作由契约表统一解释，避免两处各写一份。
    contract = _CONTRACT_BY_RESULT.get(str(row.get("result_code") or ""))
    view["条目状态"] = contract.next_status if contract else ""
    view["可重试"] = contract.retryable if contract else False
    return view


def contract_action(result_code: str) -> str:
    """按结果码取交班说明，供界面在回执旁直接显示「接下来怎么办」。

    未收录的结果码（含网络不可达）不给编造的动作——交班时宁可空着，也不能
    拿 400 的说明去解释一次超时。
    """
    contract = _CONTRACT_BY_RESULT.get(result_code)
    if contract is not None:
        return contract.action
    return "未列入七类契约的结果码，按「显式失败」处理：请核对端点与凭据位后人工重发。"


__all__ = [
    "StowReceipt",
    "ReceiptIdentityLeak",
    "assert_receipt_has_no_identity",
    "contract_action",
    "list_receipts",
    "receipt_from_result",
    "record_receipt",
    "utcnow",
]