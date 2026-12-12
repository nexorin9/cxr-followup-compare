"""M5 状态守卫：非法跃迁拒绝 + 写回失败回退的**可核对回显**门面。

本模块不判合法性，也不负责改状态——那两件事分别在
:mod:`cxrc.state.lifecycle`（跃迁表与原因码）与
:mod:`cxrc.state.idempotency`（出站与回退）里已经做掉了，并且是产品级不变量。

它补的是最后一块：**把这两件事变成调用方能直接回显、能进审计、能聚合的结构**。
界面与接口需要回答三个具体问题，而不是把一条异常消息原样甩给用户：

1. 「这条能不能推进？」——答案要带**可枚举的原因码**与当前允许去向，
   前端据此置灰按钮、后端据此统计越级推进的次数。
2. 「为什么又要确认一次？」——答案要带**结果码 + HTTP 响应码 + 对端原文 +
   出站次数**，否则医师只看到条目退回待确认，无从追责。
3. 「刚才失败后系统改了什么？」——答案要带**回退前后状态**，
   以便当场证明「失败路径没有把结论改写成别的样子」。

所以这里只有三样东西：一个判定函数 :func:`evaluate_transition`、一份跃迁判决
:class:`GuardVerdict`、一份失败摘要 :class:`FailureSummary`。三者都是纯读，
不落库、不出站。

术语沿用既有模块，不另造字符串：状态取自 :mod:`cxrc.state.lifecycle`，
结果码与响应语义取自 :mod:`cxrc.dicomweb.stow`。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..dicomweb.stow import (
    STATUS_STOW_FAILED,
    STATUS_WRITTEN_BACK,
    StowResult,
    classify_status,
)
from .lifecycle import (
    LEGAL_TRANSITIONS,
    REJECTION_REASONS,
    REJECT_OUT_OF_ORDER,
    STATUS_PENDING_CONFIRMATION,
    IllegalTransition,
    rejection_reason,
)

#: 跃迁被放行
GUARD_ALLOWED = "允许推进"
#: 跃迁被状态机拒绝（并附原因码）
GUARD_REJECTED = "拒绝推进"

#: 失败后条目被显式退回「待医师确认」
DISPOSITION_ROLLED_BACK = "已退回待确认"
#: 条目本就在「待医师确认」，失败回退不写空跃迁，只留失败原因
DISPOSITION_HELD = "保持待确认"
#: 对端 5xx 可重试故障：条目登记为「推理失败」（终态），由人决定是否重跑
DISPOSITION_STOW_FAILED = "已登记推理失败"
#: 失败发生前条目已在终态，回退被拒——**这不是一次静默改写**
DISPOSITION_TERMINAL_BLOCKED = "终态未改写"


@dataclass(frozen=True)
class GuardVerdict:
    """一次跃迁请求的判决。``accepted`` 为假时 ``reason_code`` 必非空。"""

    item_id: str
    source: str
    target: str
    accepted: bool
    #: 拒绝时取自 :data:`~cxrc.state.lifecycle.REJECTION_REASONS` 的键
    reason_code: str = ""
    #: 院内可读解释（拒绝时取自 REJECTION_REASONS；放行时说明去向）
    reason_text: str = ""
    #: 当前状态的合法去向，供界面置灰按钮
    allowed_targets: tuple[str, ...] = field(default_factory=tuple)

    @property
    def verdict(self) -> str:
        return GUARD_ALLOWED if self.accepted else GUARD_REJECTED

    def as_dict(self) -> dict[str, object]:
        return {
            "条目id": self.item_id,
            "原状态": self.source,
            "请求状态": self.target,
            "判定": self.verdict,
            "原因码": self.reason_code,
            "解释": self.reason_text,
            "合法去向": list(self.allowed_targets),
        }


def evaluate_transition(item_id: str, source: str, target: str) -> GuardVerdict:
    """只判不写：这次跃迁放不放行，理由是什么。

    与 :func:`~cxrc.state.lifecycle.assert_transition` 的区别是**不抛异常**。
    界面每渲染一行条目就要问一遍「这条现在能不能推进」，为此抛异常既难用
    又会让人养成 try/except 吞错的习惯；批量回放审计轨迹时更是要逐条收集
    判决，不能在第一条上就中断。

    判定口径与 ``assert_transition`` 完全一致（同一张表、同一套原因码），
    两者不一致就等于状态机有两套真相——测试对此有断言。
    """
    allowed = tuple(sorted(LEGAL_TRANSITIONS.get(source, frozenset())))
    if source in LEGAL_TRANSITIONS and target in allowed:
        return GuardVerdict(
            item_id=item_id,
            source=source,
            target=target,
            accepted=True,
            reason_text=f"可推进到「{target}」",
            allowed_targets=allowed,
        )
    code = rejection_reason(source, target)
    return GuardVerdict(
        item_id=item_id,
        source=source,
        target=target,
        accepted=False,
        reason_code=code,
        reason_text=REJECTION_REASONS.get(code, code),
        allowed_targets=allowed,
    )


def evaluate_lifecycle(lifecycle, item_id: str, target: str) -> GuardVerdict:
    """对**库里的真实条目**判一次跃迁（读当前状态，不写）。条目不存在抛 KeyError。"""
    return evaluate_transition(item_id, lifecycle.status_of(item_id), target)


@dataclass(frozen=True)
class FailureSummary:
    """一次写回失败的院内可读摘要：界面上「为什么退回待确认」直接显示这份。"""

    item_id: str
    #: STOW-RS 结果码（如「报文未受理」「凭据不足」），取自响应契约
    result_code: str
    #: 对端真实 HTTP 响应码；失败留痕里保留，不被后续重试覆盖
    http_status: int | None
    peer_message: str
    outbound_attempts: int
    retryable: bool
    item_status_before: str
    item_status_after: str
    rolled_back: bool
    disposition: str
    failure_id: str = ""
    created_at: str = ""

    @property
    def retry_forbidden(self) -> bool:
        """禁止重试：权限类失败（401/403）与报文被拒（400）都在此列。"""
        return not self.retryable

    def as_dict(self) -> dict[str, object]:
        return {
            "条目id": self.item_id,
            "结果码": self.result_code,
            "响应码": self.http_status,
            "对端原文": self.peer_message,
            "出站次数": self.outbound_attempts,
            "可重试": self.retryable,
            "回退前状态": self.item_status_before,
            "回退后状态": self.item_status_after,
            "发生回退": self.rolled_back,
            "处置": self.disposition,
            "留痕id": self.failure_id,
            "时间": self.created_at,
        }


def disposition_of(
    *, status_before: str, status_after: str, result_code: str, retryable: bool
) -> str:
    """给一次失败回退定性：到底动了条目没有、动成了什么。

    四种取值互斥且穷尽，界面据此决定提示语，审计据此做分类统计——
    「今天的失败里有多少条其实是没动过的」这类问题，只有定性可枚举才答得出。
    """
    if status_before == STATUS_WRITTEN_BACK:
        return DISPOSITION_TERMINAL_BLOCKED
    if status_after == STATUS_STOW_FAILED:
        return DISPOSITION_STOW_FAILED
    if status_after != status_before:
        return DISPOSITION_ROLLED_BACK
    if status_after == STATUS_PENDING_CONFIRMATION:
        return DISPOSITION_HELD
    return DISPOSITION_ROLLED_BACK


def summarize_stow_result(result: StowResult, *, item_id: str) -> FailureSummary:
    """把一次**未受理**的 STOW-RS 响应转成失败摘要（尚未落库时用）。

    落库后请改用 :func:`summarize_failure`——那一份带 ``failure_id``，
    可以被审计追溯。本函数只用于即时回显（例如同步日志那一行）。
    """
    if result.next_status == STATUS_WRITTEN_BACK:
        raise ValueError("已受理的结果不是失败摘要的适用场景")
    summary = FailureSummary(
        item_id=item_id,
        result_code=result.result_code,
        http_status=result.http_status,
        peer_message=result.detail,
        outbound_attempts=result.attempts,
        retryable=bool(result.retryable),
        item_status_before=STATUS_PENDING_CONFIRMATION,
        item_status_after=result.next_status or STATUS_PENDING_CONFIRMATION,
        rolled_back=result.next_status != STATUS_PENDING_CONFIRMATION,
        disposition=disposition_of(
            status_before=STATUS_PENDING_CONFIRMATION,
            status_after=result.next_status or STATUS_PENDING_CONFIRMATION,
            result_code=result.result_code,
            retryable=bool(result.retryable),
        ),
    )
    return summary


def summarize_failure(store, item_id: str) -> FailureSummary | None:
    """读该条目**最近一次**写回失败留痕，转成可回显摘要；没失败过返回 None。"""
    row = store.last_writeback_failure(item_id)
    if row is None:
        return None
    before = str(row.get("item_status_before") or "")
    after = str(row.get("item_status_after") or "")
    retryable = bool(row.get("retryable"))
    return FailureSummary(
        item_id=item_id,
        result_code=str(row.get("result_code") or ""),
        http_status=row.get("http_status"),
        peer_message=str(row.get("peer_message") or ""),
        outbound_attempts=int(row.get("outbound_attempts") or 0),
        retryable=retryable,
        item_status_before=before,
        item_status_after=after,
        rolled_back=bool(row.get("rolled_back")),
        disposition=disposition_of(
            status_before=before,
            status_after=after,
            result_code=str(row.get("result_code") or ""),
            retryable=retryable,
        ),
        failure_id=str(row.get("failure_id") or ""),
        created_at=str(row.get("created_at") or ""),
    )


def summarize_status_code(item_id: str, status_code: int, *, detail: str = "") -> FailureSummary:
    """按 HTTP 响应码直接给摘要（对端还没回包或状态码已知的场景）。"""
    result = classify_status(status_code, detail=detail)
    return summarize_stow_result(result, item_id=item_id)


__all__ = [
    "DISPOSITION_HELD",
    "DISPOSITION_ROLLED_BACK",
    "DISPOSITION_STOW_FAILED",
    "DISPOSITION_TERMINAL_BLOCKED",
    "GUARD_ALLOWED",
    "GUARD_REJECTED",
    "REJECT_OUT_OF_ORDER",
    "FailureSummary",
    "GuardVerdict",
    "IllegalTransition",
    "disposition_of",
    "evaluate_lifecycle",
    "evaluate_transition",
    "summarize_failure",
    "summarize_status_code",
    "summarize_stow_result",
]