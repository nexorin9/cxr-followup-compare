"""条目生命周期状态机。

一条差异条目从被配对出来到最终落到 PACS，状态只沿这条链走：

    待配对 → 已推理 → 待医师确认 → 已回写
                              ├──→ 已驳回
                              └──→ 推理失败

另有一条旁路：**已推理 → 推理失败**（推理阶段本身失败，如概率锚点缺失、
图像不可比降级）。三个终态（已回写 / 已驳回 / 推理失败）没有任何出边。

为什么把「待医师确认」设成必经关口：结构化差异提示**不是诊断结论**，
未经放射科医师人工核对前后两帧，不得写回 PACS。因此状态机在这里的作用
不是流程装饰——它把「谁推进状态」写死成代码，越权推进（例如推理服务
自己把条目标成已回写）在 :class:`IllegalTransition` 上直接失败。

状态文本与既有模块同源，不另造字符串：
``待医师确认`` 取自 :mod:`cxrc.compare.delta`，``已回写`` / ``推理失败``
取自 :mod:`cxrc.dicomweb.stow` 的写回语义表。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

from ..compare.delta import STATUS_PENDING_CONFIRMATION
from ..dicomweb.stow import STATUS_STOW_FAILED, STATUS_WRITTEN_BACK

#: 刚配对出来、尚未进入推理的条目
STATUS_PENDING_PAIR = "待配对"
#: 推理完成、结论待确认前的中间态
STATUS_INFERRED = "已推理"
#: 医师驳回（结论不采纳，条目就此终止，不再写回）
STATUS_REJECTED = "已驳回"

#: 全量状态取值
STATES: tuple[str, ...] = (
    STATUS_PENDING_PAIR,
    STATUS_INFERRED,
    STATUS_PENDING_CONFIRMATION,
    STATUS_WRITTEN_BACK,
    STATUS_REJECTED,
    STATUS_STOW_FAILED,
)

#: 终态：无出边，条目到此不再被任何路径推进
TERMINAL_STATES: frozenset[str] = frozenset(
    {STATUS_WRITTEN_BACK, STATUS_REJECTED, STATUS_STOW_FAILED}
)

#: 合法跃迁表。表外的任何 (源态, 目标态) 一律拒绝。
LEGAL_TRANSITIONS: dict[str, frozenset[str]] = {
    STATUS_PENDING_PAIR: frozenset({STATUS_INFERRED}),
    # 推理失败既可来自推理阶段本身，也可来自待确认态写回时对端 5xx
    STATUS_INFERRED: frozenset({STATUS_PENDING_CONFIRMATION, STATUS_STOW_FAILED}),
    # 409 幂等命中同样落到「已回写」，见 dicomweb/stow.py 的响应语义表
    STATUS_PENDING_CONFIRMATION: frozenset(
        {STATUS_WRITTEN_BACK, STATUS_REJECTED, STATUS_STOW_FAILED}
    ),
    STATUS_WRITTEN_BACK: frozenset(),
    STATUS_REJECTED: frozenset(),
    STATUS_STOW_FAILED: frozenset(),
}


#: 拒绝原因码：源状态不在状态机里（脏数据 / 调用方传错字面量）
REJECT_SOURCE_UNKNOWN = "源状态未知"
#: 拒绝原因码：源状态合法，但不在跃迁表里（写入了本系统不认的状态文本）
REJECT_SOURCE_UNDECLARED = "源状态未登记"
#: 拒绝原因码：源状态是终态，任何出边都不允许（已回写 / 已驳回 / 推理失败）
REJECT_TERMINAL = "终态不可推进"
#: 拒绝原因码：源状态未到推进这一步（典型：待配对 → 已回写，跳过了医师确认）
REJECT_OUT_OF_ORDER = "未到可推进节点"
#: 拒绝原因码：跃迁到自身
REJECT_SELF = "同态跃迁"

#: 原因码 → 院内可读解释。接口回显与审计日志用它，不另造文案。
REJECTION_REASONS: dict[str, str] = {
    REJECT_SOURCE_UNKNOWN: "条目当前状态不在状态机取值表内，先修数据再谈推进",
    REJECT_SOURCE_UNDECLARED: "条目当前状态未登记在跃迁表内，先修数据再谈推进",
    REJECT_TERMINAL: "条目已处于终态（已回写 / 已驳回 / 推理失败），不再接受任何推进",
    REJECT_OUT_OF_ORDER: "当前节点尚未走到这一步，须按 待配对 → 已推理 → 待医师确认 顺序推进",
    REJECT_SELF: "目标状态与当前状态相同，不构成跃迁",
}


def rejection_reason(source: str, target: str) -> str:
    """给一次非法跃迁**可枚举**的拒绝原因码。

    为什么要有码而不仅有异常消息：界面与接口需要把「为什么被拒」归到有限几种
    上（源态脏数据 / 越级推进 / 终态再推进），才能做分类统计与批量修复清单。
    一句拼进消息里的中文没法聚合，事后只能翻日志。
    """
    if source not in STATES:
        return REJECT_SOURCE_UNKNOWN
    if target == source:
        return REJECT_SELF
    if source in TERMINAL_STATES:
        return REJECT_TERMINAL
    if source not in LEGAL_TRANSITIONS:
        return REJECT_SOURCE_UNDECLARED
    return REJECT_OUT_OF_ORDER


class IllegalTransition(ValueError):
    """非法状态跃迁。带 ``source`` / ``target`` / ``reason_code`` 供审计与接口回显。"""

    def __init__(self, source: str, target: str) -> None:
        code = rejection_reason(source, target)
        super().__init__(
            f"非法状态跃迁 {source} → {target}（{code}）；合法去向："
            f"{sorted(LEGAL_TRANSITIONS.get(source, frozenset())) or '无（终态）'}"
        )
        self.source = source
        self.target = target
        #: 可枚举的拒绝原因码，取值见 :data:`REJECTION_REASONS`
        self.reason_code = code


def utcnow() -> str:
    """条目状态变更的默认时间戳（本地时区，秒级）。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def is_known_status(status: str) -> bool:
    return status in STATES


def can_transition(source: str, target: str) -> bool:
    """只查表，不抛错。调用方用于界面上的按钮置灰。"""
    return target in LEGAL_TRANSITIONS.get(source, frozenset())


def assert_transition(source: str, target: str) -> None:
    """校验跃迁合法性；非法即抛 :class:`IllegalTransition`（不做任何写库动作）。"""
    if source not in LEGAL_TRANSITIONS:
        raise IllegalTransition(source, target)
    if not can_transition(source, target):
        raise IllegalTransition(source, target)


def reachable_from(start: str) -> set[str]:
    """从某状态出发经合法跃迁可达的全部状态（含自身），供测试与排障。"""
    seen = {start}
    frontier = [start]
    while frontier:
        current = frontier.pop()
        for nxt in LEGAL_TRANSITIONS.get(current, frozenset()):
            if nxt not in seen:
                seen.add(nxt)
                frontier.append(nxt)
    return seen


def _require_accounting(reason: str, actor: str, what: str) -> None:
    """终止性动作（驳回 / 失败登记）必须留下原因与责任人，否则拒绝执行。

    这两个状态都是终态——条目就此不再被任何路径推进。没有原因，日后复核
    只看到条目凭空消失，无从追责。
    """
    if not str(reason).strip():
        raise ValueError(f"{what}必须填写原因：条目进入终态后不再被任何路径推进，空原因无法复核")
    if not str(actor).strip():
        raise ValueError(f"{what}必须署明操作人")


@dataclass(frozen=True)
class Transition:
    """一次状态推进的可核对记录（落 `state_transition_log` 表）。"""

    item_id: str
    from_status: str
    to_status: str
    reason: str = ""
    actor: str = "系统"
    created_at: str = ""

    def as_dict(self) -> dict[str, str]:
        return {
            "条目id": self.item_id,
            "原状态": self.from_status,
            "新状态": self.to_status,
            "原因": self.reason,
            "操作人": self.actor,
            "时间": self.created_at,
        }


class ItemLifecycle:
    """状态机 + 仓储的门面：所有状态推进都必须经过 :meth:`advance`。

    仓储只落库，不判合法性；合法性在本类里判。这样「非法跃迁被拒」是
    一条**产品级不变量**，而不是散落在各调用点的 if。
    """

    def __init__(self, store) -> None:
        self._store = store

    # -- 查询 -------------------------------------------------------------
    def status_of(self, item_id: str) -> str:
        row = self._store.get(item_id)
        if row is None:
            raise KeyError(f"条目不存在：{item_id}")
        return str(row["status"])

    def allowed_targets(self, item_id: str) -> list[str]:
        return sorted(LEGAL_TRANSITIONS.get(self.status_of(item_id), frozenset()))

    # -- 推进 -------------------------------------------------------------
    def advance(
        self,
        item_id: str,
        target: str,
        *,
        reason: str = "",
        actor: str = "系统",
        created_at: str = "",
    ) -> Transition:
        """把条目推进到 ``target``；非法跃迁抛错且**不落任何库**。"""
        source = self.status_of(item_id)
        assert_transition(source, target)
        transition = Transition(
            item_id=item_id,
            from_status=source,
            to_status=target,
            reason=reason,
            actor=actor,
            created_at=created_at or utcnow(),
        )
        self._store.update_status(item_id, target)
        self._store.record_transition(transition)
        return transition

    # -- 三个高频动作 ------------------------------------------------------
    def mark_inferred(self, item_id: str, **kwargs) -> Transition:
        return self.advance(item_id, STATUS_INFERRED, **kwargs)

    def mark_pending_confirmation(self, item_id: str, **kwargs) -> Transition:
        return self.advance(item_id, STATUS_PENDING_CONFIRMATION, **kwargs)

    def mark_written_back(self, item_id: str, **kwargs) -> Transition:
        """确认闸门放行后的写回落库。由写回方在收到 200/202/409 后调用。"""
        return self.advance(item_id, STATUS_WRITTEN_BACK, **kwargs)

    def return_to_pending_confirmation(
        self, item_id: str, *, reason: str, actor: str = "系统", created_at: str = ""
    ) -> Transition | None:
        """把条目退回「待医师确认」。已经在该状态时返回 ``None``（不产生空跃迁）。

        用于凭据位不足（401/403）这类**不该重试到成功**的写回失败：条目必须
        回到人工确认的关口，而不是停在任何半推进状态。已落到终态（已回写 /
        已驳回 / 推理失败）则抛 :class:`IllegalTransition`——终态无出边，
        静默改写等于抹掉一次真实结论。
        """
        if self.status_of(item_id) == STATUS_PENDING_CONFIRMATION:
            return None
        return self.advance(
            item_id,
            STATUS_PENDING_CONFIRMATION,
            reason=reason,
            actor=actor,
            created_at=created_at,
        )

    def reject(self, item_id: str, *, reason: str, actor: str, created_at: str = "") -> Transition:
        """医师驳回。``reason`` 与 ``actor`` 均必填——驳回是临床判断，要经得起复核。"""
        _require_accounting(reason, actor, "驳回")
        return self.advance(
            item_id,
            STATUS_REJECTED,
            reason=reason,
            actor=actor,
            created_at=created_at,
        )

    def mark_failed(
        self, item_id: str, *, reason: str, actor: str = "系统", created_at: str = ""
    ) -> Transition:
        _require_accounting(reason, actor, "失败登记")
        return self.advance(
            item_id,
            STATUS_STOW_FAILED,
            reason=reason,
            actor=actor,
            created_at=created_at,
        )


def validate_chain(states: Iterable[str]) -> list[str]:
    """校验一整条状态序列是否合法，返回原序列；非法处在 :class:`IllegalTransition` 指出。

    用于批量回放审计轨迹（例如从日志重建一条条目的历史）。
    """
    chain = list(states)
    for src, dst in zip(chain, chain[1:]):
        assert_transition(src, dst)
    return chain


__all__ = [
    "STATES",
    "TERMINAL_STATES",
    "LEGAL_TRANSITIONS",
    "STATUS_PENDING_PAIR",
    "STATUS_INFERRED",
    "STATUS_REJECTED",
    "STATUS_PENDING_CONFIRMATION",
    "STATUS_WRITTEN_BACK",
    "STATUS_STOW_FAILED",
    "REJECTION_REASONS",
    "REJECT_OUT_OF_ORDER",
    "REJECT_SELF",
    "REJECT_SOURCE_UNDECLARED",
    "REJECT_SOURCE_UNKNOWN",
    "REJECT_TERMINAL",
    "IllegalTransition",
    "ItemLifecycle",
    "Transition",
    "assert_transition",
    "can_transition",
    "is_known_status",
    "reachable_from",
    "rejection_reason",
    "utcnow",
    "validate_chain",
]