"""M5 医师确认门禁：未确认的条目不许进入写回报文。

结构化差异提示**不是诊断结论**。本模块是「模型输出 → PACS 里的 SR」这条
路上唯一的闸门，规则只有一句：**只有医师签过字的条目才会被装进报文。**

三个动作（放射科医师在工作站上逐条点）：

| 动作   | 落库             | 条目状态         | 能否进报文 |
|--------|------------------|------------------|------------|
| 确认   | ``action=确认``  | 留在待医师确认   | ✅          |
| 改写   | ``action=改写``  | 留在待医师确认   | ✅（用改写后的文字）|
| 否掉   | ``action=否掉``  | → 已驳回（终态） | ❌          |

为什么「确认」不推进状态：状态机里待医师确认的合法去向只有已回写 / 已驳回 /
推理失败三条，「已确认」不是一个独立状态——**确认是一次带署名的动作，写回才是
状态迁移**。这样「医师点过确认但对端 401 没写成功」时条目仍留在待确认，医师
补齐凭据后重试即可，不会出现一个「已确认却没落进 PACS」的悬空状态。

**改写保留原文**：``original_summary`` 存模型原话、``final_summary`` 存医师改写
后的话，两者都落库。日后复核「机器为什么这么判、医师为什么改」，靠的就是这两列，
只有改写后的文字会进 SR。

门禁判定看的是**最后一次**确认动作，不是「历史上有没有确认过」。医师先确认
又改主意否掉时，条目必须被挡在报文外——这是 :meth:`ItemStore.last_confirmation`
按写入顺序倒序取第一条的原因。

本模块只负责「谁能进报文」与「报文里写什么文字」，**不发出站请求**：写回由
:class:`cxrc.state.idempotency.IdempotentWriteback` 执行。两者分开，门禁就能在
不碰网络的前提下被完整测试。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from ..compare.delta import STATUS_PENDING_CONFIRMATION, DifferenceItem
from .db import ItemStore
from .lifecycle import STATUS_REJECTED, ItemLifecycle, utcnow

# ---------------------------------------------------------------------------
# 三个动作
# ---------------------------------------------------------------------------

#: 医师逐条确认：采纳模型结论，原文原样进报文
ACTION_CONFIRM = "确认"
#: 医师改写：采纳结论但改写复核提示语，原文与改写后文字都留痕
ACTION_REWRITE = "改写"
#: 医师否掉：不采纳，条目终止，永不进报文
ACTION_REJECT = "否掉"

ACTIONS: tuple[str, ...] = (ACTION_CONFIRM, ACTION_REWRITE, ACTION_REJECT)

#: 放行报文的动作集合。「否掉」不在其中。
RELEASING_ACTIONS: frozenset[str] = frozenset({ACTION_CONFIRM, ACTION_REWRITE})


class ConfirmationRequired(ValueError):
    """条目未经医师确认就想进报文。带 ``item_id`` / ``reason`` 供接口回显。"""

    def __init__(self, item_id: str, reason: str) -> None:
        super().__init__(f"条目 {item_id} 不允许进入写回报文：{reason}")
        self.item_id = item_id
        self.reason = reason


class BatchNotReleased(ConfirmationRequired):
    """整批写回被拒：**任一条**未确认即拒绝本次写回，不做部分放行。

    与 :meth:`ConfirmationGate.select_confirmed` 是两种明确不同的口径：

    - ``select_confirmed`` 是**过滤**——把没签过字的挑出去，剩下的照发（医师
      「只发这两条」的场景）。
    - ``assert_batch_releasable`` 是**拒绝**——医师点了「全部写回」，只要清单里
      有一条没过门禁，整批都不发，并且把每条挡住的原因原样回显，避免发出去一份
      缺了 3 条的 SR 却让医师以为全发出去了。

    ``blocked`` 是「条目 id → 挡住原因」，界面据此把未确认的行标红。
    """

    def __init__(self, blocked: dict[str, str]) -> None:
        first_id, first_reason = next(iter(blocked.items()))
        super().__init__(first_id, f"整批拒绝写回：共 {len(blocked)} 条未过门禁")
        self.blocked = dict(blocked)
        self.reason = f"共 {len(blocked)} 条未过门禁，首条 {first_id}：{first_reason}"


@dataclass(frozen=True)
class ConfirmationAction:
    """一次医师动作的可核对留痕（落 ``confirmation_record`` 表）。"""

    item_id: str
    action: str
    #: 模型原话（确认时即最终文字；改写时与 final_summary 不同）
    original_summary: str = ""
    #: 最终签发的文字。确认时等于 original_summary；改写时为医师改写后的版本
    final_summary: str = ""
    actor: str = ""
    reason: str = ""
    created_at: str = ""
    confirm_id: str = ""

    def as_dict(self) -> dict[str, str]:
        return {
            "条目id": self.item_id,
            "动作": self.action,
            "模型原文": self.original_summary,
            "定稿文字": self.final_summary,
            "操作人": self.actor,
            "说明": self.reason,
            "时间": self.created_at,
        }


@dataclass(frozen=True)
class PayloadEntry:
    """一个**已确认**条目在写回报文里的位置：装什么、写什么字、谁签的。"""

    item: DifferenceItem
    #: 进入 SR 的复核提示语（改写条目取医师改写后的文字）
    description: str
    verdict: str
    confirmed_by: str
    confirmed_at: str
    action: str

    @property
    def item_id(self) -> str:
        return self.item.item_id

    @property
    def accession_no(self) -> str:
        return self.item.accession_no

    def as_dict(self) -> dict[str, object]:
        return {
            "条目id": self.item.item_id,
            "检查号": self.item.accession_no,
            "确认动作": self.action,
            "复核提示语": self.description,
            "判定": self.verdict,
            "确认人": self.confirmed_by,
            "确认时间": self.confirmed_at,
        }


def _require_actor(actor: str, what: str) -> str:
    if not str(actor).strip():
        raise ValueError(f"{what}必须署明操作人：确认动作要经得起复核")
    return str(actor).strip()


def _require_reason(reason: str, what: str) -> str:
    if not str(reason).strip():
        raise ValueError(f"{what}必须填写原因：条目进入终态后不再被任何路径推进，空原因无法复核")
    return str(reason).strip()


class ConfirmationGate:
    """医师三动作 + 写回报文门禁。业务层只调本类，不自己查表拼报文。"""

    def __init__(self, store: ItemStore, *, lifecycle: ItemLifecycle | None = None) -> None:
        self._store = store
        self._lifecycle = lifecycle or ItemLifecycle(store)

    # -- 三个动作 ---------------------------------------------------------
    def confirm(
        self, item_id: str, *, actor: str, reason: str = "", created_at: str = ""
    ) -> ConfirmationAction:
        """逐条确认。条目状态**不变**（仍待确认），确认是带署名的动作，不是迁移。

        条目若已被否掉或已回写，状态机已无出边，这里直接拒绝——不允许在终态上
        补签一次「确认」把它捞回报文。
        """
        actor = _require_actor(actor, "确认")
        item = self._require_pending(item_id)
        action = ConfirmationAction(
            item_id=item_id,
            action=ACTION_CONFIRM,
            original_summary=item.summary,
            final_summary=item.summary,
            actor=actor,
            reason=reason,
            created_at=created_at or utcnow(),
        )
        self._store.record_confirmation(action)
        return action

    def rewrite(
        self,
        item_id: str,
        *,
        actor: str,
        summary: str,
        reason: str = "",
        created_at: str = "",
    ) -> ConfirmationAction:
        """采纳结论但改写复核提示语。**模型原文与改写人同时留痕。"""
        actor = _require_actor(actor, "改写")
        if not str(summary).strip():
            raise ValueError("改写必须给出改写后的复核提示语，空文字会把原文冲掉")
        item = self._require_pending(item_id)
        action = ConfirmationAction(
            item_id=item_id,
            action=ACTION_REWRITE,
            original_summary=item.summary,
            final_summary=str(summary).strip(),
            actor=actor,
            reason=reason,
            created_at=created_at or utcnow(),
        )
        self._store.record_confirmation(action)
        return action

    def reject(
        self,
        item_id: str,
        *, actor: str, reason: str, created_at: str = ""
    ) -> ConfirmationAction:
        """否掉：结论不采纳，条目推进到「已驳回」终态，永不进报文。

        ``reason`` 与 ``actor`` 均必填——否掉同样是一次临床判断，只是方向相反。
        两者都在**留痕之前**校验：缺原因就不该在表里留下半条动作。
        """
        actor = _require_actor(actor, "否掉")
        reason = _require_reason(reason, "否掉")
        item = self._require_pending(item_id)
        action = ConfirmationAction(
            item_id=item_id,
            action=ACTION_REJECT,
            original_summary=item.summary,
            final_summary="",
            actor=actor,
            reason=reason,
            created_at=created_at or utcnow(),
        )
        self._store.record_confirmation(action)
        # 先留痕再迁移：动作与状态各留一行，事后能对着看「谁在什么时候否掉的」
        self._lifecycle.reject(
            item_id, reason=reason, actor=actor, created_at=action.created_at
        )
        return action

    # -- 门禁判定 ---------------------------------------------------------
    def last_action(self, item_id: str) -> str:
        """该条目的最后一次确认动作；从未签过字则返回空串。"""
        row = self._store.last_confirmation(item_id)
        return str(row["action"]) if row else ""

    def is_confirmed(self, item_id: str) -> bool:
        """是否允许进入写回报文。

        两条独立判据同时成立才放行：
        1. 条目状态是「待医师确认」——已驳回 / 已回写 / 推理失败一律挡住；
        2. 最后一次动作是「确认」或「改写」——否掉、或从未签过字都挡住。
        """
        if self._lifecycle.status_of(item_id) != STATUS_PENDING_CONFIRMATION:
            return False
        return self.last_action(item_id) in RELEASING_ACTIONS

    def assert_confirmed(self, item_id: str) -> None:
        """不放行即抛 :class:`ConfirmationRequired`，并说清是哪一条判据没过。"""
        if self.is_confirmed(item_id):
            return
        status = self._lifecycle.status_of(item_id)
        if status != STATUS_PENDING_CONFIRMATION:
            raise ConfirmationRequired(item_id, f"条目状态为「{status}」，不在待确认态")
        action = self.last_action(item_id)
        if not action:
            raise ConfirmationRequired(item_id, "医师尚未逐条确认")
        raise ConfirmationRequired(item_id, f"最后一次动作为「{action}」，不构成放行")

    def _require_pending(self, item_id: str) -> DifferenceItem:
        """取出条目并确认它还在待确认态；不在则先报状态再说。"""
        row = self._store.get(item_id)
        if row is None:
            raise KeyError(f"条目不存在：{item_id}")
        if str(row["status"]) != STATUS_PENDING_CONFIRMATION:
            raise ConfirmationRequired(
                item_id, f"条目状态为「{row['status']}」，只有待医师确认的条目可签"
            )
        return DifferenceItem(**{k: row[k] for k in row.keys()})

    # -- 报文装配 ---------------------------------------------------------
    def description_of(self, item: DifferenceItem) -> str:
        """条目进入 SR 的最终文字：改写条目取改写后版本，否则取模型原文。"""
        row = self._store.last_confirmation(item.item_id)
        if row and str(row["action"]) == ACTION_REWRITE:
            return str(row["final_summary"] or item.summary)
        return item.summary

    def select_confirmed(
        self, items: Iterable[DifferenceItem | str]
    ) -> list[PayloadEntry]:
        """门禁过滤：**只返回已确认条目**。未确认、已驳回的一律不进结果。

        这是写回报文前唯一该走的入口：调用方拿到的列表长度就是报文条目数，
        不需要在装配时再判一次，也就不会漏判。
        """
        entries: list[PayloadEntry] = []
        for item in items:
            resolved = item if isinstance(item, DifferenceItem) else None
            item_id = item.item_id if isinstance(item, DifferenceItem) else str(item)
            if not self.is_confirmed(item_id):
                continue
            if resolved is None:
                row = self._store.get(item_id)
                resolved = DifferenceItem(**{k: row[k] for k in row.keys()})
            row = self._store.last_confirmation(item_id)
            entries.append(
                PayloadEntry(
                    item=resolved,
                    description=self.description_of(resolved),
                    verdict=resolved.verdict,
                    confirmed_by=str(row["actor"]),
                    confirmed_at=str(row["created_at"]),
                    action=str(row["action"]),
                )
            )
        return entries

    def blocked(self, items: Iterable[DifferenceItem | str]) -> dict[str, str]:
        """返回「被挡住」的条目 → 挡住原因，供界面提示与审计回显。"""
        result: dict[str, str] = {}
        for item in items:
            item_id = item.item_id if isinstance(item, DifferenceItem) else str(item)
            if self.is_confirmed(item_id):
                continue
            try:
                self.assert_confirmed(item_id)
            except ConfirmationRequired as exc:
                result[item_id] = exc.reason
        return result

    def build_payload(self, items: Sequence[DifferenceItem]) -> list[PayloadEntry]:
        """装配写回报文条目。空列表是合法结果（一条都没确认就不该有报文）。"""
        return self.select_confirmed(items)

    # -- 整批门禁（拒绝口径）----------------------------------------------
    def assert_batch_releasable(self, items: Iterable[DifferenceItem | str]) -> None:
        """整批放行前的硬门禁：**任一条**未确认就抛 :class:`BatchNotReleased`。

        这条与 :meth:`select_confirmed` 的过滤口径互不替代。医师点「全部写回」
        时走这里：清单里混着一条没签过字的条目，整批就不发，并在
        ``exc.blocked`` 里回显每一条挡住的原因；只想发其中几条时才走过滤口径。
        """
        blocked = self.blocked(items)
        if blocked:
            raise BatchNotReleased(blocked)

    def release(self, items: Sequence[DifferenceItem]) -> list[PayloadEntry]:
        """写回报文的**唯一**放行口：先整批判定，再装配。

        任何一条没过门禁都不返回半份报文——调用方拿到的一定是可以整批发出去的
        条目集合，也就不存在「以为全发了其实少了几条」的中间态。
        """
        self.assert_batch_releasable(items)
        return self.build_payload(items)

    # -- 台账查询 ---------------------------------------------------------
    def history(self, item_id: str) -> list[ConfirmationAction]:
        """某条目的完整动作轨迹（按发生顺序），供复核与审计界面回放。

        改写条目在这里同时看得到**模型原文**与**医师改写后的文字**：哪句是机器
        说的、哪句是医师最终签的，逐条对得上。只看报文是看不出来的。
        """
        rows = self._store.list_confirmations(item_id)
        return [
            ConfirmationAction(
                item_id=str(r["item_id"]),
                action=str(r["action"]),
                original_summary=str(r["original_summary"] or ""),
                final_summary=str(r["final_summary"] or ""),
                actor=str(r["actor"] or ""),
                reason=str(r["reason"] or ""),
                created_at=str(r["created_at"] or ""),
                confirm_id=str(r["confirm_id"] or ""),
            )
            for r in rows
        ]


def gate_statuses(gate: ConfirmationGate, items: Iterable[str]) -> dict[str, bool]:
    """批量查门禁结果，键为条目 id。供接口层一次性回显每条按钮的可用性。"""
    return {item_id: gate.is_confirmed(item_id) for item_id in items}


__all__ = [
    "ACTIONS",
    "ACTION_CONFIRM",
    "ACTION_REJECT",
    "ACTION_REWRITE",
    "RELEASING_ACTIONS",
    "STATUS_REJECTED",
    "BatchNotReleased",
    "ConfirmationAction",
    "ConfirmationGate",
    "ConfirmationRequired",
    "PayloadEntry",
    "gate_statuses",
]