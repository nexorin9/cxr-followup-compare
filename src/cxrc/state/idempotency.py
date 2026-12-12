"""幂等键与重复写回拦截。

幂等键 = StudyInstanceUID + SeriesInstanceUID + 工具版本（`compare-delta-x.y.z`）。

为什么是这三样、且不含患者身份：
- **StudyInstanceUID + SeriesInstanceUID** 唯一标识「哪一次检查的哪一序列」，
  也就是一条对比结论的对象。同一序列重跑就是同一条结论，不该产生第二份。
- **工具版本** 让算法升级后能自然分代：比较口径变了就是新结论，应当重新
  推理并写回，而不是被旧版本的幂等键悄悄吞掉。
- **绝不进 PatientID**：患者身份不落库，也不进哈希种子。同一患者的两次不同
  检查必须算出不同的键——键里放身份会让「一人一份」的直觉把两次检查合并掉。

拦截点分两层，两层都必须有：

1. **出站前**：``find_writeback(key)`` 命中即返回「已写回」，**一个字节都不发**。
   这是主防线——重复推理最容易出的事故是对同一次检查连推两份 SR 到 PACS，
   放射工作站上就会出现两份结论，医师无从判断哪份为准。
2. **落库时**：``writeback_ledger.idempotency_key`` 上的 UNIQUE 约束兜底。
   即使两个进程并发写回（各自都没查到对方的台账行），数据库层也只允许一行，
   落败方拿到 False 并按「已写回」处理，**已落定的原记录绝不覆盖**。
   唯一例外是同一键上**先前那次没写成**（401/403/400/5xx）：后来真的写成了
   就必须把那一行升级为落定事实，否则台账会继续说「没写过」，下一次出站
   就又过去了——升级规则见 :meth:`cxrc.state.db.ItemStore._promote_unsettled_row`。

「重复推理」在本模块指同一幂等键的第二次及以后的写回请求：推理本身可以重跑
（读像素、算差值都是无副作用的），但**写回必须只发生一次**。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..dicomweb.stow import (
    STOW_AUTH_FAILED,
    STOW_DUPLICATE,
    STOW_FORBIDDEN,
    StowResult,
)
from .concurrency import keyed_guard
from .db import SETTLED_RESULT_CODES as _SETTLED_RESULT_CODES
from .lifecycle import (
    STATUS_PENDING_CONFIRMATION,
    STATUS_STOW_FAILED,
    STATUS_WRITTEN_BACK,
    ItemLifecycle,
    utcnow,
)

#: 幂等键的组成说明（写进审计与 README，不含任何患者身份）
IDEMPOTENCY_PARTS: tuple[str, ...] = ("StudyInstanceUID", "SeriesInstanceUID", "工具版本")

#: 分隔符。选 `|` 是因为 DICOM UID 本身不含竖线，键不会被歧义切分。
KEY_SEPARATOR = "|"

#: 已落定的结果码（200/202/409 判重）：台账里出现它们就意味着「**这份结论已经
#: 写进 PACS**」，后续同键请求一律不出站。定义在 :mod:`cxrc.state.db`——
#: 台账的语义由写台账的那层说了算，这里只做引用，避免两处各写一份而悄悄跑偏。
#:
#: 凭据位不足（401/403）、报文被拒（400）、对端故障（5xx）**不**落定：它们记的
#: 是「这一次没写成」。台账留痕是为了排障与审计，不是为了把失败钉死成终局——
#: 凭据补齐后必须能再写一次，否则一次 401 就把这条结论永久判死，医师在界面上
#: 再也看不到「重试」入口。
SETTLED_RESULT_CODES = _SETTLED_RESULT_CODES

#: 权限类结果码。这两类**禁止重试**：对端不会因为多发几次就放行，重试只会
#: 在审计里堆出多条无意义的失败记录，也可能触发对端的锁定策略。
NO_RETRY_RESULT_CODES: frozenset[str] = frozenset({STOW_AUTH_FAILED, STOW_FORBIDDEN})


def is_settled_writeback(row) -> bool:
    """台账行是否代表「SR 已写进 PACS」。

    未知/空结果码一律按**未落定**处理：宁可多出站一次（幂等键会兜住落库），
    也不能因为不认识一个码就把已写回的结论当成没写过。
    """
    if row is None:
        return False
    return str(row["result_code"]) in SETTLED_RESULT_CODES


def compute_idempotency_key(
    now_study_uid: str,
    now_series_uid: str,
    tool_version: str,
) -> str:
    """计算幂等键。三个部分缺一不可，任一为空即报错（宁可失败也不猜）。"""
    for name, value in (
        ("StudyInstanceUID", now_study_uid),
        ("SeriesInstanceUID", now_series_uid),
        ("工具版本", tool_version),
    ):
        if not str(value).strip():
            raise ValueError(f"幂等键组成项 {name} 为空，拒绝生成可能撞车的键")
    return KEY_SEPARATOR.join([now_study_uid, now_series_uid, tool_version])


def split_idempotency_key(idempotency_key: str) -> tuple[str, str, str]:
    """拆回三元组。格式不符即报错——键是审计凭据，不接受「差不多能拆」。"""
    parts = idempotency_key.split(KEY_SEPARATOR)
    if len(parts) != 3:
        raise ValueError(
            f"幂等键格式应为 StudyInstanceUID{KEY_SEPARATOR}SeriesInstanceUID"
            f"{KEY_SEPARATOR}工具版本，收到 {len(parts)} 段"
        )
    return parts[0], parts[1], parts[2]


def key_matches(item_idempotency_key: str, tool_version: str) -> bool:
    """同一条对比结论在**同一工具版本**下才算幂等命中。"""
    try:
        _, _, version = split_idempotency_key(item_idempotency_key)
    except ValueError:
        return False
    return version == tool_version


@dataclass(frozen=True)
class WritebackOutcome:
    """一次写回尝试的可核对结论。"""

    #: 本次是否真的发出了出站请求
    sent: bool
    #: 命中的幂等原因：`"首次写回"` / `"幂等命中，跳过出站"` / `"对端判重"` 等
    reason: str
    item_status: str
    result_code: str = ""
    http_status: int | None = None
    #: 本次及历史累计的出站调用次数（服务端记录的真实收发次数）
    outbound_attempts: int = 0
    #: 本次落定的 SR 实例 UID。幂等短路时返回**首次**写入的那一个，
    #: 让调用方拿到的始终是 PACS 上真实存在的那份实例，而不是本次要发的那份。
    sop_instance_uid: str = ""
    #: 对端返回原文（首次写入时截断留存的）。排障时信息科要看的就是这一句。
    peer_message: str = ""
    #: 首次写入的时间戳；幂等短路时原样回放，界面据此显示「已于 X 写回」
    receipted_at: str = ""
    #: 结论是否来自幂等拦截 / 对端判重（而非本次真的出站）
    idempotent_hit: bool = False
    #: 本次失败**禁止重试**（401/403）。调用方不得据此发起重发。
    retry_forbidden: bool = False
    #: 本次失败是否已把条目显式退回「待医师确认」或推入「推理失败」
    rolled_back: bool = False
    #: 写回失败留痕行 id（``writeback_failure.failure_id``），供界面跳转排障
    failure_id: str = ""
    stow: StowResult | None = None

    @property
    def skipped(self) -> bool:
        return not self.sent

    @property
    def settled(self) -> bool:
        """SR 是否已确定写进 PACS（幂等回放原回执时同样为 True）。"""
        return self.result_code in SETTLED_RESULT_CODES

    def as_dict(self) -> dict[str, object]:
        return {
            "已出站": self.sent,
            "原因": self.reason,
            "条目状态": self.item_status,
            "结果码": self.result_code,
            "HTTP状态": self.http_status,
            "出站次数": self.outbound_attempts,
            "SR实例UID": self.sop_instance_uid,
            "对端消息": self.peer_message,
            "回执时间": self.receipted_at,
            "幂等命中": self.idempotent_hit,
            "禁止重试": self.retry_forbidden,
            "已回退": self.rolled_back,
            "失败留痕id": self.failure_id,
        }


class IdempotentWriteback:
    """把「幂等判定 + 出站 STOW-RS + 落台账 + 推进状态」串成一个动作。

    调用方（写回服务、CLI recompute、后续任务的确认接口）只调 :meth:`run`，
    不需要自己记得先查台账——重复写回的防线因此不会因为漏掉某处判重而失效。
    """

    def __init__(self, store, *, lifecycle: ItemLifecycle | None = None) -> None:
        self._store = store
        self._lifecycle = lifecycle or ItemLifecycle(store)

    def run(
        self,
        *,
        item_id: str,
        study_instance_uid: str,
        sop_instance_uid: str,
        idempotency_key: str,
        client,
        sr,
        confirmed_by: str = "",
        confirmed_at: str = "",
    ) -> WritebackOutcome:
        """确认放行后把 SR 写回 PACS。同一幂等键第二次起**不出站**。

        「查台账 → 出站 → 落台账」整段在**同一把按幂等键的进程内互斥锁**内串行：
        单看这三行 check-then-act，8 个线程同时确认同一条结论时它们可能都查到
        「没写过」，然后各发一次 STOW——PACS 里就是 8 份同实例 SR。加锁后后到的
        线程排队，进临界区时台账里已经有那一行，直接回放，一个字节都不发。

        跨进程的那条路靠台账的 UNIQUE 约束兜底（见模块头注释第 2 层），
        本锁只承诺本进程内不重发——不假装能锁住另一台机器。
        """
        with keyed_guard(idempotency_key):
            return self._run_guarded(
                item_id=item_id,
                study_instance_uid=study_instance_uid,
                sop_instance_uid=sop_instance_uid,
                idempotency_key=idempotency_key,
                client=client,
                sr=sr,
                confirmed_by=confirmed_by,
                confirmed_at=confirmed_at,
            )

    def _run_guarded(
        self,
        *,
        item_id: str,
        study_instance_uid: str,
        sop_instance_uid: str,
        idempotency_key: str,
        client,
        sr,
        confirmed_by: str = "",
        confirmed_at: str = "",
    ) -> WritebackOutcome:
        """临界区内的实际写回流程（调用方已持键锁，不必重复加）。"""
        existing = self._store.find_writeback(idempotency_key)
        if is_settled_writeback(existing):
            # 第一层防线：台账里已有一行「确实写进去了」，直接回放原回执，一个字节都不发
            return self._replay(item_id, existing)

        result = client.store_report(study_instance_uid, sr)
        written_at = utcnow()

        if result.accepted:
            # 409 幂等命中同样视为已写回，但台账里记的出站次数是本次真实值。
            # 第二层防线：record_writeback 返回 False 说明并发进程已先落了同一键，
            # 此时以**台账里的原记录**为准，绝不覆盖。
            recorded = self._store.record_writeback(
                idempotency_key=idempotency_key,
                item_id=item_id,
                study_instance_uid=study_instance_uid,
                sop_instance_uid=sop_instance_uid,
                result_code=result.result_code,
                http_status=result.http_status,
                outbound_attempts=result.attempts,
                peer_message=result.detail,
                receipted_at=written_at,
                confirmed_by=confirmed_by,
                confirmed_at=confirmed_at,
                written_at=written_at,
            )
            if not recorded:
                winner = self._store.find_writeback(idempotency_key)
                if is_settled_writeback(winner):
                    self._lifecycle.advance(
                        item_id,
                        STATUS_WRITTEN_BACK,
                        reason="并发写回：台账已有首次回执，按该回执为准",
                        actor=confirmed_by or "系统",
                    )
                    return self._replay(item_id, winner, reason="并发写回命中，回放原回执")
            duplicate = result.result_code == STOW_DUPLICATE
            self._lifecycle.advance(
                item_id,
                STATUS_WRITTEN_BACK,
                reason=(
                    "STOW-RS 409 判重：该实例已入库，不重发"
                    if duplicate
                    else f"STOW-RS {result.result_code}"
                ),
                actor=confirmed_by or "系统",
            )
            return WritebackOutcome(
                sent=True,
                reason="对端判重（409），按已写回" if duplicate else "首次写回",
                item_status=STATUS_WRITTEN_BACK,
                result_code=result.result_code,
                http_status=result.http_status,
                outbound_attempts=result.attempts,
                sop_instance_uid=sop_instance_uid,
                peer_message=result.detail,
                receipted_at=written_at,
                idempotent_hit=duplicate,
                stow=result,
            )

        # 未受理：落一条台账（记录这次**没有**写成功），再走统一失败回退。
        # 这行台账不参与幂等拦截——见 SETTLED_RESULT_CODES 的说明：
        # 一次 401/503 是「这次没写成」，不是「这条结论作废」。
        self._store.record_writeback(
            idempotency_key=idempotency_key,
            item_id=item_id,
            study_instance_uid=study_instance_uid,
            sop_instance_uid=sop_instance_uid,
            result_code=result.result_code,
            http_status=result.http_status,
            outbound_attempts=result.attempts,
            peer_message=result.detail,
            receipted_at=written_at,
            confirmed_by=confirmed_by,
            confirmed_at=confirmed_at,
            written_at=written_at,
        )
        rolled_back, failure_id = self._rollback_after_failure(
            item_id=item_id,
            idempotency_key=idempotency_key,
            study_instance_uid=study_instance_uid,
            result=result,
            actor=confirmed_by or "系统",
            created_at=written_at,
        )
        return WritebackOutcome(
            sent=True,
            reason=(
                f"未受理：{result.result_code}（禁止重试）"
                if result.result_code in NO_RETRY_RESULT_CODES
                else f"未受理：{result.result_code}"
            ),
            item_status=result.next_status or STATUS_PENDING_CONFIRMATION,
            result_code=result.result_code,
            http_status=result.http_status,
            outbound_attempts=result.attempts,
            sop_instance_uid=sop_instance_uid,
            peer_message=result.detail,
            receipted_at=written_at,
            retry_forbidden=result.result_code in NO_RETRY_RESULT_CODES,
            rolled_back=rolled_back,
            failure_id=failure_id,
            stow=result,
        )

    def _rollback_after_failure(
        self,
        *,
        item_id: str,
        idempotency_key: str,
        study_instance_uid: str,
        result: StowResult,
        actor: str,
        created_at: str,
    ) -> tuple[bool, str]:
        """写回未受理后的统一失败回退：退状态 + 留失败原因，返回（是否发生回退, 留痕 id）。

        三条不变量在这里守住：

        1. **不得把失败当成功**：非受理结果一律不出「已回写」，条目绝不留在
           待确认以外的任何"看起来完成"的状态。
        2. **不得静默改数据**：回退只动 ``difference_item.status`` 这一列。
           结构化差异结论（summary / verdict / delta_score / 窗宽窗位）与
           ``confirmation_record`` 里医师的原始结论、终稿结论、署名人**一个字节
           都不碰**——医师已经看过并确认过的东西，失败重试不该让它变形。
        3. **失败必须留原因与响应码**：写一行 ``writeback_failure``，含结果码、
           HTTP 响应码、对端原文、出站次数与回退前后的状态。界面把这一行直接
           回显给医师，「为什么又要确认一次」当场有答案，不必去翻服务器日志。

        回退去向按 :data:`~cxrc.dicomweb.stow.RESPONSE_CONTRACT` 的七行契约：
        5xx（对端故障，可重试）→ 推理失败；其余（400 报文被拒 / 401 / 403 等）→
        退回待医师确认，凭据或报文修好后医师重新点确认即可，不必重建条目。
        """
        status_before = self._lifecycle.status_of(item_id)
        if result.result_code in NO_RETRY_RESULT_CODES:
            # 权限类失败：显式退回「待医师确认」。此处**不做任何重试**——
            # 对端不会因为多发几次就放行，重发只会污染审计并可能触发锁定。
            self._lifecycle.return_to_pending_confirmation(
                item_id,
                reason=f"STOW-RS {result.result_code}（{result.http_status}）：权限不足，禁止重试",
                actor=actor,
                created_at=created_at,
            )
        elif result.retryable and result.next_status == STATUS_STOW_FAILED:
            self._lifecycle.advance(
                item_id,
                STATUS_STOW_FAILED,
                reason=f"STOW-RS {result.result_code}（{result.http_status}）：对端故障，可重试",
                actor=actor,
                created_at=created_at,
            )
        else:
            # 报文被拒（400）与其它 4xx：条目退回待确认。多数情况下它本来就
            # 在待确认，return_to_pending_confirmation 不写空跃迁，状态轨迹
            # 只留下真实的移动，不留「原地踏一步」。
            self._lifecycle.return_to_pending_confirmation(
                item_id,
                reason=f"STOW-RS {result.result_code}（{result.http_status}）：报文未受理，退回待确认",
                actor=actor,
                created_at=created_at,
            )
        status_after = self._lifecycle.status_of(item_id)
        failure_id = self._store.record_writeback_failure(
            item_id=item_id,
            result_code=result.result_code,
            http_status=result.http_status,
            idempotency_key=idempotency_key,
            study_instance_uid=study_instance_uid,
            peer_message=result.detail,
            outbound_attempts=result.attempts,
            retryable=bool(result.retryable),
            item_status_before=status_before,
            item_status_after=status_after,
            rolled_back=status_after != status_before,
            created_at=created_at,
        )
        return status_after != status_before, failure_id

    @staticmethod
    def _replay(item_id: str, row, *, reason: str = "幂等命中，跳过出站") -> WritebackOutcome:
        """把台账里的原回执原样回放给调用方。

        回放的是**首次写入时**的响应码、对端消息、SR 实例 UID 与时间戳——
        调用方（界面、审计导出）据此看到的始终是 PACS 上真实存在的那一份，
        而不是本次没能发出的那份。
        """
        return WritebackOutcome(
            sent=False,
            reason=reason,
            item_status=STATUS_WRITTEN_BACK,
            result_code=str(row["result_code"]),
            http_status=row["http_status"],
            outbound_attempts=int(row["outbound_attempts"]),
            sop_instance_uid=str(row.get("sop_instance_uid") or ""),
            peer_message=str(row.get("peer_message") or ""),
            receipted_at=str(row.get("receipted_at") or row.get("written_at") or ""),
            idempotent_hit=True,
            retry_forbidden=True,
        )


__all__ = [
    "IDEMPOTENCY_PARTS",
    "KEY_SEPARATOR",
    "NO_RETRY_RESULT_CODES",
    "SETTLED_RESULT_CODES",
    "IdempotentWriteback",
    "WritebackOutcome",
    "compute_idempotency_key",
    "is_settled_writeback",
    "key_matches",
    "split_idempotency_key",
]