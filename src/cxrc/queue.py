"""工作队列：按检查号去重，同一检查号只编排一次。

面板上的「开始对比」经常被点两下——医师不确定第一次到底提交成功没有，
于是再点一次；同一批里也常混着同一次复查的两条记录（一次随访、一次复评）。
两种情况下重跑一次编排的代价都不小：召回、取帧、差异条目要几秒，PACS 侧还会
留下一串读日志，让信息科排查时误以为系统在轮询。因此队列按**检查号**收口：

1. **已完成复用**：检查号已完成且结果还在复用窗口内 → 直接交回原结果，一次
   编排都不发（:attr:`QueueOutcome.replayed` 为 True）。
2. **在途共享**：同检查号并发进来 → 后到的线程挂到同一次编排上等它结束，共享
   同一个结果（:attr:`QueueOutcome.shared` 为 True）。没有「直接丢给用户一句
   正在处理」这条路——面板上第二次点击期望的是结论，不是错误。
3. **失败不复用**：编排抛异常就整条作废，结果不进复用窗口，下一次提交重新编排。
   半截结论比没有结论更危险。

去重键是**检查号**，不是幂等键：幂等键含序列 UID，要召回之后才知道，按它去重
等于没去重（两个线程各自查到不同空值）。检查号在一轮复查内唯一，正好是「同
一件事」的粒度。粒度略粗的代价是同一检查号下换了一组 StudyInstanceUID 的重跑
也会被复用；那种情况由台账层的幂等键兜底，不会算错，只是不省那几秒。
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any, Callable, Generic, TypeVar

from .state.concurrency import keyed_guard

T = TypeVar("T")

#: 复用窗口默认保留多少个已完成检查号。只留最近的一批：更早的检查号医师早忘了，
#: 留着纯属占内存，真要复算一次也不亏那几秒。
DEFAULT_MAX_RESULTS = 128


@dataclass(frozen=True)
class QueueOutcome(Generic[T]):
    """一次提交的凭据：结果 + 它是怎么来的。"""

    accession_no: str
    result: T
    #: 结果来自已完成任务复用（本次没有编排）
    replayed: bool = False
    #: 与另一个并发提交共享同一次编排
    shared: bool = False
    #: 该检查号至今**实际编排**的次数。正常应恒为 1；重复提交只会让它更大，
    #: 失败重试才会（失败不入复用窗口，计为新一次编排）。
    orchestrations: int = 1
    completed_at: float = 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "accession_no": self.accession_no,
            "replayed": self.replayed,
            "shared": self.shared,
            "orchestrations": self.orchestrations,
            "completed_at": self.completed_at,
        }


@dataclass
class _Slot:
    """同检查号的一次在途编排。

    这里**不记谁是发起者**：槽位是共享的，把 owner 标在槽上会让后到的线程也
    读到 ``owner=True`` 而各自跑一遍。「谁发起」是**本次提交**的属性，
    只存在于 :meth:`submit` 的栈上。
    """

    done: bool = False
    result: QueueOutcome[Any] | None = None
    error: BaseException | None = None


class AccessionWorkQueue:
    """按检查号去重的进程内工作队列。

    进程内单例即可：真正跨进程的去重由台账幂等键与数据库唯一约束兜底
    （见 :mod:`cxrc.state.concurrency`），这里解决的是「同一次点击被重复受理」
    这类更靠前的问题——它在编排**发起前**就把重复挡掉，因此省下的是完整的一次
    QIDO/WADO 往返，而不只是重复写一行台账。
    """

    def __init__(self, *, max_results: int = DEFAULT_MAX_RESULTS) -> None:
        if max_results < 1:
            raise ValueError("max_results 至少为 1")
        self._max_results = max_results
        self._cond = threading.Condition()
        self._inflight: dict[str, _Slot] = {}
        self._results: "OrderedDict[str, QueueOutcome[Any]]" = OrderedDict()
        self._orchestrations: dict[str, int] = {}
        self._submitted = 0
        self._reused = 0

    # -- 提交 ---------------------------------------------------------------
    def submit(self, accession_no: str, job: Callable[[], T]) -> QueueOutcome[T]:
        """提交一次编排；同检查号已有结果就复用，有在途就等它。"""
        key = _normalize(accession_no)
        with self._cond:
            self._submitted += 1
            cached = self._results.get(key)
            if cached is not None:
                # 命中复用：把最近使用挪到队尾（LRU），编排计数**不变**
                self._results.move_to_end(key)
                self._reused += 1
                return replace(cached, result=cached.result, replayed=True, shared=False)
            slot = self._inflight.get(key)
            # 归属判定只发生一次：拿到空槽的这次提交负责跑，其余挂上去等
            is_owner = slot is None
            if is_owner:
                slot = _Slot()
                self._inflight[key] = slot

        if not is_owner:
            return self._await(key, slot)

        # 同一检查号再叠一层进程内互斥：跨调用方（面板线程与 CLI 跑批）共用队列
        # 实例时也不会同时发起两次编排。
        try:
            with keyed_guard(f"queue|{key}"):
                value = job()
        except BaseException as exc:  # 失败结果不入复用窗口，下次重新编排
            with self._cond:
                slot.error = exc
                slot.done = True
                self._inflight.pop(key, None)
                self._cond.notify_all()
            raise
        return self._finish(key, slot, value)

    def _await(self, key: str, slot: _Slot) -> QueueOutcome[Any]:
        """等同检查号的那次编排结束，共享它的结果。"""
        with self._cond:
            while not slot.done:
                self._cond.wait()
            if slot.error is not None:
                raise slot.error
            assert slot.result is not None  # done 为 True 时必有结果或异常
            return replace(slot.result, result=slot.result.result, shared=True)

    def _finish(self, key: str, slot: _Slot, value: Any) -> QueueOutcome[Any]:
        outcome = QueueOutcome(
            accession_no=key,
            result=value,
            replayed=False,
            shared=False,
            orchestrations=self._bump(key),
            completed_at=time.time(),
        )
        with self._cond:
            self._results[key] = outcome
            self._results.move_to_end(key)
            while len(self._results) > self._max_results:
                self._results.popitem(last=False)
            slot.result = outcome
            slot.done = True
            self._inflight.pop(key, None)
            self._cond.notify_all()
        return outcome

    def _bump(self, key: str) -> int:
        with keyed_guard(f"queue-count|{key}"):
            count = self._orchestrations.get(key, 0) + 1
            self._orchestrations[key] = count
            return count

    # -- 查询 ---------------------------------------------------------------
    def orchestrations(self, accession_no: str) -> int:
        """该检查号实际编排过几次。测试与运维面板用它核对「有没有被跑重」。"""
        with self._cond:
            return self._orchestrations.get(_normalize(accession_no), 0)

    def cached(self, accession_no: str) -> bool:
        """该检查号的结果当前是否仍在复用窗口内。"""
        with self._cond:
            return _normalize(accession_no) in self._results

    def inflight(self) -> int:
        with self._cond:
            return len(self._inflight)

    def stats(self) -> dict[str, object]:
        """队列快照，供 ``/healthz`` 与排障使用。"""
        with self._cond:
            return {
                "submitted": self._submitted,
                "reused": self._reused,
                "inflight": len(self._inflight),
                "cached": len(self._results),
                "max_results": self._max_results,
            }

    def clear(self) -> None:
        """丢弃复用窗口与编排计数。**仅供测试隔离**，产品路径不调用。"""
        with self._cond:
            self._results.clear()
            self._orchestrations.clear()
            self._submitted = 0
            self._reused = 0
            self._cond.notify_all()


def _normalize(accession_no: str) -> str:
    key = str(accession_no or "").strip()
    if not key:
        raise ValueError("检查号为空，拒绝入队：空键会把去重范围放大到全院")
    return key


__all__ = [
    "DEFAULT_MAX_RESULTS",
    "AccessionWorkQueue",
    "QueueOutcome",
]