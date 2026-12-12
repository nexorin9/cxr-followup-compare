"""SSE 事件日志与断点续接（id 44）。

**为什么需要事件日志**：一次随访对比要出站 QIDO/WADO 跑完一组片子，浏览器与
中间代理之间的连接随时可能断（科室 Wi-Fi 抖动、nginx 读超时、笔记本合盖）。
断线之后只有两条路：整批重跑，医师会看到同一批结论**重复**推一遍；或者不重跑，
后半段结论**丢失**。事件日志把已经发出的帧按 ``id`` 留在进程内，重连时按
``Last-Event-ID`` 只补发缺的那些帧——**不丢不重**是本模块存在的唯一理由。

跑批生成器（:func:`cxrc.server.app.run_batch`）**在断线时不销毁**：它连同已留痕的
帧一起挂在 :class:`StreamRecord` 上，重连的那一次请求接着从生成器里往下取。
这既省掉一次出站往返，也保证同一次批次的 ``id`` 序列与首轮完全一致。

终态语义（与帧序列一一对应）：

======================  =====================================================
终态                    含义
======================  =====================================================
``done``                跑批正常走完，带 ``emitted`` / ``failed`` 计数
``error``（终态）        跑批中断或超时；**之后不再有任何帧**，绝不补发 ``done``
======================  =====================================================

单条对比失败仍产出**非终态** ``error``（``terminal: false``）且批次继续——那是
放射科医师要的降级（3 张片子坏 1 张，另 2 张照常给结论），与终态 ``error`` 是两件事。
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator

from .sse import EVENT_DONE, EVENT_ERROR, StreamOverflowError

__all__ = [
    "DEFAULT_MAX_EVENTS",
    "DEFAULT_MAX_STREAMS",
    "DEFAULT_TTL_SECONDS",
    "StreamEvent",
    "StreamJournal",
    "StreamOverflowError",
    "StreamRecord",
    "batch_stream_id",
]


#: 单条流最多留多少帧。随访一批是 3～50 条，留 2048 帧足够；超了不静默截断，
#: 而是转成终态 ``error``（见 :meth:`StreamRecord.append`）。
DEFAULT_MAX_EVENTS = 2048

#: 进程内最多留多少条流的日志（终态流最先被淘汰）。
DEFAULT_MAX_STREAMS = 32

#: 流的存活时长（秒）。超时未再访问的流连同帧一起释放；续接窗口之外的重连
#: 会退化成「整批重跑 + 跳过已见序号」，不会返回半截批次。
DEFAULT_TTL_SECONDS = 900.0


def batch_stream_id(specs: list[dict[str, str]]) -> str:
    """按批次内容算一个稳定 ``stream_id``。

    同一批 ``pairs`` 重发（也就是断线后重连的形态）得到同一个 id，服务端才能
    认出「这是上一次那个批次的续接」。客户端也可以自带 ``stream_id`` 覆盖它。
    """
    payload = json.dumps(specs, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class StreamEvent:
    """一条留痕的帧：``event_id`` 就是 SSE 的 ``id:``（即 ``Last-Event-ID`` 游标）。"""

    event_id: int
    name: str
    data: dict[str, Any]


class StreamRecord:
    """一次批次的事件日志 + 可续接的跑批生成器。

    线程模型：帧只在 **FastAPI 的事件循环线程** 里追加（``pull`` 由调用方经
    ``asyncio.to_thread`` 驱动同步生成器，回调仍在循环线程执行），但留一把
    ``threading.Lock`` 兜底——TestClient 会把应用跑在 portal 线程上，
    与直接调 :meth:`pull` 的测试路径并存时不至于踩到同一份列表。
    """

    def __init__(
        self,
        stream_id: str,
        factory: Callable[[], Iterator[tuple[str, Any]]],
        *,
        max_events: int = DEFAULT_MAX_EVENTS,
        start_cursor: int = 0,
    ) -> None:
        self.stream_id = stream_id
        self._factory = factory
        self._max_events = int(max_events)
        self._lock = threading.Lock()
        self._events: list[StreamEvent] = []
        self._next_id = 1
        self._terminal: str | None = None
        self._source: Iterator[tuple[str, Any]] | None = None
        self._source_done = False
        self._pumping = False
        #: 首次连接时客户端已看到的序号（>0 表示这是一次续接）
        self.start_cursor = int(start_cursor)
        self.created_at = time.monotonic()
        self.touched_at = self.created_at

    # ------------------------------------------------------------------
    # 读侧：服务端 → 浏览器
    # ------------------------------------------------------------------
    def since(self, cursor: int) -> list[StreamEvent]:
        """取 ``id > cursor`` 的帧（按 id 升序）。

        这就是「不丢不重」的落点：客户端报多少就从多少之后接着发，
        ``<= cursor`` 的帧一条都不重发。
        """
        with self._lock:
            self.touched_at = time.monotonic()
            return [event for event in self._events if event.event_id > cursor]

    def is_terminal(self) -> bool:
        """是否已经到达终态（终态帧本身也已在 ``_events`` 里）。"""
        with self._lock:
            return self._terminal is not None

    def terminal_name(self) -> str | None:
        with self._lock:
            return self._terminal

    def event_count(self) -> int:
        with self._lock:
            return len(self._events)

    # ------------------------------------------------------------------
    # 写侧：跑批 → 日志
    # ------------------------------------------------------------------
    def append(self, name: str, data: Any) -> StreamEvent:
        """留痕一帧并返回它。``done`` 一入列即置终态。"""
        with self._lock:
            if len(self._events) >= self._max_events:
                raise StreamOverflowError(f"流 {self.stream_id} 超过 {self._max_events} 帧上限")
            event = StreamEvent(self._next_id, name, dict(data) if isinstance(data, dict) else {"value": data})
            self._next_id += 1
            self._events.append(event)
            self.touched_at = time.monotonic()
            if name == EVENT_DONE:
                self._terminal = EVENT_DONE
            return event

    def append_terminal_error(self, stage: str, message: str) -> StreamEvent:
        """留痕一条**终态** ``error`` 并置终态。

        终态 error 之后不再有任何帧，尤其**不补发** ``done``：批次没有走完，
        伪造一个 ``done`` 会让界面把「失败」显示成「本批完成」。
        """
        event = self.append(EVENT_ERROR, {"terminal": True, "stage": stage, "message": message})
        with self._lock:
            self._terminal = EVENT_ERROR
        return event

    def pull(self) -> bool:
        """从跑批生成器里再取一条事件留痕；返回是否产出。

        生成器在**首次** ``pull`` 时才创建，断线不销毁——这正是续接不重跑的原因。
        生成器正常走完却没有 ``done``（理论上不该发生）时按「截断」处理：
        置终态但**不发 done**，宁可让界面停在未完成，也不谎报完成。
        """
        with self._lock:
            if self._source_done or self._terminal is not None:
                return False
            if self._source is None:
                self._source = iter(self._factory())
            source = self._source
        try:
            name, data = next(source)
        except StopIteration:
            with self._lock:
                self._source_done = True
                truncated = self._terminal is None
                if truncated:
                    self._terminal = EVENT_ERROR
            if truncated:
                self.append_terminal_error("truncated", "跑批结束但没有收到 done")
            return False
        with self._lock:
            if self._terminal is not None:
                # 静默超时掐掉的那次 pull 仍在工作线程里跑：它回来时批次已经有
                # 终态了，这条帧必须**丢弃**——终态之后不留任何帧，否则续接的
                # 客户端会在「已中断」之后又收到一条 item。
                return False
        self.append(name, data)
        return True

    # ------------------------------------------------------------------
    # 生产者归属：同一时刻只有一个连接驱动跑批
    # ------------------------------------------------------------------
    def claim_pump(self) -> bool:
        """抢跑批驱动权。已有连接在推时返回 False（后来的连接只旁听日志）。"""
        with self._lock:
            if self._pumping:
                return False
            self._pumping = True
            return True

    def release_pump(self) -> None:
        with self._lock:
            self._pumping = False

    def expired(self, *, ttl_seconds: float = DEFAULT_TTL_SECONDS, now: float | None = None) -> bool:
        moment = time.monotonic() if now is None else now
        with self._lock:
            return (moment - self.touched_at) > ttl_seconds


class StreamJournal:
    """进程内事件日志池：按 ``stream_id`` 取续接点，按容量与 TTL 淘汰。"""

    def __init__(
        self,
        *,
        max_streams: int = DEFAULT_MAX_STREAMS,
        max_events: int = DEFAULT_MAX_EVENTS,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
    ) -> None:
        self._max_streams = int(max_streams)
        self._max_events = int(max_events)
        self._ttl_seconds = float(ttl_seconds)
        self._lock = threading.Lock()
        self._records: dict[str, StreamRecord] = {}

    def open(
        self,
        stream_id: str,
        factory: Callable[[], Iterator[tuple[str, Any]]],
        *,
        start_cursor: int = 0,
    ) -> tuple[StreamRecord, bool]:
        """取（或建）一条流日志。返回 ``(记录, 是否新建)``。

        ``start_cursor`` 只在**新建**时生效：它告诉记录「客户端已经看到这么多帧」，
        续接那一轮直接从那里往后取；已存在的记录则一律以客户端本次报来的
        ``Last-Event-ID`` 为准。
        """
        self._evict()
        with self._lock:
            record = self._records.get(stream_id)
            if record is not None:
                record.touched_at = time.monotonic()
                return record, False
            record = StreamRecord(stream_id, factory, max_events=self._max_events, start_cursor=start_cursor)
            self._records[stream_id] = record
            return record, True

    def get(self, stream_id: str) -> StreamRecord | None:
        with self._lock:
            return self._records.get(stream_id)

    def drop(self, stream_id: str) -> None:
        with self._lock:
            self._records.pop(stream_id, None)

    def _evict(self) -> None:
        """先淘汰过期流与超量的终态流；**在途**的流不淘汰（正在推）。"""
        now = time.monotonic()
        with self._lock:
            stale = [
                key
                for key, record in self._records.items()
                if record.expired(ttl_seconds=self._ttl_seconds, now=now) and not record.is_terminal()
            ]
            for key in stale:
                self._records.pop(key, None)
            terminal = sorted(
                (r for r in self._records.values() if r.is_terminal()),
                key=lambda r: r.touched_at,
            )
            overflow = len(self._records) - self._max_streams
            for record in terminal[: max(0, overflow)]:
                self._records.pop(record.stream_id, None)
