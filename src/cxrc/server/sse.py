"""SSE 事件编码与流式迭代。

事件协议（``text/event-stream``）：

======================  ====================================================
事件名                   含义
======================  ====================================================
``item``                一条差异条目推理完成并落库；``data`` 为条目公开字段
``error``               某一条推理失败，批次**继续**（其余条目照常推）
``done``                整批结束；``data`` 带 ``emitted`` / ``failed`` 计数
======================  ====================================================

每条事件都带单调递增的 ``id:``（即 SSE 的 ``Last-Event-ID`` 游标）。id 44 的断点
续接在 :mod:`cxrc.server.journal` 里实现：事件先按 id 留痕，再从留痕处续发，
所以「不丢不重」由日志保证，而不是由这里的编码保证。

**两类 error 必须分清**（这一层最容易埋雷）：

- **非终态 error**（``terminal: false``）：某一条对比失败，批次**继续**。一次随访
  对比里 3 张片子中 1 张取帧失败，放射科医师仍需要看到另外 2 张的结论。
- **终态 error**（``terminal: true``）：整批中断或等待超时，**之后没有任何帧，
  绝不补发 done**。批次没走完却发 done，界面会把「失败」显示成「本批完成」。
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, AsyncIterator, AsyncIterable, Callable, Iterable, Mapping

#: 事件循环轮询间隔（秒）。事件日志用轮询而非 ``asyncio.Event``：日志可能被
#: 另一个连接（甚至另一个事件循环，TestClient 就是）驱动，跨循环的 Event 会直接
#: 抛 ``RuntimeError``。20ms 的轮询在本地服务上感知不到延迟。
POLL_SECONDS = 0.02

#: 两次事件之间允许的最大静默（秒）。超过即判定跑批卡死，落一条终态 error。
DEFAULT_IDLE_TIMEOUT_SECONDS = 120.0

#: SSE 媒体类型（**必须**是它，浏览器 EventSource 才肯收）
SSE_MEDIA_TYPE = "text/event-stream"

#: 事件名
EVENT_ITEM = "item"
EVENT_ERROR = "error"
EVENT_DONE = "done"

#: 兼容别名（tests 与调用方按短名引用）
ITEM = EVENT_ITEM
DONE = EVENT_DONE

#: 心跳注释间隔（秒）。超过该间隔没有事件时发一行 ``: keep-alive``，
#: 防止科室侧代理把闲置连接掐掉。
HEARTBEAT_SECONDS = 15.0


class ServiceNotReadyError(RuntimeError):
    """服务尚未完成装配（config 未注入或依赖未就绪）。"""


class StreamOverflowError(RuntimeError):
    """一条流的留痕帧数超上限；转成终态 error，**不静默截断**。

    定义在本模块（而不是 :mod:`cxrc.server.journal`）是为了让事件日志能
    ``from .sse import ...`` 而不被反向导入——journal 依赖 sse，sse 不依赖 journal。
    """


def sse_comment(text: str) -> str:
    """一行 SSE 注释（以 ``:`` 开头），用于心跳与排障，不触发客户端事件。"""
    return f": {text}\n\n"


def _dump(data: Any) -> str:
    """紧凑 JSON（中文不转义，保证科室侧抓包能直接读懂）。"""
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def sse_event(event: str, data: Any, *, event_id: int | None = None) -> str:
    """把一条事件编码成 SSE 帧。

    ``data`` 内的换行会被拆成多行 ``data:``（SSE 规范要求），
    所以摘要里带换行也不会把帧截断。
    """
    parts: list[str] = []
    if event_id is not None:
        parts.append(f"id: {event_id}")
    parts.append(f"event: {event}")
    payload = data if isinstance(data, str) else _dump(data)
    for line in payload.split("\n"):
        parts.append(f"data: {line}")
    return "\n".join(parts) + "\n\n"


def item_event(item: Mapping[str, Any], *, event_id: int) -> str:
    """一条差异条目 → ``item`` 事件。

    ``item`` 必须是**已剔除患者身份**的公开视图（见 :func:`public_item`），
    本函数不再做二次过滤，以免两处口径漂移。
    """
    return sse_event(EVENT_ITEM, dict(item), event_id=event_id)


def error_event(
    *, event_id: int, accession_no: str, stage: str, message: str
) -> str:
    """一条失败 → **非终态** ``error`` 事件（批次继续）。``message`` 须已脱敏。"""
    return sse_event(
        EVENT_ERROR,
        {
            "terminal": False,
            "accession_no": accession_no,
            "stage": stage,
            "message": message,
        },
        event_id=event_id,
    )


def terminal_error_event(*, event_id: int, stage: str, message: str) -> str:
    """整批中断 / 超时 → **终态** ``error`` 事件。

    与 :func:`error_event` 的区别只有 ``terminal`` 标志，但它决定界面怎么显示：
    终态 error 之后不会再有 ``done``，界面必须停在「未完成」而不是自行收尾。
    """
    return sse_event(
        EVENT_ERROR,
        {"terminal": True, "stage": stage, "message": message},
        event_id=event_id,
    )


def done_event(*, event_id: int, emitted: int, failed: int) -> str:
    """整批结束 → ``done`` 事件。"""
    return sse_event(
        EVENT_DONE,
        {"emitted": emitted, "failed": failed, "total": emitted + failed},
        event_id=event_id,
    )


#: 同步迭代结束哨兵
_SENTINEL = object()


async def _as_async(events: Iterable | AsyncIterable) -> AsyncIterator[tuple[str, Any]]:
    """把同步或异步的事件序列统一成异步迭代。

    同步入参逐个 ``asyncio.to_thread`` 取——跑批里每条对比都要出站
    QIDO/WADO（真实网络往返），直接在事件循环里迭代会挡住同一进程里的
    其他请求；异步入参原样透传，便于调用方自己控制取数时机。
    """
    if hasattr(events, "__aiter__"):
        async for value in events:  # type: ignore[union-attr]
            yield value
        return
    iterator = iter(events)
    while True:
        value = await asyncio.to_thread(next, iterator, _SENTINEL)
        if value is _SENTINEL:
            return
        yield value


async def iter_sse(
    events: Iterable[tuple[str, Any]] | AsyncIterable[tuple[str, Any]],
    *,
    heartbeat_seconds: float = HEARTBEAT_SECONDS,
) -> AsyncIterator[str]:
    """把 ``(事件名, data)`` 序列迭代成 SSE 帧流。

    刻意做成**同步可迭代的入参 + 异步出参**：上游可以是同步跑批生成器
    （每条结论自带出站网络往返），下游是 ASGI 的异步响应，两者由
    :func:`_as_async` 解耦。每产出一条事件，``id`` 取一个单调递增的游标
    （``Last-Event-ID`` 用）。
    """
    cursor = 0
    async for name, data in _as_async(events):
        cursor += 1
        if name == EVENT_DONE:
            yield done_event(event_id=cursor, **_done_kwargs(data))
        elif name == EVENT_ERROR:
            yield error_event(event_id=cursor, **_error_kwargs(data))
        else:
            yield item_event(data, event_id=cursor)
        # 让出事件循环，保证并发请求不被单条慢事件饿死
        await asyncio.sleep(0)
        _ = heartbeat_seconds  # 心跳由上层队列实现；此处保留参数位不改动调用方


def _done_kwargs(data: Any) -> dict[str, int]:
    payload = data if isinstance(data, Mapping) else {}
    emitted = int(payload.get("emitted", 0))
    failed = int(payload.get("failed", 0))
    return {"emitted": emitted, "failed": failed}


def _error_kwargs(data: Any) -> dict[str, str]:
    payload = data if isinstance(data, Mapping) else {}
    return {
        "accession_no": str(payload.get("accession_no", "")),
        "stage": str(payload.get("stage", "unknown")),
        "message": str(payload.get("message", "")),
    }


# --------------------------------------------------------------------------
# 续接游标与终态消费者
# --------------------------------------------------------------------------
_CURSOR_RE = re.compile(r"^\s*(\d+)\s*$")


def parse_last_event_id(raw: object) -> int:
    """把 ``Last-Event-ID``（或请求体里的 ``last_event_id``）解析成整数游标。

    浏览器会自动带 ``Last-Event-ID`` 头（EventSource 规范），手动续接的脚本
    可能走请求体，两处都收。**解析不了就当 0（从头发）**，绝不因为一个畸形
    游标把整个流打断——宁可多发，也不断线。
    """
    if raw is None:
        return 0
    match = _CURSOR_RE.match(str(raw))
    return int(match.group(1)) if match else 0


def encode_event(name: str, data: Any, *, event_id: int) -> str:
    """按事件名把留痕帧重新编码成 SSE 帧（续接与首轮走的是同一条编码路径）。"""
    if name == EVENT_DONE:
        return done_event(event_id=event_id, **_done_kwargs(data))
    if name == EVENT_ERROR:
        payload = data if isinstance(data, Mapping) else {}
        if payload.get("terminal"):
            return terminal_error_event(
                event_id=event_id,
                stage=str(payload.get("stage", "batch")),
                message=str(payload.get("message", "")),
            )
        return error_event(event_id=event_id, **_error_kwargs(data))
    return item_event(data, event_id=event_id)


def _idle_message(idle_timeout: float) -> str:
    """静默超时的统一措辞（终态 error 的正文，医师直接看到）。"""
    return f"超过 {idle_timeout:g} 秒没有新事件，已中断本批"


async def iter_resume(
    record: Any,
    *,
    start_cursor: int = 0,
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT_SECONDS,
    poll_seconds: float = POLL_SECONDS,
    redact: Callable[[object], str] | None = None,
) -> AsyncIterator[str]:
    """把一条流日志按 ``Last-Event-ID`` 续发成 SSE 帧流。

    规则（id 44 的验收口径）：

    1. **不重**：只发 ``id > start_cursor`` 的帧；
    2. **不丢**：抢到跑批驱动权的那条连接会持续把新帧留痕并推出去，日志里的
       历史帧在续接时一并补发；抢不到（已有连接在推）就只旁听日志，不会把
       同一个生成器驱动两次；
    3. **终态唯一**：正常走完发 ``done``；跑批抛错或等待超时发**终态**
       ``error``，之后不再有任何帧，**不伪造 done**。

    ``redact`` 传进来的是 :func:`cxrc.server.app.redact`：跑批异常文本里可能
    混着端点或凭据，进 SSE 之前必须先过脱敏。
    """
    scrub = redact or (lambda value: str(value))
    cursor = max(int(start_cursor), 0)
    owns_pump = record.claim_pump()
    last_progress = asyncio.get_running_loop().time()
    try:
        while True:
            pending = record.since(cursor)
            if pending:
                for event in pending:
                    yield encode_event(event.name, event.data, event_id=event.event_id)
                    cursor = event.event_id
                last_progress = asyncio.get_running_loop().time()
                continue

            if record.is_terminal():
                return

            if owns_pump:
                # 静默上限必须**包住 pull**：跑批是在工作线程里跑的，卡住时
                # 阻塞的是 pull 本身（接口查询挂着、等对端超时）。只在 pull
                # 前后比较时间的话，卡死永远等不到超时，界面会一直停在「推流中」。
                remaining = idle_timeout - (asyncio.get_running_loop().time() - last_progress)
                failure: tuple[str, str] | None = None
                if remaining <= 0:
                    produced, failure = False, ("timeout", _idle_message(idle_timeout))
                else:
                    try:
                        produced = await asyncio.wait_for(
                            asyncio.to_thread(record.pull), timeout=remaining
                        )
                    except (asyncio.TimeoutError, TimeoutError):
                        produced, failure = False, ("timeout", _idle_message(idle_timeout))
                    except StreamOverflowError as exc:
                        produced, failure = False, ("batch", scrub(exc))
                    except Exception as exc:  # 跑批抛错：终态 error，不补 done
                        produced, failure = False, ("batch", scrub(f"{type(exc).__name__}: {exc}"))
                if produced:
                    continue
                if record.is_terminal():
                    # pull 期间刚落了终态帧，回到循环顶部把它发出去
                    continue
                stage, message = failure or ("batch", "跑批中断")
                event = record.append_terminal_error(stage, message)
                yield encode_event(event.name, event.data, event_id=event.event_id)
                return

            if asyncio.get_running_loop().time() - last_progress > idle_timeout:
                # 旁听连接（跑批由另一条连接驱动）：这条自己够不到工作线程，
                # 只能在轮询里判超时，终态语义与上面一致。
                event = record.append_terminal_error("timeout", _idle_message(idle_timeout))
                yield encode_event(event.name, event.data, event_id=event.event_id)
                return

            await asyncio.sleep(poll_seconds)
    finally:
        if owns_pump:
            record.release_pump()


__all__ = [
    "DEFAULT_IDLE_TIMEOUT_SECONDS",
    "DONE",
    "EVENT_DONE",
    "EVENT_ERROR",
    "EVENT_ITEM",
    "HEARTBEAT_SECONDS",
    "ITEM",
    "POLL_SECONDS",
    "SSE_MEDIA_TYPE",
    "ServiceNotReadyError",
    "StreamOverflowError",
    "done_event",
    "encode_event",
    "error_event",
    "item_event",
    "iter_resume",
    "iter_sse",
    "parse_last_event_id",
    "sse_comment",
    "sse_event",
    "terminal_error_event",
]