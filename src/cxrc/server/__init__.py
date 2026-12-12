"""M6 常驻服务：单进程 FastAPI 装配 + ``text/event-stream`` 逐条推送。

本包只做两件事：

1. **服务装配**（:mod:`cxrc.server.app`）：把 config、state、agent、dicomweb
   依赖在进程内装配成单实例常驻，凭据只经 :func:`cxrc.config.load_config`
   从环境变量读入，业务层与请求体都不接受命令行传入凭据。
2. **事件流**（:mod:`cxrc.server.sse`）：把后台跑批产出的差异条目逐条编码成
   SSE 事件推给浏览器，全部完成后补一条 ``done``。

安全边界（模块级强制）：

- 任何响应体、SSE 事件与日志都**不含患者身份**；EMPI 只在请求体里短暂存在，
  立刻包成 :class:`cxrc.matching.identity.EntityHandle`（其 ``__str__`` /
  ``__repr__`` 恒为 ``EntityHandle(empi=***)``），不落盘、不入日志、不回显。
- 日志里的端点与凭据一律经 :func:`cxrc.config.Config.masked` 脱敏；异常消息
  在进日志前再过一遍 :func:`redact`，把已知的凭据明文替换成 ``***``。

三栏单页见 id 43，SSE 断点续接（``Last-Event-ID``）见 id 44，
健康检查见 id 45，CLI 运维通道见 id 46——本包不做这些。
"""

from __future__ import annotations

from .app import create_app, run
from .sse import (
    DONE,
    EVENT_ERROR,
    EVENT_ITEM,
    ITEM,
    SSE_MEDIA_TYPE,
    ServiceNotReadyError,
    iter_sse,
    sse_comment,
    sse_event,
)

__all__ = [
    "DONE",
    "EVENT_ERROR",
    "EVENT_ITEM",
    "ITEM",
    "SSE_MEDIA_TYPE",
    "ServiceNotReadyError",
    "create_app",
    "iter_sse",
    "run",
    "sse_comment",
    "sse_event",
]