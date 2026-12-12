"""agent · 多工具协同推理编排。

三层职责（本任务落最小骨架，深水区留给后续任务）：

- ``tools``：按需惰性加载的工具登记处（对标源产品 ``tools_to_use``）；
- ``toolcall_log``：工具调用留痕与可复算指纹（对标源产品 ``ToolCallLog``）；
- ``graph``：配对 → 推理 ⇄ 执行 → 编码 的轻量状态图 + 条件边。
"""

from .graph import (
    ANCHOR_MISSING_LABEL,
    CompareGraph,
    CompareState,
    GraphRun,
    NODE_ENCODE,
    NODE_EXECUTE,
    NODE_PAIR,
    NODE_REASON,
    PendingCall,
    derive_idempotency_key,
    default_encode,
    make_mainpath_pair,
)
from .toolcall_log import (
    IdentityLeakError,
    ToolCallLedger,
    ToolCallLog,
    assert_no_identity,
)
from .tools import (
    STATUS_ERROR,
    STATUS_OK,
    STATUS_TIMEOUT,
    STATUS_UNAVAILABLE,
    ToolRegistry,
    ToolResult,
    make_tool_call_id,
)

__all__ = [
    "ANCHOR_MISSING_LABEL",
    "CompareGraph",
    "CompareState",
    "GraphRun",
    "IdentityLeakError",
    "NODE_ENCODE",
    "NODE_EXECUTE",
    "NODE_PAIR",
    "NODE_REASON",
    "PendingCall",
    "STATUS_ERROR",
    "STATUS_OK",
    "STATUS_TIMEOUT",
    "STATUS_UNAVAILABLE",
    "ToolCallLedger",
    "ToolCallLog",
    "ToolRegistry",
    "ToolResult",
    "assert_no_identity",
    "default_encode",
    "derive_idempotency_key",
    "make_mainpath_pair",
    "make_tool_call_id",
]