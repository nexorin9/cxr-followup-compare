"""统一的结构化解析入口：工具返回与模型输出走**同一口径**。

参考产品把工具返回交给一行表达式求值（源产品 ``interface.py`` 里对
``message.content`` 的动态执行）——那是一条注入面：返回文本里只要带表达式字面量，
解析动作本身就变成了执行动作。融合后**取消该形态**：任何来自工具或模型的文本
一律只经 :func:`json.loads` 解析，解析失败走 :func:`parse_object` 的安全回退。

本模块的三条硬约定：

1. **不执行**：只调用标准库 ``json.loads``；不做字面量求值、不做动态执行、
  也不编译。文本里出现 ``__import__``、``os.system``、``open(...)`` 之类
  只是普通字符串，不产生任何副作用。
2. **不抛未捕获异常**：入口函数**永不抛异常**，非法 JSON / 非对象返回 / 空文本
   一律折成带可枚举错误码的 :class:`ParseOutcome`，调用方按错误码决定拒收或降级。
3. **同源同码**：工具返回（:mod:`cxrc.agent.tools`）与模型输出
   （:mod:`cxrc.gateway.model`）都调这一个入口，因此两侧的失败语义、超长文本
   处理、代码围栏剥离行为完全一致，可在同一份测试里锁定。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

# ---- 来源标记 -----------------------------------------------------------

SOURCE_TOOL = "tool"
SOURCE_MODEL = "model"

# ---- 可枚举错误码 -------------------------------------------------------

E_PARSE_EMPTY = "E_PARSE_EMPTY"    # 文本为空 / 只有空白
E_PARSE_TOO_LONG = "E_PARSE_TOO_LONG"  # 超过上限，疑似异常大载荷
E_PARSE_JSON = "E_PARSE_JSON"      # 不是合法 JSON
E_PARSE_SHAPE = "E_PARSE_SHAPE"    # 解析成功但顶层形状不符（要求对象/数组）

#: 解析失败错误码全集，供接口/台账枚举
PARSE_ERROR_CODES: tuple[str, ...] = (
    E_PARSE_EMPTY,
    E_PARSE_TOO_LONG,
    E_PARSE_JSON,
    E_PARSE_SHAPE,
)

#: 期望形状
EXPECT_OBJECT = "object"
EXPECT_ARRAY = "array"

#: 单段文本上限。超过即拒收并走回退：解析超长文本没有业务收益，
#: 却会把一条被污染的返回文本变成内存与日志压力。
MAX_PARSE_CHARS = 200_000

#: 允许剥离的 Markdown 代码围栏前缀（小写比较）
_FENCE_PREFIXES = ("```json", "```")


@dataclass(frozen=True)
class ParseOutcome:
    """一次结构化解析的结果。

    ``ok`` 为真时 ``value`` 是已解析的 ``dict`` / ``list``；为假时 ``value`` 恒为
    ``None``，且 ``error_code`` 必填。``detail`` 只放错误描述文本，**不放被拒收的
    原文全文**——原文本属于留痕范畴，由调用方按需落盘，这里不回显。
    """

    ok: bool
    value: Any = None
    error_code: str = ""
    detail: str = ""
    source: str = SOURCE_TOOL
    tool: str = ""
    expect: str = EXPECT_OBJECT

    @property
    def failed(self) -> bool:
        return not self.ok

    def as_error(self) -> dict[str, str]:
        """失败结果的可枚举形态（可直接并入错误留痕）。"""
        return {
            "error_code": self.error_code,
            "error": self.detail,
            "source": self.source,
            "tool": self.tool,
        }

    def __bool__(self) -> bool:  # pragma: no cover - 防御性：避免误用真值判断
        return self.ok


def _strip_fences(text: str) -> str:
    """剥掉模型常见的 ```json 围栏；剥不动就原样返回。"""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    for prefix in _FENCE_PREFIXES:
        if stripped.lower().startswith(prefix):
            body = stripped[len(prefix):]
            if body.endswith("```"):
                body = body[:-3]
            return body.strip()
    # 围栏未闭合或前缀不识别：交给 json.loads 报 E_PARSE_JSON，不做修补
    return stripped


def _failure(error_code: str, detail: str, *, source: str, tool: str, expect: str) -> ParseOutcome:
    return ParseOutcome(
        ok=False, value=None, error_code=error_code, detail=detail,
        source=source, tool=tool, expect=expect,
    )


def parse_text(
    text: Any,
    *,
    source: str = SOURCE_TOOL,
    tool: str = "",
    expect: str = EXPECT_OBJECT,
) -> ParseOutcome:
    """把一段文本解析成对象或数组。**永不抛异常**。

    :param text: 工具 ``content`` 或模型 ``choices[0].message.content`` 的原文
    :param source: 来源标记（``tool`` / ``model``），只进留痕，不影响解析行为
    :param expect: 期望顶层形状（:data:`EXPECT_OBJECT` / :data:`EXPECT_ARRAY`）
    """
    if expect not in (EXPECT_OBJECT, EXPECT_ARRAY):
        raise ValueError(f"expect 只支持 {EXPECT_OBJECT}/{EXPECT_ARRAY}，实得 {expect!r}")
    if not isinstance(text, str):
        return _failure(
            E_PARSE_SHAPE,
            f"待解析内容应为文本，实得 {type(text).__name__}",
            source=source, tool=tool, expect=expect,
        )
    body = _strip_fences(text.lstrip("﻿"))
    if not body:
        return _failure(
            E_PARSE_EMPTY,
            "待解析内容为空文本",
            source=source, tool=tool, expect=expect,
        )
    if len(body) > MAX_PARSE_CHARS:
        return _failure(
            E_PARSE_TOO_LONG,
            f"待解析内容 {len(body)} 字符，超过上限 {MAX_PARSE_CHARS}",
            source=source, tool=tool, expect=expect,
        )
    try:
        # 唯一的解析动作：标准库 JSON 解析，不编译、不执行任何返回文本
        value = json.loads(body)
    except (TypeError, ValueError) as exc:
        return _failure(
            E_PARSE_JSON,
            f"不是合法 JSON：{type(exc).__name__}: {exc}",
            source=source, tool=tool, expect=expect,
        )
    if expect == EXPECT_OBJECT and not isinstance(value, dict):
        return _failure(
            E_PARSE_SHAPE,
            f"JSON 顶层应为对象，实得 {type(value).__name__}",
            source=source, tool=tool, expect=expect,
        )
    if expect == EXPECT_ARRAY and not isinstance(value, list):
        return _failure(
            E_PARSE_SHAPE,
            f"JSON 顶层应为数组，实得 {type(value).__name__}",
            source=source, tool=tool, expect=expect,
        )
    return ParseOutcome(ok=True, value=value, source=source, tool=tool, expect=expect)


def parse_object(text: Any, *, source: str = SOURCE_TOOL, tool: str = "") -> ParseOutcome:
    """要求顶层为对象；非对象（含合法 JSON 的数组/标量）走安全回退。"""
    return parse_text(text, source=source, tool=tool, expect=EXPECT_OBJECT)


def parse_array(text: Any, *, source: str = SOURCE_TOOL, tool: str = "") -> ParseOutcome:
    """要求顶层为数组；其余同上。"""
    return parse_text(text, source=source, tool=tool, expect=EXPECT_ARRAY)


def parse_tool_result(result: Any, *, expect: str = EXPECT_OBJECT) -> ParseOutcome:
    """解析一条 :class:`~cxrc.agent.tools.ToolResult` 的 ``content``。

    调用失败（``status != ok``）的结果不解析：失败留痕里放的是错误文本，
    当作数据解析只会得到 ``E_PARSE_JSON``，把「工具没跑起来」与「返回格式不对」
    两个不同事实混成一条。
    """
    status = getattr(result, "status", "")
    name = getattr(result, "name", "")
    if status != "ok":
        return _failure(
            E_PARSE_SHAPE,
            f"工具「{name}」状态为 {status or '未知'}，不按数据解析",
            source=SOURCE_TOOL, tool=name, expect=expect,
        )
    return parse_text(getattr(result, "content", ""), source=SOURCE_TOOL, tool=name, expect=expect)


__all__ = [
    "EXPECT_ARRAY",
    "EXPECT_OBJECT",
    "E_PARSE_EMPTY",
    "E_PARSE_JSON",
    "E_PARSE_SHAPE",
    "E_PARSE_TOO_LONG",
    "MAX_PARSE_CHARS",
    "PARSE_ERROR_CODES",
    "ParseOutcome",
    "SOURCE_MODEL",
    "SOURCE_TOOL",
    "parse_array",
    "parse_object",
    "parse_text",
    "parse_tool_result",
]