"""单工具故障隔离：超时 / 异常 / 乱序返回都不阻断整批。

参考产品 `medrax/agent/agent.py` 的执行节点只做「按键归位」，工具抛异常会顺着
`execute` 节点冒到整批跑批的调用方——一批 300 条的随访对比里，一条卡在
PACS 侧接口上的条目足以让整批停摆。融合后在本模块补三件事：

1. **故障折叠**：每个工具的失败都被折成一条带 ``status`` 的 :class:`ToolFault`
   （``timeout`` / ``unavailable`` / ``error``），条目只标「工具不可用」，
   **不改变判定方向**（方向由确定性代码给，工具挂不挂得住与它无关）；
2. **乱序归位**：结果按 ``tool_call_id`` 入字典，回边前按**声明顺序**重排，
   投递顺序不影响调用链指纹（见 :mod:`cxrc.agent.toolcall_log`）；
3. **故障文本脱敏**：异常文本里可能带 PACS 侧的 ``Authorization`` 头、
   ``Bearer`` 令牌，甚至上游回显的患者身份。落盘前统一抹掉——留痕文件是给
   质控医事后 grep 的，不能变成泄露源。

脱敏与 :mod:`cxrc.server.app` 的 :func:`~cxrc.server.app.redact` 同口径但独立
实现：编排层不能反向依赖 HTTP 层，测试与 CLI 也要在不起服务的情况下脱敏。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Iterable, Iterator, Sequence

from ..compare.delta import STATUS_PENDING_CONFIRMATION, DifferenceItem
from .tools import STATUS_OK, ToolResult

#: 条目上的故障标注（界面与留痕共用一个说法，避免「工具挂了」和「工具不可用」混着写）
TOOL_UNAVAILABLE_LABEL = "工具不可用"

#: 追加到 ``summary`` 的说明；只说依据缺失，不写诊断措辞
TOOL_UNAVAILABLE_NOTE = "工具不可用：{tools} 未返回可用结果，本条依据不完整，请人工复核。"

#: 请求头形态的凭据（连名字一起抹，只抹值会留下「哪一层带着凭据」）
_AUTH_HEADER_RE = re.compile(r"(?i)\b(authorization|x-api-key|x-auth-token)\s*[:=]\s*\S+")
_BEARER_RE = re.compile(r"(?i)\bbearer\s+\S+")
#: 患者身份明文：EMPI 原值（``DEMO-EMPI-0001``）与常见 PatientID 记号
_IDENTITY_RE = re.compile(r"(?i)\b(?:DEMO-)?EMPI-\d{3,}\b|\bpatient_?id\s*[:=]\s*\S+")

_REDACTED = "***"


def mask_text(text: object, secrets: Iterable[str] = ()) -> str:
    """把一段自由文本里的凭据与患者身份抹成 ``***``。

    三道防线：已知凭据原文逐个替换 → ``Authorization`` / ``Bearer`` 头连名
    一起抹 → 患者身份记号抹掉。**只用于日志与留痕**，不用于业务字段。
    """
    out = "" if text is None else str(text)
    for secret in secrets:
        text_secret = str(secret)
        if text_secret and len(text_secret) >= 4:
            out = out.replace(text_secret, _REDACTED)
    out = _AUTH_HEADER_RE.sub("[已脱敏请求头]", out)
    out = _BEARER_RE.sub("[已脱敏令牌]", out)
    out = _IDENTITY_RE.sub(_REDACTED, out)
    return out


@dataclass(frozen=True)
class ToolFault:
    """一次工具故障的归一化描述。``message`` 入库前已脱敏。"""

    name: str
    tool_call_id: str
    status: str
    message: str
    error_code: str = ""

    @property
    def is_timeout(self) -> bool:
        return self.status == "timeout"

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "tool_call_id": self.tool_call_id,
            "status": self.status,
            "message": self.message,
            "error_code": self.error_code,
        }

    def as_log_line(self) -> str:
        """留痕里的一行结构化文本（单行、可 grep）。"""
        code = f" code={self.error_code}" if self.error_code else ""
        return (
            f"tool_unavailable tool={self.name} call_id={self.tool_call_id} "
            f"status={self.status}{code} message={self.message}"
        )


def _fault(
    *,
    name: str,
    tool_call_id: str,
    status: str,
    content: str,
    error_code: str,
    secrets: tuple[str, ...],
) -> ToolFault:
    return ToolFault(
        name=name,
        tool_call_id=tool_call_id,
        status=status,
        message=mask_text(_error_text(content), secrets),
        error_code=error_code,
    )


def faults_from_results(
    results: Iterable[ToolResult], *, secrets: Iterable[str] = ()
) -> tuple[ToolFault, ...]:
    """把非 ok 的工具结果归一化成故障清单（按工具名排序，顺序稳定可复算）。"""
    resolved = tuple(secrets)
    faults = [
        _fault(
            name=result.name,
            tool_call_id=result.tool_call_id,
            status=result.status,
            content=result.content,
            error_code=result.error_code,
            secrets=resolved,
        )
        for result in results
        if result.status != STATUS_OK
    ]
    return tuple(sorted(faults, key=lambda f: (f.name, f.tool_call_id)))


def faults_from_entries(
    entries: Iterable[Any], *, secrets: Iterable[str] = ()
) -> tuple[ToolFault, ...]:
    """从**留痕条目**（:class:`~cxrc.agent.toolcall_log.ToolCallLog`）取故障。

    批次层手上只有留痕（结果字典不外传），因此这里按留痕字段取，
    保证界面看到的故障与审计文件里的故障是同一份事实。
    """
    resolved = tuple(secrets)
    faults = [
        _fault(
            name=entry.name,
            tool_call_id=entry.tool_call_id,
            status=entry.status,
            content=entry.content,
            error_code="",
            secrets=resolved,
        )
        for entry in entries
        if entry.status != STATUS_OK
    ]
    return tuple(sorted(faults, key=lambda f: (f.name, f.tool_call_id)))


def _error_text(content: str) -> str:
    """从失败结果的内容里取 ``error`` 字段；取不到就原样返回。"""
    text = str(content or "")
    try:
        import json

        payload = json.loads(text)
    except (TypeError, ValueError):
        return text
    if isinstance(payload, dict) and payload.get("error"):
        return str(payload["error"])
    return text


def fault_log_lines(faults: Sequence[ToolFault]) -> list[str]:
    """把故障清单翻成留痕行，供服务端日志与单元测试对拍。"""
    return [fault.as_log_line() for fault in faults]


def mark_tool_unavailable(item: DifferenceItem, faults: Sequence[ToolFault]) -> DifferenceItem:
    """给有工具故障的条目标「工具不可用」并压回待人工确认。

    与 :func:`cxrc.agent.availability.mark_anchor_missing` 是**两条并列的降级
    说明**（缺锚点 vs 工具故障），都只追加 ``summary``、都压回 ``待医师确认``，
    都**不碰判定方向**。已是该状态时只追加一次（重跑不叠加）。
    """
    names = tuple(dict.fromkeys(fault.name for fault in faults))
    if not names:
        return item
    note = TOOL_UNAVAILABLE_NOTE.format(tools="、".join(names))
    summary = item.summary if note in item.summary else f"{item.summary} {note}"
    return replace(item, summary=summary, status=STATUS_PENDING_CONFIRMATION)


def has_fault(faults: Sequence[ToolFault]) -> bool:
    return bool(faults)


# --------------------------------------------------------------------------
# 批次级隔离
# --------------------------------------------------------------------------
@dataclass
class BatchItem:
    """批次里一条对比的结果。``run`` 为 None 表示这条自己都没跑完。"""

    index: int
    idempotency_key: str
    run: Any = None
    error: str = ""
    faults: tuple[ToolFault, ...] = ()

    @property
    def ok(self) -> bool:
        return self.error == ""


def run_batch_isolated(
    graph: Any,
    requests: Sequence[dict[str, Any]],
    registry: Any = None,
    *,
    log_dir: str | None = None,
    secrets: Iterable[str] = (),
    delivery_order: Sequence[str] | None = None,
) -> Iterator[BatchItem]:
    """跑一批对比：任一条抛异常只记成这条的 ``error``，批次继续往下走。

    工具级故障在图内部就被折成 :class:`ToolFault`（不抛）；这里的 ``except``
    兜的是**条目级**失败（配对取不到可比帧、幂等冲突等），语义是同一条：
    一条坏条目不许带走其余条目。逐条 yield，调用方边收边落库。
    """
    secrets = tuple(secrets)
    for index, request in enumerate(requests):
        key = str(request.get("idempotency_key") or "")
        try:
            kwargs: dict[str, Any] = {}
            if delivery_order is not None:
                kwargs["delivery_order"] = list(delivery_order)
            run = graph.run(
                request,
                registry if registry is not None else graph.registry,
                log_dir=log_dir,
                secrets=secrets,
                **kwargs,
            )
        except Exception as exc:
            yield BatchItem(
                index=index,
                idempotency_key=key,
                error=mask_text(f"{type(exc).__name__}: {exc}", secrets),
            )
            continue
        yield BatchItem(
            index=index,
            idempotency_key=key,
            run=run,
            faults=faults_from_entries(run.ledger.entries, secrets=secrets),
        )


__all__ = [
    "BatchItem",
    "TOOL_UNAVAILABLE_LABEL",
    "TOOL_UNAVAILABLE_NOTE",
    "ToolFault",
    "fault_log_lines",
    "faults_from_entries",
    "faults_from_results",
    "has_fault",
    "mark_tool_unavailable",
    "mask_text",
    "run_batch_isolated",
]