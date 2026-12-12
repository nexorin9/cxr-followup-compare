"""条目 ↔ 工具调用链的强绑定与展开视图（M2）。

参考产品把 ``ToolCallLog`` 逐条写进 ``logs/tool_calls_*.json``（见
:mod:`cxrc.agent.toolcall_log`），但**留痕文件本身不回答医师的那个问题**：
「这条差异是怎么来的？调了哪个工具、入参是什么、依据哪一次检查的哪一帧、
那个数有多大概率？」——那条结论要靠人去翻 JSON、按调用 id 自己对。

本模块把这两样东西钉在一起：

1. **绑定**（:class:`ItemBinding`）：一条差异条目落一个 ``tool_call_id`` 列表与
   推理耗时（毫秒合计），随条目一起入库（``item_tool_binding`` 表）。重算同一
   条目覆盖旧绑定，界面展开到的永远是**本次**跑出来的那串调用。
2. **展开视图**（:func:`expand_item`）：给定条目 + 绑定 + 调用链，返回逐次调用的
   「工具名 / 入参摘要 / 依据的 SOPInstanceUID / 概率」，供界面展开与质控复算。

**无患者身份**：展开结果在返回前整体过一遍
:func:`cxrc.agent.toolcall_log.assert_no_identity`——命中身份键或 EMPI 原值即抛
:class:`~cxrc.agent.toolcall_log.IdentityLeakError`，不做静默脱敏。绑定表本身
也不含任何身份列（见 :data:`cxrc.state.db.FORBIDDEN_COLUMNS`）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .contracts import CONTRACTS, scrub_args
from .structured import SOURCE_TOOL, parse_object
from .toolcall_log import ToolCallLedger, ToolCallLog, assert_no_identity

#: 入参摘要里单个文本字段最多保留的字符数（超长只留前段，界面不需要全文）
ARG_TEXT_LIMIT = 48

#: 判定「像 DICOM UID」的最小条件：纯数字点分段
def _looks_like_uid(value: Any) -> bool:
    return (
        isinstance(value, str)
        and value[:1].isdigit()
        and "." in value
        and all(part.isdigit() for part in value.split(".") if part != "")
    )


def _short(value: Any) -> Any:
    """把入参值压成一行摘要。文本超长截断，数组只报长度。"""
    if isinstance(value, str):
        return value if len(value) <= ARG_TEXT_LIMIT else value[: ARG_TEXT_LIMIT - 1] + "…"
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, (list, tuple)):
        return f"{len(value)} 项"
    if isinstance(value, Mapping):
        return f"{len(value)} 个字段"
    return str(value)


def summarize_args(name: str, args: Mapping[str, Any] | None) -> dict[str, Any]:
    """入参摘要：按契约字段顺序取（无契约则按键排序），值压成一行。

    身份键在 :func:`cxrc.agent.contracts.scrub_args` 那一层已经摘掉，这里再过一次
    纯属兜底——摘要会进界面与质控复算，不允许出现来源不明的字段。
    """
    clean = scrub_args(args or {})
    contract = CONTRACTS.get(name)
    if contract is not None:
        order = [spec.name for spec in contract.input_fields if spec.name in clean]
        order += sorted(k for k in clean if k not in order)
    else:
        order = sorted(clean)
    return {key: _short(clean[key]) for key in order}


def frame_instance_uids(
    args: Mapping[str, Any] | None, content: Mapping[str, Any] | None = None
) -> list[str]:
    """这次调用依据了哪几帧。

    帧标识有两个来源：入参里的 ``frame_ref`` / ``*_frame_ref``（量测会同时给本次
    与既往两帧）与返回值里的 ``instance_uid`` / ``normalized_frame_ref``。两侧都
    收集，**按出现顺序去重**——界面要显示的是「这一帧 + 那一帧」，缺一不可复算。
    """
    found: list[str] = []
    for key, value in dict(args or {}).items():
        if key.endswith("_ref") or key.endswith("_uid"):
            if _looks_like_uid(value):
                found.append(str(value))
    for key, value in dict(content or {}).items():
        if key.endswith("_ref") or key.endswith("_uid"):
            if _looks_like_uid(value):
                found.append(str(value))
    ordered: list[str] = []
    for uid in found:
        if uid not in ordered:
            ordered.append(uid)
    return ordered


def probabilities(payload: Mapping[str, Any] | None, *, prefix: str = "") -> dict[str, float]:
    """递归抓出所有概率 / 置信度数值（键名含 ``prob`` 或 ``confidence``）。

    分类锚点的返回值是嵌套的（候选表现 → 概率），质控医要看的是「那个数有多大
    把握」，因此按 ``finding.右肺门区密度增高``、``candidates[0].probability``
    这样的路径摊平成一张表，而不是只取最外层的 ``confidence``。列表也要往下走：
    候选列表正是分类工具最常见的返回形态，只认字典会在那类返回值上整片丢空。
    """
    out: dict[str, float] = {}
    for key, value in dict(payload or {}).items():
        path = f"{prefix}.{key}" if prefix else str(key)
        lowered = str(key).lower()
        if isinstance(value, Mapping):
            out.update(probabilities(value, prefix=path))
        elif isinstance(value, (list, tuple)):
            for index, sub in enumerate(value):
                if isinstance(sub, Mapping):
                    out.update(probabilities(sub, prefix=f"{path}[{index}]"))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            if "prob" in lowered or "confidence" in lowered:
                out[path] = round(float(value), 6)
    return out


def _parse(content: Any) -> dict[str, Any]:
    """留痕文本 → 字典；只经 JSON 解析，解析不过按空字典处理（不猜结构）。"""
    if isinstance(content, Mapping):
        return dict(content)
    if not isinstance(content, str) or not content.strip():
        return {}
    parsed = parse_object(content, source=SOURCE_TOOL, tool="item_binding")
    return dict(parsed.value) if parsed.ok and isinstance(parsed.value, Mapping) else {}


def _call_view(entry: ToolCallLog | Mapping[str, Any]) -> dict[str, Any]:
    """一次调用 → 展开视图的一行。"""
    name = str(entry.name) if isinstance(entry, ToolCallLog) else str(entry.get("name", ""))
    args = entry.args if isinstance(entry, ToolCallLog) else entry.get("args")
    content = entry.content if isinstance(entry, ToolCallLog) else entry.get("content", "")
    status = entry.status if isinstance(entry, ToolCallLog) else str(entry.get("status", ""))
    duration = float(entry.duration_ms) if isinstance(entry, ToolCallLog) else float(
        entry.get("duration_ms", 0.0) or 0.0
    )
    call_id = (
        entry.tool_call_id if isinstance(entry, ToolCallLog) else str(entry.get("tool_call_id", ""))
    )
    parsed = _parse(content)
    contract = CONTRACTS.get(name)
    return {
        "tool_call_id": call_id,
        "name": name,
        "purpose": contract.purpose if contract is not None else "",
        "status": status,
        "duration_ms": round(duration, 3),
        "args_summary": summarize_args(name, args if isinstance(args, Mapping) else {}),
        "frame_instance_uids": frame_instance_uids(
            args if isinstance(args, Mapping) else {}, parsed
        ),
        "probabilities": probabilities(parsed),
    }


@dataclass(frozen=True)
class ItemBinding:
    """一条差异条目与它的工具调用记录 id 列表之间的绑定。"""

    item_id: str
    idempotency_key: str = ""
    tool_call_ids: tuple[str, ...] = ()
    tool_names: tuple[str, ...] = ()
    inference_ms: float = 0.0
    chain_fingerprint: str = ""
    created_at: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "idempotency_key": self.idempotency_key,
            "tool_call_ids": list(self.tool_call_ids),
            "tool_names": list(self.tool_names),
            "inference_ms": round(float(self.inference_ms), 3),
            "call_count": len(self.tool_call_ids),
            "chain_fingerprint": self.chain_fingerprint,
            "created_at": self.created_at,
        }

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "ItemBinding":
        """从 ``item_tool_binding`` 行（或任意同形字典）还原绑定。"""
        return cls(
            item_id=str(row.get("item_id", "")),
            idempotency_key=str(row.get("idempotency_key", "")),
            tool_call_ids=tuple(str(x) for x in row.get("tool_call_ids") or ()),
            tool_names=tuple(str(x) for x in row.get("tool_names") or ()),
            inference_ms=float(row.get("inference_ms", 0.0) or 0.0),
            chain_fingerprint=str(row.get("chain_fingerprint", "")),
            created_at=str(row.get("created_at", "")),
        )


def bind_run(run: Any, *, created_at: str = "") -> ItemBinding:
    """从一次编排运行（:class:`~cxrc.agent.graph.GraphRun`）推导绑定。

    取 ``run.output["tool_calls"]``——那是**声明顺序**下的调用列表（乱序返回已
    归位），不是留痕的到达顺序。推理耗时按各次调用耗时合计，界面显示的
    「本次推理 812 ms」就是这么来的。
    """
    item = getattr(run, "item", None)
    item_id = str(getattr(item, "item_id", "") or (run.output or {}).get("item_id", ""))
    output = dict(getattr(run, "output", None) or {})
    calls = [dict(c) for c in output.get("tool_calls", []) if isinstance(c, Mapping)]
    ids = tuple(str(c.get("tool_call_id", "")) for c in calls if c.get("tool_call_id"))
    names = tuple(str(c.get("name", "")) for c in calls if c.get("name"))
    inference_ms = sum(float(c.get("duration_ms", 0.0) or 0.0) for c in calls)
    fingerprint = str(output.get("tool_chain_fingerprint", "") or "")
    if not fingerprint:
        ledger = getattr(run, "ledger", None)
        fingerprint = ledger.fingerprint() if isinstance(ledger, ToolCallLedger) else ""
    return ItemBinding(
        item_id=item_id,
        idempotency_key=str(output.get("idempotency_key", "") or getattr(item, "idempotency_key", "")),
        tool_call_ids=ids,
        tool_names=names,
        inference_ms=inference_ms,
        chain_fingerprint=fingerprint,
        created_at=created_at,
    )


def persist_binding(store: Any, binding: ItemBinding) -> str:
    """把绑定写进条目库（``item_tool_binding`` 表）。返回 item_id。"""
    return store.record_binding(
        item_id=binding.item_id,
        tool_call_ids=binding.tool_call_ids,
        tool_names=binding.tool_names,
        inference_ms=binding.inference_ms,
        idempotency_key=binding.idempotency_key,
        chain_fingerprint=binding.chain_fingerprint,
        created_at=binding.created_at,
    )


def expand_item(
    item: Any,
    binding: ItemBinding | Mapping[str, Any] | None,
    chain: Iterable[ToolCallLog | Mapping[str, Any]] | ToolCallLedger | None = None,
) -> dict[str, Any]:
    """条目展开查询：返回这条结论背后那串工具调用。

    ``item`` 可以是 :class:`~cxrc.compare.delta.DifferenceItem`、库里的条目行或
    ``None``（此时只展开调用链）。``binding`` 同理，接受
    :class:`ItemBinding` 或库里的绑定行。``chain`` 为本次运行留痕
    (:class:`~cxrc.agent.toolcall_log.ToolCallLedger`) 或按幂等键回读的留痕；
    为空时返回空调用列表但仍带绑定上的调用 id 计数——**展开查不到留痕是异常，
    不是静默截断**，所以调用 id 列表照样原样带出，界面上标「留痕缺失」。

    返回体整体过身份明文扫描，命中即抛 :class:`IdentityLeakError`。
    """
    binding_obj = (
        binding
        if isinstance(binding, ItemBinding)
        else (ItemBinding.from_row(binding) if isinstance(binding, Mapping) else None)
    )
    entries: list[ToolCallLog | Mapping[str, Any]]
    if chain is None:
        entries = []
    elif isinstance(chain, ToolCallLedger):
        entries = list(chain.entries)
    else:
        entries = list(chain)

    by_id = {str(getattr(e, "tool_call_id", None) or e.get("tool_call_id", "")): e for e in entries}
    call_ids = list(binding_obj.tool_call_ids) if binding_obj is not None else []

    calls: list[dict[str, Any]] = []
    for call_id in call_ids:
        entry = by_id.get(call_id)
        if entry is None:
            calls.append(
                {
                    "tool_call_id": call_id,
                    "name": "",
                    "purpose": "",
                    "status": "留痕缺失",
                    "duration_ms": 0.0,
                    "args_summary": {},
                    "frame_instance_uids": [],
                    "probabilities": {},
                }
            )
            continue
        calls.append(_call_view(entry))

    def field_of(item_obj: Any, name: str, default: str = "") -> str:
        if item_obj is None:
            return default
        if isinstance(item_obj, Mapping):
            return str(item_obj.get(name, default) or default)
        return str(getattr(item_obj, name, default) or default)

    payload = {
        "item_id": field_of(item, "item_id") or (binding_obj.item_id if binding_obj else ""),
        "accession_no": field_of(item, "accession_no"),
        "now_sop_instance_uid": field_of(item, "now_sop_uid"),
        "prior_sop_instance_uid": field_of(item, "prior_sop_uid"),
        "verdict": field_of(item, "verdict"),
        "status": field_of(item, "status"),
        "binding": binding_obj.as_dict() if binding_obj is not None else None,
        "chain_available": bool(entries),
        "call_count": len(calls),
        "resolved_call_count": sum(1 for c in calls if c["status"] != "留痕缺失"),
        "tool_calls": calls,
    }
    assert_no_identity(payload, where="条目展开视图")
    return payload


def expand_from_store(
    store: Any,
    item_id: str,
    *,
    chain: Iterable[ToolCallLog | Mapping[str, Any]] | ToolCallLedger | None = None,
) -> dict[str, Any]:
    """按条目 id 从库里取条目 + 绑定，串起展开查询（接口层的入口）。"""
    rows = [row for row in store.list_items() if str(row.get("item_id", "")) == item_id]
    item = rows[0] if rows else None
    row = store.get_binding(item_id)
    binding = ItemBinding.from_row(row) if row is not None else None
    return expand_item(item, binding, chain)


__all__ = [
    "ARG_TEXT_LIMIT",
    "ItemBinding",
    "bind_run",
    "expand_from_store",
    "expand_item",
    "frame_instance_uids",
    "persist_binding",
    "probabilities",
    "summarize_args",
]
