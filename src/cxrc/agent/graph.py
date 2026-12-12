"""对比任务状态图（自写轻量实现，不引入图编排框架）。

对标参考产品 `medrax/agent/agent.py` 的结构：

    StateGraph(AgentState)
      add_node("process", ...)  add_node("execute", ...)
      add_conditional_edges("process", has_tool_calls, {True: "execute", False: END})
      add_edge("execute", "process")
      set_entry_point("process")

融合后改写为对比任务的三段主路径（见 spec「产品主路径核验」）：

    入口 pair ──► reason ──(条件边：还有待办工具？)──► execute ──┐
                   ▲                                          │
                   └──────────────────────────────────────────┘
                   │
                   └─(无待办工具)──► encode（编码 SR 前的结构化产出）

三处关键改写：

1. **推理节点不问模型「要不要用工具」**，只按登记处里**已启用**的工具发待办调用；
   未启用/未登记的工具直接不进循环——批量跑批不会被单个不可用工具拖死。
2. **执行节点按键归位**：工具可能乱序返回，结果按 ``tool_call_id`` 入字典，
   回边前再按**声明顺序**重排，编排对返回顺序不敏感。
3. **模型无权改方向**：条目方向由 ``pair`` 节点里的确定性代码判定，
   工具只追加量化锚点与描述依据，停用的工具不参与方向判定。

再加两条源产品没有的护栏：条件边两个去向各记一次数（``state.edge_counts``），
超轮次上限时**标推理失败**而不是继续重跑——工具链再长也跑不完时，
宁可留一条「没跑完」的条目，也不留一条看起来正常的条目。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable

from ..compare.delta import STATUS_PENDING_CONFIRMATION  # noqa: F401  (对外转出，保持既有导入路径)
from ..dicomweb.stow import STATUS_STOW_FAILED
from .availability import (
    ANCHOR_MISSING_LABEL,
    ToolEnablement,
    mark_anchor_missing,
    missing_quant_tools,
    select_enabled_tools,
)
from .binding import ItemBinding, bind_run, expand_item
from .faults import (
    TOOL_UNAVAILABLE_LABEL,
    faults_from_results,
    mark_tool_unavailable,
    mask_text,
)
from .structured import parse_tool_result
from .toolcall_log import ToolCallLedger, ToolCallLog, utcnow
from .tools import STATUS_OK, STATUS_UNAVAILABLE, ToolRegistry, ToolResult, make_tool_call_id

NODE_PAIR = "pair"
NODE_REASON = "reason"
NODE_EXECUTE = "execute"
NODE_ENCODE = "encode"

#: 未启用定量工具时条目上的标注（实现在 :mod:`cxrc.agent.availability`，此处转出保持既有导入路径）

#: 状态图硬上限：条件边最多回跳这么多次，防止编排自旋
DEFAULT_MAX_ROUNDS = 6

# ---- 条件边的两个去向（对应源产品 ``{True: "execute", False: END}`` 的两个 key）----

#: 条件边「还有待办工具」→ 回推理节点继续发起下一轮
EDGE_TO_REASON = "to_reason"
#: 条件边「没有待办工具」→ 进编码节点产出结构化结果
EDGE_TO_ENCODE = "to_encode"
#: 轮次上限触发的终止去向（非条件边判定，走 :meth:`CompareGraph.terminate`）
EDGE_TERMINATED = "terminated"

#: 终止原因：自然终止（无待办工具）
TERMINATION_NO_PENDING = "no_pending_calls"
#: 终止原因：轮次上限耗尽（条目已标推理失败，不会无限重跑）
TERMINATION_ROUND_LIMIT = "round_limit_exhausted"

#: 超限时写进条目 summary 的前缀
ROUND_LIMIT_NOTE = "推理失败"


@dataclass(frozen=True)
class PendingCall:
    """一次待办工具调用。``seq`` 是声明序号，用于乱序返回后归位。"""

    seq: int
    tool_call_id: str
    name: str
    args: dict[str, Any]


@dataclass
class CompareState:
    """状态图跑批上下文。``request`` 只在内存中流转，不落盘。"""

    idempotency_key: str
    request: dict[str, Any]
    registry: ToolRegistry
    ledger: ToolCallLedger
    max_rounds: int = DEFAULT_MAX_ROUNDS
    round_index: int = 0
    seq_counter: int = 0
    called_names: set[str] = field(default_factory=set)
    calls: list[PendingCall] = field(default_factory=list)
    #: 全部已发起调用的声明顺序；乱序返回后据此归位
    declared_calls: list[PendingCall] = field(default_factory=list)
    #: 模拟乱序返回的投递顺序（tool_call_id 列表）；空列表表示按声明顺序
    delivery_order: list[str] = field(default_factory=list)
    results: dict[str, ToolResult] = field(default_factory=dict)
    ordered_names: list[str] = field(default_factory=list)
    item: Any = None
    context: dict[str, Any] = field(default_factory=dict)
    output: dict[str, Any] = field(default_factory=dict)
    trace: list[str] = field(default_factory=list)
    #: 本次按可用性收窄后的工具集合（``None`` 表示未做选择性启用）
    enablement: ToolEnablement | None = None
    #: 条件边各去向被取过的次数（``to_reason`` / ``to_encode`` / ``terminated``）
    edge_counts: dict[str, int] = field(default_factory=dict)
    #: 终止原因（见 ``TERMINATION_*``）；空串表示尚未终止
    termination_reason: str = ""
    #: 终止的可读原因（超限时写明上限与已回收工具数）
    termination_detail: str = ""
    #: 是否因超限把条目标成了推理失败
    inference_failed: bool = False
    #: 本次运行的凭据原文（只用于留痕/故障文本脱敏，不进业务字段）
    secrets: tuple[str, ...] = ()

    def count_edge(self, edge: str) -> None:
        self.edge_counts[edge] = self.edge_counts.get(edge, 0) + 1

    def edge_count(self, edge: str) -> int:
        return self.edge_counts.get(edge, 0)


@dataclass
class GraphRun:
    """一次状态图运行的产物。"""

    item: Any
    output: dict[str, Any]
    ledger: ToolCallLedger
    trace: list[str]
    log_path: Path | None = None
    edge_counts: dict[str, int] = field(default_factory=dict)
    termination_reason: str = ""
    termination_detail: str = ""
    inference_failed: bool = False
    rounds: int = 0
    max_rounds: int = DEFAULT_MAX_ROUNDS
    #: 条目 ↔ 调用链绑定（见 :mod:`cxrc.agent.binding`）；运行结束即算好，
    #: 调用方只需 persist 落库，不必再从 output 里挑字段
    binding: "ItemBinding | None" = None

    @property
    def fingerprint(self) -> str:
        return self.ledger.fingerprint()

    def render_line(self) -> str:
        from ..state.db import dump_item

        return dump_item(self.item)

    def expand(self, chain: Any = None) -> dict[str, Any]:
        """展开本次运行：返回「这条结论背后那串调用」。"""
        return expand_item(self.item, self.binding, chain if chain is not None else self.ledger)


def derive_idempotency_key(request: dict[str, Any]) -> str:
    """幂等键：优先取请求里已定的键，否则由稳定字段散列。

    与 ``compare/delta.py`` 的口径一致（检查号 + 本次序列 + 工具版本），
    由上游 :func:`cxrc.mainpath.run_mainpath` 落地为条目级幂等键。
    """
    for field_name in ("idempotency_key", "now_study_uid"):
        value = request.get(field_name)
        if value:
            return str(value)
    stable = "|".join(f"{k}={request[k]!r}" for k in sorted(request) if isinstance(request[k], (str, int, float)))
    import hashlib

    return "req-" + hashlib.sha256(stable.encode("utf-8")).hexdigest()[:16]


def make_mainpath_pair(config: Any, *, store: Any = None) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """把确定性主路径包成 ``pair`` 节点的实现（QIDO→四键→WADO→窗归一→差异条目）。"""

    from ..mainpath import run_mainpath

    def pair(request: dict[str, Any]) -> dict[str, Any]:
        result = run_mainpath(
            config=config,
            handle=request["handle"],
            prior_handle=request["prior_handle"],
            accession_no=request["accession_no"],
            now_study_uid=request["now_study_uid"],
            prior_study_uid=request["prior_study_uid"],
            created_at=request.get("created_at", ""),
            store=store,
        )
        return {
            "item": result.item,
            "changed_pixel_ratio": result.changed_pixel_ratio,
            "delta_score": result.delta_score,
            "inserted": result.inserted,
        }

    return pair


def default_encode(state: CompareState) -> dict[str, Any]:
    """编码节点默认实现：产出 SR 编码前的结构化结果（不含诊断措辞）。"""
    item = state.item
    anchor: ToolResult | None = None
    for name in state.ordered_names:
        found = next((r for r in state.results.values() if r.name == name), None)
        if found is not None and found.name.startswith("quant") and found.ok:
            anchor = found
            break

    # 锚点内容与模型输出同口径解析：只经 json.loads，解析不过就留空 + 记错误码，
    # 绝不猜结构（源产品那一行 eval 形态的解析是注入面，已在 structured.py 取消）
    anchor_parsed = parse_tool_result(anchor) if anchor is not None else None

    disabled = list(state.registry.disabled_names())
    missing_quant = list(missing_quant_tools(state.registry, results=state.results.values()))
    failures = [
        {"name": r.name, "status": r.status, "content": r.content}
        for r in (state.results[name] for name in sorted(state.results))
        if not r.ok
    ]
    # 故障清单按工具名排序（与留痕同源），界面与审计看到的顺序一致
    faults = faults_from_results(state.results.values(), secrets=state.secrets)

    return {
        "idempotency_key": state.idempotency_key,
        "item_id": getattr(item, "item_id", ""),
        "accession_no": getattr(item, "accession_no", ""),
        "verdict": getattr(item, "verdict", ""),
        "status": getattr(item, "status", ""),
        "changed_pixel_ratio": getattr(item, "changed_pixel_ratio", None),
        "delta_score": getattr(item, "delta_score", None),
        "summary": getattr(item, "summary", ""),
        "quant_anchor": anchor_parsed.value if anchor_parsed and anchor_parsed.ok else None,
        "quant_anchor_parse_error": "" if anchor_parsed is None or anchor_parsed.ok else anchor_parsed.error_code,
        "anchor_label": anchor.name if anchor else ANCHOR_MISSING_LABEL,
        "anchor_missing_tools": missing_quant,
        "disabled_tools": disabled,
        "enabled_tools": list(state.registry.enabled_names()),
        "enablement": state.enablement.as_dict() if state.enablement else None,
        "tool_failures": failures,
        "tool_faults": [fault.as_dict() for fault in faults],
        "tool_unavailable": TOOL_UNAVAILABLE_LABEL if faults else "",
        "tool_calls": [state.results[key].as_dict() for key in declared_call_ids(state)],
        "tool_chain_fingerprint": state.ledger.fingerprint(),
        "termination_reason": state.termination_reason,
        "termination_detail": state.termination_detail,
        "inference_failed": state.inference_failed,
        "rounds": state.round_index,
        "max_rounds": state.max_rounds,
        "edge_counts": dict(state.edge_counts),
    }


def declared_call_ids(state: CompareState) -> list[str]:
    """按声明顺序返回 tool_call_id 列表（乱序返回也归位到这一顺序）。"""
    return [call.tool_call_id for call in sorted(state.declared_calls, key=lambda c: c.seq)]


def mark_inference_failed(item: Any, *, reason: str) -> Any:
    """把条目压到「推理失败」终态，并把原因写进 ``summary``。

    只在**编排自身**无法收敛时调用（轮次上限耗尽），对应 :mod:`cxrc.state.lifecycle`
    跃迁表里的「已推理 → 推理失败」旁路：终态无出边，条目不会再被任何路径推进，
    只能由人工重新发起。超限时**绝不**假装跑完——留着一条没有结论的条目，
    比留一条看似正常的条目安全。
    """
    detail = str(reason).strip()
    if not detail:
        raise ValueError("推理失败必须写明原因：终态条目不再被推进，空原因无法复核")
    note = f"{ROUND_LIMIT_NOTE}：{detail}"
    summary = item.summary if note in item.summary else f"{item.summary} {note}"
    return replace(item, summary=summary, status=STATUS_STOW_FAILED)


class CompareGraph:
    """配对 → 推理 ⇄ 执行 → 编码 的轻量状态图。"""

    def __init__(
        self,
        *,
        pair: Callable[[dict[str, Any]], dict[str, Any]],
        encode: Callable[[CompareState], dict[str, Any]] = None,
        tool_args: dict[str, dict[str, Any]] | None = None,
        max_rounds: int = DEFAULT_MAX_ROUNDS,
    ) -> None:
        self.pair = pair
        self.encode = encode or default_encode
        #: 工具名 → 调用参数；由编排层在配对后按配对结果填
        self.tool_args = dict(tool_args or {})
        self.max_rounds = max_rounds

    # ---- 节点 -------------------------------------------------------

    def node_pair(self, state: CompareState) -> None:
        outcome = self.pair(state.request)
        state.item = outcome["item"]
        state.context = {k: v for k, v in outcome.items() if k != "item"}
        state.trace.append(f"{NODE_PAIR}: 条目 {getattr(state.item, 'item_id', '')} 已就位")

    def node_reason(self, state: CompareState) -> None:
        """推理节点：按登记处里已启用的工具发待办调用。

        超上限时**不发新调用**并置 :attr:`CompareState.inference_failed`——终止判定
        交给 :meth:`terminate`，本节点不自己决定去向。
        """
        state.calls = []
        state.round_index += 1
        if state.round_index > self.max_rounds:
            state.calls = []
            state.inference_failed = True
            state.trace.append(
                f"{NODE_REASON}: 第 {state.round_index} 轮已超上限 {self.max_rounds}，停止发起新工具"
            )
            return
        for name in state.registry.enabled_names():
            if name in state.called_names:
                continue
            state.seq_counter += 1
            state.calls.append(
                PendingCall(
                    seq=state.seq_counter,
                    tool_call_id=make_tool_call_id(state.idempotency_key, name, round_index=state.round_index),
                    name=name,
                    args=dict(self.tool_args.get(name, {})),
                )
            )
        state.declared_calls.extend(state.calls)
        state.trace.append(
            f"{NODE_REASON}: 第 {state.round_index} 轮发起 {len(state.calls)} 个待办工具"
        )

    def has_pending_calls(self, state: CompareState) -> bool:
        """条件边判定（对应源产品 ``has_tool_calls``）。"""
        return bool(state.calls)

    def route_edge(self, state: CompareState) -> str:
        """条件边：还有待办工具回推理节点，否则进编码节点；并记账次数。

        返回下一节点名。两次判定之外的情况（超限）不走这里，走 :meth:`terminate`。
        """
        if state.inference_failed:
            return self.terminate(state)
        if self.has_pending_calls(state):
            state.count_edge(EDGE_TO_REASON)
            state.trace.append(
                f"条件边 → {NODE_REASON}：待办工具 {len(state.calls)} 个，"
                f"本轮执行完回推理节点继续第 {state.round_index + 1} 轮"
            )
            return NODE_REASON
        state.count_edge(EDGE_TO_ENCODE)
        state.termination_reason = TERMINATION_NO_PENDING
        state.trace.append(f"条件边 → {NODE_ENCODE}：无待办工具，编排自然收敛")
        return NODE_ENCODE

    def terminate(self, state: CompareState) -> str:
        """轮次上限耗尽：标推理失败并写明原因，然后收进编码节点。

        不收进编码节点等于把条目丢在半路（没有产出、没有状态），所以这里仍然走
        ``encode``，只是条目状态已是「推理失败」，产出里带着终止原因。
        """
        if state.termination_reason != TERMINATION_ROUND_LIMIT:
            detail = (
                f"工具编排达到轮次上限 {self.max_rounds}，"
                f"已回收 {len(state.called_names)} 个工具结果，未执行轮次 {state.round_index} 起的待办"
            )
            state.termination_reason = TERMINATION_ROUND_LIMIT
            state.termination_detail = detail
            state.inference_failed = True
            state.item = mark_inference_failed(state.item, reason=detail)
            state.trace.append(f"{NODE_REASON}: {detail}；条目标为推理失败，不再重跑")
        state.count_edge(EDGE_TERMINATED)
        return NODE_ENCODE

    def node_execute(self, state: CompareState) -> None:
        """执行节点。``state.delivery_order`` 非空时按其顺序投递，模拟乱序返回。

        每个调用都套一层 ``try``：登记处已经把失败折成结果，这里再兜一道，
        保证**任何**单工具故障都不会顺着执行节点冒到整批跑批的调用方。
        结果一律按 ``tool_call_id`` 入字典，乱序投递与归位互不影响。
        """
        order = list(state.delivery_order)
        calls = sorted(state.calls, key=lambda c: c.seq)
        if order:
            rank = {call_id: i for i, call_id in enumerate(order)}
            calls.sort(key=lambda c: rank.get(c.tool_call_id, len(rank)))

        for call in calls:
            result = self.invoke_tool(state, call)
            state.results[result.tool_call_id] = result
            state.ledger.record(
                ToolCallLog(
                    timestamp=utcnow(),
                    tool_call_id=result.tool_call_id,
                    name=result.name,
                    args=result.args,
                    content=result.content,
                    status=result.status,
                    duration_ms=result.duration_ms,
                )
            )
            state.called_names.add(call.name)
            state.ordered_names.append(call.name)
        state.trace.append(f"{NODE_EXECUTE}: 回收 {len(calls)} 条工具结果（含不可用者）")

    @staticmethod
    def invoke_tool(state: CompareState, call: PendingCall) -> ToolResult:
        """调一个工具并把任何意外异常折成 ``unavailable`` 结果。"""
        try:
            return state.registry.invoke(
                call.name,
                call.args,
                idempotency_key=state.idempotency_key,
                round_index=state.round_index,
            )
        except Exception as exc:  # 登记处之外的意外（如自定义登记处实现有 bug）
            message = mask_text(f"{type(exc).__name__}: {exc}", state.secrets)
            state.trace.append(f"{NODE_EXECUTE}: 工具「{call.name}」异常已隔离：{message}")
            return ToolResult.failure(
                tool_call_id=call.tool_call_id,
                name=call.name,
                args=call.args,
                status=STATUS_UNAVAILABLE,
                message=message,
            )

    def node_encode(self, state: CompareState) -> None:
        # 定量锚点缺席时先在条目上打标并压回「待医师确认」——判定方向不动，
        # 但医师看到的是「缺依据」，不是「无异常」。已因超限标推理失败的条目不再
        # 往回压：终态无出边，压回「待医师确认」等于把失败伪装成待确认。
        if not state.inference_failed:
            missing = missing_quant_tools(state.registry, results=state.results.values())
            if missing:
                state.item = mark_anchor_missing(state.item, missing=missing)
                state.trace.append(f"{NODE_ENCODE}: 无定量锚点（{'、'.join(missing)}），条目已降为待人工确认")
            # 工具超时 / 异常是**与缺锚点并列**的第二种降级：条目标「工具不可用」，
            # 同样压回待确认、同样不碰判定方向。两条说明可叠加（锚点缺且工具挂）。
            faults = faults_from_results(state.results.values(), secrets=state.secrets)
            if faults:
                state.item = mark_tool_unavailable(state.item, faults)
                state.trace.append(
                    f"{NODE_ENCODE}: 工具不可用（{'、'.join(f.name for f in faults)}），条目已降为待人工确认"
                )
        state.output = self.encode(state)
        state.trace.append(f"{NODE_ENCODE}: 产出条目 {state.output.get('item_id', '')}")

    # ---- 驱动 -------------------------------------------------------

    def run(
        self,
        request: dict[str, Any],
        registry: ToolRegistry,
        *,
        idempotency_key: str = "",
        log_dir: str | Path | None = None,
        delivery_order: list[str] | None = None,
        availability: Any = None,
        secrets: Iterable[str] = (),
    ) -> GraphRun:
        """跑完整张图。失败以异常上抛；单工具失败不外泄。

        ``availability`` 为本次对比的工具可用性声明（见
        :func:`cxrc.agent.availability.resolve_availability` 支持的四种写法）；
        **默认 ``None`` 即按登记处原样启用**，只在装载失败时收窄。收窄动作发生在
        ``pair`` 之后、``reason`` 之前——可用性常取决于配对结果（例如本次没取到
        可比帧，连几何量测都不必发起）。

        ``secrets`` 是本次运行的凭据原文清单（由配置从环境变量读出）。它只在
        **留痕与故障文本**上生效：异常回显里的 token、``Authorization`` 头会被抹成
        ``***`` 后再落盘，业务字段一律不参与脱敏。
        """
        key = idempotency_key or derive_idempotency_key(request)
        secrets = tuple(s for s in secrets if s)
        state = CompareState(
            idempotency_key=key,
            request=request,
            registry=registry,
            ledger=ToolCallLedger(key, secrets=secrets),
            max_rounds=self.max_rounds,
            delivery_order=list(delivery_order or []),
            secrets=secrets,
        )

        self.node_pair(state)
        state.enablement = select_enabled_tools(registry, availability)
        state.trace.append(
            f"{NODE_PAIR}: 可用工具 {len(state.enablement.enabled)} 个，"
            f"跳过 {len(state.enablement.skipped)} 个"
        )

        # 入口边固定进推理节点：配对刚完成时还没有待办工具，条件边此刻判不出走向。
        # 此后每轮由条件边决定——还有待办工具就跑完本轮再回推理节点继续，
        # 没有待办工具就进编码节点；轮次耗尽则由 terminate() 标推理失败后收尾。
        self.node_reason(state)
        current = self.route_edge(state)
        while current == NODE_REASON:
            self.node_execute(state)
            self.node_reason(state)
            current = self.route_edge(state)
        if current != NODE_ENCODE:  # pragma: no cover - 条件边只产出上面两种去向
            raise RuntimeError(f"未知节点去向：{current}")
        self.node_encode(state)

        path = state.ledger.save(log_dir) if log_dir else None
        # 条目 ↔ 调用链绑定在编码之后立刻算好：编码产出的是声明顺序的调用列表，
        # 此刻绑定才能与「本次结论」严格对应，界面上展开到的永远是这一串。
        binding = bind_run(
            GraphRun(
                item=state.item,
                output=state.output,
                ledger=state.ledger,
                trace=state.trace,
            ),
            created_at=utcnow(),
        )
        return GraphRun(
            item=state.item,
            output=state.output,
            ledger=state.ledger,
            trace=state.trace,
            log_path=path,
            edge_counts=dict(state.edge_counts),
            termination_reason=state.termination_reason,
            termination_detail=state.termination_detail,
            inference_failed=state.inference_failed,
            rounds=state.round_index,
            max_rounds=self.max_rounds,
            binding=binding,
        )


__all__ = [
    "ANCHOR_MISSING_LABEL",
    "CompareGraph",
    "CompareState",
    "DEFAULT_MAX_ROUNDS",
    "EDGE_TERMINATED",
    "EDGE_TO_ENCODE",
    "EDGE_TO_REASON",
    "GraphRun",
    "ItemBinding",
    "NODE_ENCODE",
    "NODE_EXECUTE",
    "NODE_PAIR",
    "NODE_REASON",
    "PendingCall",
    "ROUND_LIMIT_NOTE",
    "STATUS_PENDING_CONFIRMATION",
    "STATUS_STOW_FAILED",
    "TERMINATION_NO_PENDING",
    "TERMINATION_ROUND_LIMIT",
    "derive_idempotency_key",
    "default_encode",
    "make_mainpath_pair",
    "mark_inference_failed",
]