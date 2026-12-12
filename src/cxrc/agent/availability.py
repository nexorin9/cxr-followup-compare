"""按本次对比的实际可用性选择启用工具集合。

参考产品 `medrax/agent/agent.py` 的 ``tools_to_use``：模型只从**挑出来的**工具里
选，源侧把「这套工具能不能用」的判断放在构造 agent 的时候。融合后搬到对比任务上，
判断的位置换到**每条对比**（同一次跑批里不同检查号未必同样有定量能力），并补上
参考产品没有的两件事：

1. **不可用的工具不进待办列表**：停用 / 装载失败的工具当不存在，其余工具照常跑，
   整批不中断；
2. **缺定量锚点要写在条目上**：定量工具缺席时条目标「无定量锚点」并降为待人工确认，
   不许悄悄给出一个看起来「无异常」的结论。

可用性来源三种写法（都不抛到批次层）：

* ``None``：按登记处原样，只把**装载失败**的工具视为不可用；
* ``Mapping[str, bool]``：逐工具给开关，缺键视为可用；
* ``Iterable[str]``：白名单，只启用列出的；
* ``Callable[[str], bool]``：按工具名现场判断（例如查配置里有没有分类服务地址）；
  判断本身抛异常按不可用处理，原因进 ``ToolEnablement.reasons``。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Mapping

from ..compare.delta import STATUS_PENDING_CONFIRMATION, DifferenceItem
from .tools import ToolRegistry, ToolResult

#: 未启用定量工具时条目上的标注（与 spec「参考地基」一致）
ANCHOR_MISSING_LABEL = "无定量锚点"

#: 定量工具名前缀：``quant_anchor`` 等，决定条目是否挂得上可核对的定量锚点
QUANT_TOOL_PREFIX = "quant"

#: 条目被降级时的追加说明（不写诊断措辞，只说依据缺失）
ANCHOR_MISSING_NOTE = "无定量锚点：定量工具未装载，本条已降为待人工确认。"


@dataclass(frozen=True)
class ToolEnablement:
    """一次选择性启用的结果。``reasons`` 逐工具给出跳过原因，供留痕/界面展示。"""

    enabled: tuple[str, ...]
    skipped: tuple[str, ...]
    reasons: dict[str, str]

    def reason_of(self, name: str) -> str:
        return self.reasons.get(name, "")

    def as_dict(self) -> dict[str, Any]:
        return {
            "enabled": list(self.enabled),
            "skipped": list(self.skipped),
            "reasons": dict(self.reasons),
        }


def resolve_availability(
    registry: ToolRegistry,
    availability: Mapping[str, bool] | Iterable[str] | Callable[[str], bool] | None = None,
) -> tuple[dict[str, bool], dict[str, str]]:
    """算出逐工具可用性与原因。**已装载失败的工具一律判为不可用。**"""
    resolved: dict[str, bool] = {}
    reasons: dict[str, str] = {}

    whitelist: set[str] | None = None
    checker: Callable[[str], bool] | None = None
    if availability is None:
        pass
    elif isinstance(availability, Mapping):
        checker = lambda name: bool(availability.get(name, True))  # noqa: E731
    elif callable(availability):
        checker = availability
    else:
        whitelist = set(availability)

    for name in registry.names():
        ok = True
        reason = ""
        if whitelist is not None and name not in whitelist:
            ok, reason = False, "该院区本次未启用此工具"
        elif checker is not None:
            try:
                ok = bool(checker(name))
            except Exception as exc:  # 判断器自身不可靠 ⇒ 视为不可用，不外泄
                ok, reason = False, f"可用性判断失败：{type(exc).__name__}: {exc}"
            else:
                reason = "" if ok else "按本次对比可用性判定为不可用"
        if ok and registry.has_load_failure(name):
            ok, reason = False, f"工具装载失败：{registry.load_failure(name)}"
        resolved[name] = ok
        if reason:
            reasons[name] = reason

    return resolved, reasons


def select_enabled_tools(
    registry: ToolRegistry,
    availability: Mapping[str, bool] | Iterable[str] | Callable[[str], bool] | None = None,
) -> ToolEnablement:
    """就地按可用性停用工具，返回启用/跳过清单。

    只**新增**停用，不替调用方把已停用的工具重新打开——开关的最终归属在登记处，
    本函数只按本次对比的实际能力收窄。不会抛异常。
    """
    resolved, reasons = resolve_availability(registry, availability)
    for name in registry.names():
        if not resolved.get(name, True) and registry.is_enabled(name):
            registry.disable(name)

    # 报告里要覆盖**调用前就已停用**的工具（同批次上一条收窄的结果、院区配置的
    # 默认停用），否则「为什么这条没跑」在界面上就答不上来。
    skipped: list[str] = []
    for name in registry.names():
        if registry.is_enabled(name):
            continue
        skipped.append(name)
        reasons.setdefault(name, "调用前已停用")

    return ToolEnablement(
        enabled=registry.enabled_names(),
        skipped=tuple(skipped),
        reasons=reasons,
    )


def quant_tool_names(registry: ToolRegistry) -> tuple[str, ...]:
    """登记处里的定量工具（名字以 ``quant`` 开头）。"""
    return tuple(n for n in registry.names() if n.startswith(QUANT_TOOL_PREFIX))


def missing_quant_tools(
    registry: ToolRegistry,
    *,
    results: Iterable[ToolResult] = (),
) -> tuple[str, ...]:
    """定量工具里**没有拿到可用结果**的那些。

    判据有二（任一即算缺）：工具不可用（停用 / 装载失败），或调用了但结果非 ok。
    """
    failed = {r.name for r in results if not r.ok}
    return tuple(
        name
        for name in quant_tool_names(registry)
        if not registry.is_available(name) or name in failed
    )


def mark_anchor_missing(
    item: DifferenceItem,
    *,
    missing: Iterable[str] = (),
) -> DifferenceItem:
    """给缺定量锚点的条目打标并降为待人工确认。

    只做两件事，不碰判定方向：``summary`` 追加缺锚点说明、``status`` 压回
    ``待医师确认``。已是该状态时只追加说明一次（重跑不叠加）。
    """
    missing = tuple(missing)
    if not missing:
        return item
    note = f"{ANCHOR_MISSING_NOTE}（未装载工具：{'、'.join(missing)}）"
    summary = item.summary if note in item.summary else f"{item.summary} {note}"
    return replace(item, summary=summary, status=STATUS_PENDING_CONFIRMATION)


__all__ = [
    "ANCHOR_MISSING_LABEL",
    "ANCHOR_MISSING_NOTE",
    "QUANT_TOOL_PREFIX",
    "ToolEnablement",
    "mark_anchor_missing",
    "missing_quant_tools",
    "quant_tool_names",
    "resolve_availability",
    "select_enabled_tools",
]
