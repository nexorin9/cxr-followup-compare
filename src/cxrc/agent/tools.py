"""按需惰性加载的工具工厂。

对标参考产品 `medrax/agent/agent.py` 的 ``tools_to_use``：源产品按 agent 需要
从 9 个工具里挑可用的、只初始化挑中的那些；本模块把同一形状搬到对比任务上——
**工具默认只登记不加载**，第一次真正调用时才走工厂，加载结果按名缓存。

与源产品的差异（都是为了让「工具挂掉不拖垮一整批对比」）：

* 工具缺依赖时，工厂抛异常不外泄，转成 ``status="unavailable"`` 的结果留痕；
* 工具超时（``timeout_seconds > 0``）转成 ``status="timeout"``，同样留痕；
* 工具**返回值一律不做动态求值**：源产品 ``interface.py`` 用一行 ``eval``
  形态的表达式求值解析工具返回（``message.content`` 的第一个元素），那是注入面；
  本模块要求工具返回 ``dict`` / ``list`` / ``str``，序列化走 :func:`json.dumps`，
  回读统一走 :func:`cxrc.agent.structured.parse_object`（只经 JSON 解析）。

本模块同时把 :mod:`cxrc.agent.contracts` 的契约接进登记处：五类对比工具各带一张
入参表 / 返回值表，**缺字段、类型不符、越权字段一律拒收**，失败折叠成带可枚举
``error_code`` 的结果留痕，批次层不外泄异常。
"""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any, Callable

from .contracts import (
    ToolContract,
    ToolContractError,
    get_contract,
    known_tools,
    scrub_args,
    validate_args,
    validate_return,
)

STATUS_OK = "ok"
STATUS_ERROR = "error"
STATUS_UNAVAILABLE = "unavailable"
STATUS_TIMEOUT = "timeout"

#: 工具返回值允许的类型；其余一律视为协议违规（不 eval、不猜测）
ALLOWED_RESULT_TYPES = (dict, list, str, int, float, bool, type(None))


class ToolLoadError(RuntimeError):
    """工具工厂装载失败。

    ``message`` 保留**首次失败**时的完整文本（``异常类型: 异常消息``），因此
    命中失败缓存后的再次调用会给出与第一次逐字相同的内容——调用链指纹不受
    「重试了几次」影响。
    """

    def __init__(self, name: str, message: str, *, cached: bool = False) -> None:
        super().__init__(message)
        self.name = name
        self.message = message
        #: True 表示这是命中失败缓存后重放的，不是重新跑工厂
        self.cached = cached


def make_tool_call_id(idempotency_key: str, name: str, *, round_index: int = 0) -> str:
    """确定性调用 id：由幂等键 + 轮次 + 工具名推出，**不用随机 UUID**。

    随机 id 会让「同一幂等键重跑得到同一调用链指纹」失效——指纹里含调用 id。
    """
    payload = f"{idempotency_key}|{round_index}|{name}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"call_{name}_{digest}"


@dataclass(frozen=True)
class ToolResult:
    """一次工具调用的结果。``status`` 决定它是否影响编排走向。"""

    tool_call_id: str
    name: str
    args: dict[str, Any]
    content: str
    status: str = STATUS_OK
    duration_ms: float = 0.0
    #: 可枚举错误码（契约校验失败等）；正常结果为空串
    error_code: str = ""

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK

    def as_dict(self) -> dict[str, Any]:
        return {
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "args": self.args,
            "content": self.content,
            "status": self.status,
            "duration_ms": round(self.duration_ms, 3),
            "error_code": self.error_code,
        }

    @classmethod
    def failure(
        cls,
        *,
        tool_call_id: str,
        name: str,
        args: dict[str, Any],
        status: str,
        message: str,
        duration_ms: float = 0.0,
        error_code: str = "",
    ) -> "ToolResult":
        body: dict[str, Any] = {"error": message}
        if error_code:
            body["error_code"] = error_code
        return cls(
            tool_call_id=tool_call_id,
            name=name,
            args=scrub_args(args),
            content=json.dumps(body, ensure_ascii=False),
            status=status,
            duration_ms=duration_ms,
            error_code=error_code,
        )


@dataclass
class ToolSpec:
    """一个工具的登记项。``factory`` 只在首次调用时执行一次。

    ``contract`` 非空时，调用前后分别按 :mod:`cxrc.agent.contracts` 的入参表与
    返回值表校验；缺省（``None``）表示本工具不在五类契约内，按自由入参调用。
    """

    name: str
    factory: Callable[[], Callable[..., Any]]
    enabled: bool = True
    timeout_seconds: float = 0.0
    description: str = ""
    contract: ToolContract | None = None

    @property
    def purpose(self) -> str:
        """工具用途：优先取契约里的说法。"""
        return self.contract.purpose if self.contract else self.description


def serialize_result(value: Any, *, tool: str) -> str:
    """把工具返回值序列化成留痕文本。**不做 eval，不做隐式类型猜测**。"""
    if not isinstance(value, ALLOWED_RESULT_TYPES):
        raise TypeError(
            f"工具「{tool}」返回值类型 {type(value).__name__} 不在允许集合内；"
            "请返回 dict/list/标量，由编排层负责序列化"
        )
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


class ToolRegistry:
    """工具登记处：登记 → 按需加载 → 调用。禁用与缺失都不抛到批次层。"""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}
        self._loaded: dict[str, Callable[..., Any]] = {}
        #: 工具名 → 首次装载失败的原因文本（缓存住，不再重跑工厂）
        self._load_failures: dict[str, str] = {}
        #: 工具名 → 工厂实际被执行过的次数（用于核对「失败不反复重试」）
        self.load_attempts: dict[str, int] = {}
        #: 工厂实际执行顺序，用于测试「未调用前不加载」
        self.load_events: list[str] = []

    # ---- 登记与开关 -------------------------------------------------

    def register(
        self,
        name: str,
        factory: Callable[[], Callable[..., Any]],
        *,
        enabled: bool = True,
        timeout_seconds: float = 0.0,
        description: str = "",
        contract: ToolContract | None = None,
    ) -> "ToolRegistry":
        if name in self._specs:
            raise ValueError(f"工具「{name}」重复登记")
        self._specs[name] = ToolSpec(
            name=name,
            factory=factory,
            enabled=enabled,
            timeout_seconds=timeout_seconds,
            description=description,
            contract=contract,
        )
        return self

    def register_known(
        self,
        name: str,
        factory: Callable[[], Callable[..., Any]],
        *,
        enabled: bool = True,
        timeout_seconds: float = 0.0,
        description: str = "",
    ) -> "ToolRegistry":
        """按五类契约登记工具。

        工具名不在 :data:`cxrc.agent.contracts.CONTRACTS` 内时**拒绝登记**，
        抛 :class:`~cxrc.agent.contracts.ToolContractError`（错误码 ``E_TOOL_UNKNOWN``）——
        避免拼错的工具名悄悄进批次，等到运行时才以「未登记」面貌出现。
        """
        contract = get_contract(name)
        return self.register(
            name,
            factory,
            enabled=enabled,
            timeout_seconds=timeout_seconds,
            description=description or contract.description,
            contract=contract,
        )

    def contract_of(self, name: str) -> ToolContract | None:
        spec = self._specs.get(name)
        return spec.contract if spec else None

    def disable(self, name: str) -> None:
        """停用某工具（如 PACS 侧无定量锚点接口）。停用不清已加载缓存。"""
        self._spec(name).enabled = False

    def enable(self, name: str) -> None:
        self._spec(name).enabled = True

    def _spec(self, name: str) -> ToolSpec:
        try:
            return self._specs[name]
        except KeyError:
            raise KeyError(f"工具「{name}」未登记") from None

    # ---- 查询 -------------------------------------------------------

    def names(self) -> tuple[str, ...]:
        return tuple(self._specs)

    def enabled_names(self) -> tuple[str, ...]:
        return tuple(n for n, spec in self._specs.items() if spec.enabled)

    def disabled_names(self) -> tuple[str, ...]:
        return tuple(n for n, spec in self._specs.items() if not spec.enabled)

    def is_enabled(self, name: str) -> bool:
        return name in self._specs and self._specs[name].enabled

    def is_loaded(self, name: str) -> bool:
        return name in self._loaded

    # ---- 装载可用性 -------------------------------------------------

    def load_failure(self, name: str) -> str:
        """返回首次装载失败的原因文本；从未失败过则空串。"""
        return self._load_failures.get(name, "")

    def has_load_failure(self, name: str) -> bool:
        return name in self._load_failures

    def instantiation_count(self, name: str) -> int:
        """工厂被实际执行的次数。成功加载后恒为 1，失败后也恒为 1。"""
        return self.load_attempts.get(name, 0)

    def is_available(self, name: str) -> bool:
        """本次运行是否真的能用：已登记 + 未停用 + 未装载失败。"""
        return (
            name in self._specs
            and self._specs[name].enabled
            and name not in self._load_failures
        )

    def available_names(self) -> tuple[str, ...]:
        return tuple(n for n in self._specs if self.is_available(n))

    def forget(self, name: str) -> bool:
        """清掉某个工具的加载/失败缓存（院区补上权重后运维手动重试）。

        已登记的开关不受影响；未登记返回 False。
        """
        if name not in self._specs:
            return False
        self._loaded.pop(name, None)
        self._load_failures.pop(name, None)
        self.load_attempts.pop(name, None)
        return True

    # ---- 调用 -------------------------------------------------------

    def _load(self, spec: ToolSpec) -> Callable[..., Any]:
        """惰性加载：第一次调用才跑工厂。

        **成功与失败都缓存**：装载失败（如分类工具无本地权重、无 GPU）时把原因
        按名缓存住，后续调用直接重放同一份失败，不再反复实例化——一个坏工具
        不该在一批对比里被反复尝试几十次。
        """
        if spec.name in self._load_failures:
            raise ToolLoadError(spec.name, self._load_failures[spec.name], cached=True)
        if spec.name not in self._loaded:
            self.load_attempts[spec.name] = self.load_attempts.get(spec.name, 0) + 1
            try:
                impl = spec.factory()
            except Exception as exc:
                self._load_failures[spec.name] = f"{type(exc).__name__}: {exc}"
                raise ToolLoadError(spec.name, self._load_failures[spec.name]) from exc
            if not callable(impl):
                message = f"TypeError: 工具「{spec.name}」工厂未返回可调用对象"
                self._load_failures[spec.name] = message
                raise ToolLoadError(spec.name, message)
            self._loaded[spec.name] = impl
            self.load_events.append(spec.name)
        return self._loaded[spec.name]

    def invoke(
        self,
        name: str,
        args: dict[str, Any] | None = None,
        *,
        idempotency_key: str,
        round_index: int = 0,
    ) -> ToolResult:
        """调用一个工具。**任何失败都被折叠成一条带 status 的结果**，不外泄。"""
        args = dict(args or {})
        call_id = make_tool_call_id(idempotency_key, name, round_index=round_index)
        started = time.perf_counter()

        try:
            spec = self._spec(name)
        except KeyError as exc:
            return ToolResult.failure(
                tool_call_id=call_id,
                name=name,
                args=scrub_args(args),
                status=STATUS_UNAVAILABLE,
                message=str(exc),
                duration_ms=(time.perf_counter() - started) * 1000,
            )

        if not spec.enabled:
            return ToolResult.failure(
                tool_call_id=call_id,
                name=name,
                args=scrub_args(args),
                status=STATUS_UNAVAILABLE,
                message=f"工具「{name}」已停用",
                duration_ms=(time.perf_counter() - started) * 1000,
            )

        if spec.contract is not None:
            try:
                args = validate_args(spec.contract, args)
            except ToolContractError as exc:
                return ToolResult.failure(
                    tool_call_id=call_id,
                    name=name,
                    args=scrub_args(args),
                    status=STATUS_ERROR,
                    message=exc.message,
                    duration_ms=(time.perf_counter() - started) * 1000,
                    error_code=exc.code,
                )

        try:
            impl = self._load(spec)
        except ToolLoadError as exc:
            # 失败已按名缓存：本次与后续调用给出逐字相同的内容，指纹可复算
            return ToolResult.failure(
                tool_call_id=call_id,
                name=name,
                args=scrub_args(args),
                status=STATUS_UNAVAILABLE,
                message=str(exc),
                duration_ms=(time.perf_counter() - started) * 1000,
            )
        except Exception as exc:  # 缺依赖、缺模型权重、缺本地模型文件……
            return ToolResult.failure(
                tool_call_id=call_id,
                name=name,
                args=scrub_args(args),
                status=STATUS_UNAVAILABLE,
                message=f"{type(exc).__name__}: {exc}",
                duration_ms=(time.perf_counter() - started) * 1000,
            )

        try:
            if spec.timeout_seconds > 0:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(impl, **args)
                    value = future.result(timeout=spec.timeout_seconds)
            else:
                value = impl(**args)
            if spec.contract is not None:
                value = validate_return(spec.contract, value)
            content = serialize_result(value, tool=name)
        except FutureTimeout:
            return ToolResult.failure(
                tool_call_id=call_id,
                name=name,
                args=scrub_args(args),
                status=STATUS_TIMEOUT,
                message=f"工具「{name}」超过 {spec.timeout_seconds}s 未返回",
                duration_ms=(time.perf_counter() - started) * 1000,
            )
        except ToolContractError as exc:
            return ToolResult.failure(
                tool_call_id=call_id,
                name=name,
                args=scrub_args(args),
                status=STATUS_ERROR,
                message=exc.message,
                duration_ms=(time.perf_counter() - started) * 1000,
                error_code=exc.code,
            )
        except Exception as exc:
            return ToolResult.failure(
                tool_call_id=call_id,
                name=name,
                args=scrub_args(args),
                status=STATUS_ERROR,
                message=f"{type(exc).__name__}: {exc}",
                duration_ms=(time.perf_counter() - started) * 1000,
            )

        return ToolResult(
            tool_call_id=call_id,
            name=name,
            args=scrub_args(args),
            content=content,
            status=STATUS_OK,
            duration_ms=(time.perf_counter() - started) * 1000,
        )


def build_compare_registry(
    factories: dict[str, Callable[[], Callable[..., Any]]],
    *,
    enabled: tuple[str, ...] | None = None,
    timeout_seconds: float = 0.0,
) -> "ToolRegistry":
    """按五类契约登记一整套对比工具。

    ``factories`` 只需给出 :data:`cxrc.agent.contracts.TOOL_ORDER` 中的工具工厂；
    未给出的工具视为该院区暂不具备（如 PACS 侧无定量锚点接口），不登记。
    传入契约外的工具名会直接抛 ``E_TOOL_UNKNOWN``。
    """
    registry = ToolRegistry()
    for name in known_tools():
        factory = factories.get(name)
        if factory is None:
            continue
        registry.register_known(
            name,
            factory,
            enabled=True if enabled is None else name in enabled,
            timeout_seconds=timeout_seconds,
        )
    return registry


__all__ = [
    "ALLOWED_RESULT_TYPES",
    "STATUS_ERROR",
    "STATUS_OK",
    "STATUS_TIMEOUT",
    "STATUS_UNAVAILABLE",
    "ToolLoadError",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "build_compare_registry",
    "make_tool_call_id",
    "serialize_result",
]