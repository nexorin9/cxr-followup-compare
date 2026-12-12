"""工具调用留痕与可复算指纹。

对标参考产品 `medrax/agent/agent.py` 的 `ToolCallLog`：每次工具调用落一条
`(timestamp, tool_call_id, name, args, content)`，写成 `logs/tool_calls_*.json`。
本模块在此之上补两件参考产品没有、而质控审计必须有的事：

1. **落盘文件名带幂等键**：同一幂等键重跑会覆盖同一份留痕文件，便于质控医
   直接比对「这次和上次算出来是不是同一」；
2. **指纹可复算**：``chain_fingerprint()`` 只取 ``(tool_call_id, name, args,
   content, status)`` 的规范序列化再排序，**不含时间戳与耗时**——因此工具
   乱序返回、耗时抖动都不影响指纹，同一幂等键两次跑出同一串调用链即同一指纹。

**脱敏纪律**：`args` / `content` 里不允许出现患者可识别明细（`PatientID` /
`EMPI` 原值）。写入前由 :meth:`ToolCallLedger.record` 做一次明文扫描，命中即
抛错——宁可漏一条留痕，也不把身份写进审计文件。
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from .structured import SOURCE_TOOL, parse_object

#: 留痕里禁止出现的身份明文键名（大小写不敏感）
FORBIDDEN_KEY_PATTERN = re.compile(r"patient_?id|empi|patientname|patient_name", re.IGNORECASE)

#: 落盘文件名前缀，与参考产品 `tool_calls_{...}.json` 保持同族命名
LOG_PREFIX = "tool_calls"

#: 规范化时剔除的「每次跑都变」字段名（键名小写比较）。
#: 只剔这些**过程量**；测量值（如面积、位移 mm）留在指纹里，
#: 否则真正的读片差异会被当成抖动抹平。
VOLATILE_KEYS = frozenset(
    {
        "duration_ms",
        "elapsed_ms",
        "elapsed",
        "latency_ms",
        "timestamp",
        "started_at",
        "finished_at",
        "created_at",
        "saved_at",
        "wall_clock",
    }
)

#: 文本里逐次变化的时间戳，统一替成占位符再进指纹
_TIMESTAMP_PATTERNS = (
    re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[+-]\d{2}:?\d{2}|Z)?"),
    re.compile(r"\b1\d{12}\b"),
)


def _canonical_text(text: str) -> str:
    """把文本里的墙钟时间戳换成占位符。"""
    for pattern in _TIMESTAMP_PATTERNS:
        text = pattern.sub("<TS>", text)
    return text


def canonicalize_value(value: Any) -> Any:
    """把 args / content 里的负载规范化：排序键、剔过程量、去时间戳。

    规范化只做三件事——**不改变语义**：

    1. ``dict`` 按键排序（同一次调用 args 键序不同不算两次调用）；
    2. 剔除 :data:`VOLATILE_KEYS` 里的过程量（耗时、墙钟时刻）；
    3. 文本里的 ISO 时间戳换成 ``<TS>``。

    测量值、UID、状态码原样保留，因此**内容真的变了指纹就会变**。
    """
    if isinstance(value, dict):
        return {
            key: canonicalize_value(item)
            for key, item in sorted(value.items(), key=lambda kv: str(kv[0]))
            if str(key).lower() not in VOLATILE_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [canonicalize_value(item) for item in value]
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, str):
        return _canonical_text(value)
    return value


def canonicalize_content(content: str) -> str:
    """规范化 ``content``：能当 JSON 解析就按结构规范化，否则按文本剔时间戳。

    解析走 :func:`cxrc.agent.structured.parse_object`（与工具返回、模型输出同一入口，
    只经 json.loads，不执行返回文本），解析不过即按文本处理，不抛异常。
    """
    parsed = parse_object(content, source=SOURCE_TOOL, tool="tool_call_log")
    if parsed.ok:
        return json.dumps(
            canonicalize_value(parsed.value), sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
    return _canonical_text(content)


class IdentityLeakError(RuntimeError):
    """留痕里出现了患者可识别明文。写盘前拦下，不做静默脱敏替换。"""


@dataclass(frozen=True)
class ToolCallLog:
    """一条工具调用留痕。字段与参考产品 `ToolCallLog` 一一对应，另加 status。"""

    timestamp: str
    tool_call_id: str
    name: str
    args: Any
    content: str
    status: str = "ok"
    duration_ms: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "args": self.args,
            "content": self.content,
            "status": self.status,
            "duration_ms": round(self.duration_ms, 3),
        }

    @property
    def canonical(self) -> str:
        """参与指纹计算的规范串：与到达顺序、耗时、时间戳均无关。

        ``args`` 排序键并剔过程量，``content`` 按结构规范化（见
        :func:`canonicalize_content`）；测量值不剔，内容变则指纹变。
        """
        return "|".join(
            [
                self.tool_call_id,
                self.name,
                json.dumps(
                    canonicalize_value(self.args),
                    sort_keys=True,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                canonicalize_content(self.content),
                self.status,
            ]
        )


def utcnow() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _redact_values(payload: Any, secrets: tuple[str, ...]) -> Any:
    """递归把字符串里的凭据原文抹掉；非字符串原样返回。"""
    from .faults import mask_text

    if isinstance(payload, dict):
        return {key: _redact_values(value, secrets) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [_redact_values(item, secrets) for item in payload]
    if isinstance(payload, str):
        return mask_text(payload, secrets)
    return payload


def _redact_entry(entry: ToolCallLog, secrets: tuple[str, ...]) -> ToolCallLog:
    """留痕落盘前的凭据脱敏。没有凭据时原样返回（同对象，便于比对）。"""
    from .faults import mask_text

    if not secrets:
        return entry
    return replace(
        entry,
        args=_redact_values(entry.args, secrets),
        content=mask_text(entry.content, secrets),
    )


def assert_no_identity(payload: Any, *, where: str) -> None:
    """递归扫描 payload，出现身份明文键即抛 :class:`IdentityLeakError`。"""
    if isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(key, str) and FORBIDDEN_KEY_PATTERN.search(key):
                raise IdentityLeakError(f"{where} 出现患者身份键「{key}」，已拦截写盘")
            assert_no_identity(value, where=where)
    elif isinstance(payload, (list, tuple)):
        for item in payload:
            assert_no_identity(item, where=where)
    elif isinstance(payload, str):
        # EMPI 原值形如 DEMO-EMPI-0001；只拦本项目自用的 EMPI 记号前缀
        if re.search(r"EMPI-\d{3,}", payload):
            raise IdentityLeakError(f"{where} 文本里出现疑似 EMPI 原值，已拦截写盘")


def key_digest(idempotency_key: str) -> str:
    """幂等键 → 8 位摘要（落盘文件名与回读定位都用它）。"""
    return hashlib.sha256(idempotency_key.encode("utf-8")).hexdigest()[:8]


def ledger_filename(idempotency_key: str) -> str:
    """按幂等键分文件的文件名。**不含时间戳**：同一幂等键只会有一份留痕。"""
    return f"{LOG_PREFIX}_{key_digest(idempotency_key)}.json"


class ToolCallLedger:
    """一次编排运行的工具调用台账。绑定幂等键，供复算与审计展开。

    ``secrets`` 是本次运行的凭据原文清单（由配置从环境变量读出后传入）。
    写盘前先按 :func:`cxrc.agent.faults.mask_text` 把凭据与请求头抹掉——
    **异常文本是最容易把 token 带出来的地方**（上游 401 会把
    ``Authorization`` 头原样回显），故障留痕同样要过这道闸。
    """

    def __init__(self, idempotency_key: str, *, secrets: Iterable[str] = ()) -> None:
        self.idempotency_key = idempotency_key
        self.secrets = tuple(s for s in secrets if s)
        self._entries: list[ToolCallLog] = []

    def record(self, entry: ToolCallLog) -> ToolCallLog:
        """记一条留痕。写盘前先脱敏凭据，再做身份明文扫描（命中即拒）。"""
        entry = _redact_entry(entry, self.secrets)
        assert_no_identity(entry.args, where=f"工具 {entry.name} 的 args")
        assert_no_identity(entry.content, where=f"工具 {entry.name} 的 content")
        self._entries.append(entry)
        return entry

    def extend(self, entries: Iterable[ToolCallLog]) -> None:
        for entry in entries:
            self.record(entry)

    @property
    def entries(self) -> tuple[ToolCallLog, ...]:
        return tuple(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def names(self) -> tuple[str, ...]:
        return tuple(entry.name for entry in self._entries)

    def fingerprint(self) -> str:
        """调用链指纹：同一幂等键、同一工具链 ⇒ 同一指纹。"""
        canonical = sorted(entry.canonical for entry in self._entries)
        payload = self.idempotency_key + "||" + "\n".join(canonical)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def to_json(self) -> str:
        return json.dumps(
            {
                "idempotency_key": self.idempotency_key,
                "fingerprint": self.fingerprint(),
                "saved_at": utcnow(),
                "tool_calls": [entry.as_dict() for entry in self._entries],
            },
            ensure_ascii=False,
            indent=2,
        )

    def save(self, directory: str | Path) -> Path:
        """落盘到 ``<directory>/tool_calls_<幂等键摘要>.json``。

        **文件名只由幂等键决定**（不含墙钟时间戳）：同一幂等键重跑覆盖同一份
        留痕文件，质控医比对「这次和上次算出来是不是同一串」时不用去挑文件。
        写入时刻记在文件内的 ``saved_at`` 字段，不参与指纹。
        """
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        path = target / ledger_filename(self.idempotency_key)
        path.write_text(self.to_json(), encoding="utf-8")
        return path


@dataclass(frozen=True)
class ReplayCheck:
    """复算校验结果：落盘文件自身是否自洽，以及与给定指纹是否一致。"""

    found: bool
    idempotency_key: str
    recorded_fingerprint: str
    recomputed_fingerprint: str
    entry_count: int
    names: tuple[str, ...]
    tool_calls: tuple[ToolCallLog, ...]

    @property
    def self_consistent(self) -> bool:
        """文件里记的指纹 == 由文件内留痕重算出的指纹（没被改过）。"""
        return self.found and self.recorded_fingerprint == self.recomputed_fingerprint

    @property
    def matches(self) -> bool:
        return self.self_consistent

    def compare(self, fingerprint: str) -> bool:
        """本次运行的指纹是否与落盘留痕一致（同一幂等键重跑应恒为真）。"""
        return self.self_consistent and self.recomputed_fingerprint == fingerprint

    def summary(self) -> dict[str, Any]:
        return {
            "found": self.found,
            "idempotency_key": self.idempotency_key,
            "recorded_fingerprint": self.recorded_fingerprint,
            "recomputed_fingerprint": self.recomputed_fingerprint,
            "self_consistent": self.self_consistent,
            "entry_count": self.entry_count,
            "names": list(self.names),
        }


def _entry_from_dict(payload: dict[str, Any]) -> ToolCallLog:
    return ToolCallLog(
        timestamp=str(payload.get("timestamp", "")),
        tool_call_id=str(payload.get("tool_call_id", "")),
        name=str(payload.get("name", "")),
        args=payload.get("args"),
        content=str(payload.get("content", "")),
        status=str(payload.get("status", "ok")),
        duration_ms=float(payload.get("duration_ms", 0.0) or 0.0),
    )


def load_chain(directory: str | Path, idempotency_key: str) -> ToolCallLedger | None:
    """按幂等键回读调用链。文件不存在返回 ``None``（不抛异常，便于审计流程走通）。

    回读出来的 ledger **不持凭据清单**：留痕已脱敏，重新落盘也不会二次
    脱敏改变内容，因此回读后可原样再存，指纹不变。
    """
    path = Path(directory) / ledger_filename(idempotency_key)
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    ledger = ToolCallLedger(str(payload.get("idempotency_key") or idempotency_key))
    ledger.extend(_entry_from_dict(item) for item in payload.get("tool_calls", []))
    return ledger


def replay_check(
    directory: str | Path, idempotency_key: str, fingerprint: str | None = None
) -> ReplayCheck:
    """复算校验：读回落盘留痕，重算指纹，并与 ``fingerprint``（可选）比对。"""
    ledger = load_chain(directory, idempotency_key)
    if ledger is None:
        return ReplayCheck(
            found=False,
            idempotency_key=idempotency_key,
            recorded_fingerprint="",
            recomputed_fingerprint="",
            entry_count=0,
            names=(),
            tool_calls=(),
        )
    path = Path(directory) / ledger_filename(idempotency_key)
    payload = json.loads(path.read_text(encoding="utf-8"))
    return ReplayCheck(
        found=True,
        idempotency_key=ledger.idempotency_key,
        recorded_fingerprint=str(payload.get("fingerprint", "")),
        recomputed_fingerprint=ledger.fingerprint(),
        entry_count=len(ledger),
        names=ledger.names(),
        tool_calls=ledger.entries,
    )


__all__ = [
    "FORBIDDEN_KEY_PATTERN",
    "IdentityLeakError",
    "LOG_PREFIX",
    "ReplayCheck",
    "ToolCallLedger",
    "ToolCallLog",
    "VOLATILE_KEYS",
    "assert_no_identity",
    "canonicalize_content",
    "canonicalize_value",
    "key_digest",
    "ledger_filename",
    "load_chain",
    "replay_check",
    "utcnow",
]