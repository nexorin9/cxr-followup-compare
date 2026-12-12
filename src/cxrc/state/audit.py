"""审计台账：按**检查号**把一次复查的完整链条聚成一条时间线，并导出留档文件。

质控医在内审时被问的不是「机器判了什么」，而是「这单从配对到写回，中间谁在
哪一步动过手」。本模块把散在九张表里的记录按 ``item_id`` 挂回检查号，再按
时间戳合并成一条可重放的轨迹，并导出一份结构化 JSON 供内审留档。

**不含任何患者身份**：明细字段是**白名单**逐字段挑出来的（见 `_DETAIL_FIELDS`），
不是把整行 ``SELECT *`` 塞进去——库结构将来若被人手加了一列，这条白名单不会
顺带把它带出去。导出落盘前再对成品文本做一次身份键扫描，命中即拒写。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from .db import FORBIDDEN_COLUMNS, ItemStore

#: 导出文件的格式标识。内审拿到一份文件，先看它是不是本格式导出的。
LEDGER_SCHEMA = "cxrc-audit-ledger/1"

#: 台账各段的名称。顺序即内审叙事的顺序：条目 → 配对状态 → 工具链 → 模型 →
#: 医师签字 → 防护 → 写回回执 → 写回失败。同一时刻多段并存时按此排，
#: 保证同一份库导两次得到逐字节一致的时间线。
SEGMENT_ORDER: tuple[str, ...] = (
    "item",
    "transition",
    "tool_chain",
    "model_call",
    "confirmation",
    "guardrail",
    "writeback",
    "writeback_failure",
)

#: 每段在时间线里**允许出现**的字段（白名单）。
#:
#: 逐字段挑而不是整行搬运：库里将来若被人手加了列，白名单不会顺带把它带出去。
#: 任何身份类列名都不在白名单里，也不允许被加进来。
#:
#: ``item_id`` 每段都带：它是内审读台账时的连线键——没有它，留档文件里
#: 「这几段是同一次复查」只能靠猜。
_DETAIL_FIELDS: dict[str, tuple[str, ...]] = {
    "item": (
        "item_id",
        "verdict", "status", "delta_score", "changed_pixel_ratio", "summary",
        "now_series_uid", "prior_series_uid", "now_study_uid", "prior_study_uid",
    ),
    "transition": ("item_id", "from_status", "to_status", "reason"),
    "tool_chain": (
        "item_id",
        "tool_call_ids", "tool_names", "call_count", "inference_ms",
        "chain_fingerprint",
    ),
    "model_call": (
        "item_id",
        "model_name", "protocol", "endpoint_host", "status", "error_kind",
        "attempts", "duration_ms", "total_tokens", "api_key_masked",
    ),
    "confirmation": (
        "item_id", "action", "original_summary", "final_summary", "reason",
    ),
    "guardrail": (
        "item_id",
        "rule_ids", "rule_labels", "matched_terms",
        "original_verdict", "fallback_verdict",
    ),
    "writeback": (
        "item_id",
        "result_code", "http_status", "outbound_attempts", "peer_message",
        "confirmed_by", "confirmed_at",
    ),
    "writeback_failure": (
        "item_id",
        "result_code", "http_status", "peer_message", "outbound_attempts",
        "retryable", "rolled_back", "item_status_before", "item_status_after",
    ),
}

#: 各段的事件时间取自哪一列（按顺序取第一个非空值）。
#:
#: 写回台账特殊：优先 ``receipted_at``（对端应答落库时刻），没记时才退回
#: ``written_at``（本方记账时刻）。用 ``created_at`` 会把「对端何时应」与
#: 「我方何时记」混成一个时间。
_AT_COLUMNS: dict[str, tuple[str, ...]] = {
    "item": ("created_at",),
    "transition": ("created_at",),
    "tool_chain": ("created_at",),
    "model_call": ("created_at",),
    "confirmation": ("created_at",),
    "guardrail": ("created_at",),
    "writeback": ("receipted_at", "written_at"),
    "writeback_failure": ("created_at",),
}

#: 身份标识的正则。导出成品文本**逐字符**扫，命中即拒写。
#:
#: 覆盖 PatientID / PatientName / PatientBirthDate / PatientSex / PatientAge
#: 及其 ``_`` ``-`` 空格连写变体，以及 EMPI。宁可误报：内审留档宁可多扫一遍。
IDENTITY_PATTERN = re.compile(
    r"patient[\s_\-]?(?:id|name|birth[\s_\-]?date|sex|age)"
    r"|\bempi\b"
    r"|patient",
    re.IGNORECASE,
)


class PatientIdentityLeak(ValueError):
    """台账里出现患者身份键。

    审计台账只认检查号、条目 id 与 StudyInstanceUID。身份不是「忘了脱敏」，
    是不允许进这条链路——宁可让导出失败，也不让文件落盘后再解释。
    """


@dataclass(frozen=True)
class LedgerEvent:
    """时间线上的一个环节（谁、在哪一步、动了什么）。"""

    seq: int
    at: str
    segment: str
    item_id: str
    actor: str
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "at": self.at,
            "segment": self.segment,
            "item_id": self.item_id,
            "actor": self.actor,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class LedgerView:
    """一个检查号下的完整审计视图。"""

    accession_no: str
    items: list[dict[str, Any]] = field(default_factory=list)
    events: list[LedgerEvent] = field(default_factory=list)
    segments: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def segment(self, name: str) -> list[dict[str, Any]]:
        """取某一段的原始记录。未知名段返回空列表而不是抛错。"""
        return self.segments.get(name, [])

    def as_dict(self) -> dict[str, Any]:
        return {
            "accession_no": self.accession_no,
            "item_count": len(self.items),
            "event_count": len(self.events),
            "items": self.items,
            "timeline": [e.as_dict() for e in self.events],
            "segments": {name: self.segments[name] for name in SEGMENT_ORDER},
        }


def _detail(segment: str, row: dict[str, Any]) -> dict[str, Any]:
    """按白名单挑字段，并把 JSON 文本列还原成 list。"""
    detail: dict[str, Any] = {}
    for field_name in _DETAIL_FIELDS[segment]:
        if field_name not in row:
            continue
        value = row[field_name]
        if field_name in ("tool_call_ids", "tool_names") and isinstance(value, str):
            try:
                value = json.loads(value or "[]")
            except json.JSONDecodeError:
                value = []
        detail[field_name] = value
    return detail


def _event_at(segment: str, row: dict[str, Any]) -> str:
    for column in _AT_COLUMNS[segment]:
        value = row.get(column)
        if value:
            return str(value)
    return ""


def _event_actor(segment: str, row: dict[str, Any]) -> str:
    """谁动的手。医师段与写回段有署名人，其余段是系统或工具署名。"""
    if segment == "confirmation":
        return str(row.get("actor") or "")
    if segment == "transition":
        return str(row.get("actor") or "系统")
    if segment == "writeback":
        return str(row.get("confirmed_by") or "系统")
    return "系统"


def scan_for_patient_identity(text: str) -> list[str]:
    """在导出成品文本里找身份标识，返回命中的片段（去重）。"""
    return sorted({match.group(0) for match in IDENTITY_PATTERN.finditer(text)})


def scan_keys_for_patient_identity(payload: Any, _path: str = "") -> list[str]:
    """递归走导出字典的**键**，命中身份列名即返回路径。

    键扫描与文本扫描互补：正文里的「姓名」二字不该让文件写不出去（医师署
    名可能带科室与称谓），但一个叫 ``patient_id`` 的键一定是错的。
    """
    hits: list[str] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            normalized = str(key).lower().replace(" ", "_")
            if normalized in FORBIDDEN_COLUMNS or IDENTITY_PATTERN.search(str(key)):
                hits.append(f"{_path}{key}")
            hits.extend(scan_keys_for_patient_identity(value, f"{_path}{key}."))
    elif isinstance(payload, (list, tuple)):
        for index, value in enumerate(payload):
            hits.extend(scan_keys_for_patient_identity(value, f"{_path}[{index}]."))
    return hits


def assert_no_patient_identity_in(payload: Any, text: str | None = None) -> None:
    """导出前的硬闸：键与正文都干净才放行。"""
    bad_keys = scan_keys_for_patient_identity(payload)
    if bad_keys:
        raise PatientIdentityLeak(f"台账出现患者身份键：{bad_keys[:5]}")
    bad_text = scan_for_patient_identity(text if text is not None else json.dumps(
        payload, ensure_ascii=False
    ))
    if bad_text:
        raise PatientIdentityLeak(f"台账正文出现患者身份标识：{bad_text[:5]}")


def safe_filename_component(accession_no: str) -> str:
    """把检查号压成可安全当文件名的片段（挡掉路径穿越与非法字符）。"""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(accession_no)).strip("._-")
    return cleaned or "unknown-accession"


def utcnow() -> str:
    """导出时间。ISO 8601 带时区，与状态机留痕同一口径。"""
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


class AuditLedger:
    """按检查号查询审计台账，并导出内审留档文件。"""

    def __init__(self, store: ItemStore) -> None:
        self._store = store

    # -- 查询 -------------------------------------------------------------
    def query(self, accession_no: str) -> LedgerView:
        """聚出这次复查的完整链条。

        先跑一次库结构自检（``assert_no_patient_identity``）：有身份列的库不
        进查询路径，即便当次结果碰巧没带出来——留档文件的可信度来自「这条链
        路从头到尾都拿不到身份」，不是来自「这次恰好没查」。
        """
        self._store.assert_no_patient_identity()
        items = self._store.list_items(accession_no=accession_no)
        segments: dict[str, list[dict[str, Any]]] = {name: [] for name in SEGMENT_ORDER}
        pending: list[tuple[str, str, str, dict[str, Any], int]] = []

        for item in items:
            item_id = str(item["item_id"])
            pairs: list[tuple[str, Sequence[dict[str, Any]]]] = (
                ("item", (item,)),
                ("transition", self._store.list_transitions(item_id)),
                ("tool_chain", self._rows(self._store.list_bindings, item_id)),
                ("model_call", self._store.list_model_calls(item_id=item_id)),
                ("confirmation", self._store.list_confirmations(item_id)),
                ("guardrail", self._store.list_guardrail_hits(item_id=item_id)),
                ("writeback", self._store.list_writebacks(item_id=item_id)),
                ("writeback_failure", self._store.list_writeback_failures(item_id=item_id)),
            )
            for segment, rows in pairs:
                for order, row in enumerate(rows):
                    segments[segment].append(_detail(segment, dict(row)))
                    pending.append(
                        (segment, _event_at(segment, dict(row)), item_id, dict(row), order)
                    )

        return LedgerView(
            accession_no=accession_no,
            items=[_detail("item", item) for item in items],
            events=self._merge(pending),
            segments=segments,
        )

    def _rows(self, lister, item_id: str) -> list[dict[str, Any]]:
        """``list_bindings()`` 收窄到单个条目（它是全表读的，签名不带参数）。"""
        return [row for row in lister() if str(row.get("item_id")) == item_id]

    def _merge(
        self, pending: Iterable[tuple[str, str, str, dict[str, Any], int]]
    ) -> list[LedgerEvent]:
        """把各段记录按事件时间合成一条**非递减**时间线。

        排序键 `(时间, 段序, item_id, 段内次序)`：时间相同时用段序而不是原
        始表顺序收尾，这样同一份库导两次逐字节一致，内审可以对得上。
        """
        ordered = sorted(
            pending,
            key=lambda entry: (
                entry[1],
                SEGMENT_ORDER.index(entry[0]),
                entry[2],
                entry[4],
            ),
        )
        return [
            LedgerEvent(
                seq=index + 1,
                at=at,
                segment=segment,
                item_id=item_id,
                actor=_event_actor(segment, row),
                detail=_detail(segment, row),
            )
            for index, (segment, at, item_id, row, _order) in enumerate(ordered)
        ]

    # -- 导出 -------------------------------------------------------------
    def build_payload(
        self, view: LedgerView, *, exported_by: str = "", exported_at: str = ""
    ) -> dict[str, Any]:
        """内审留档文件的结构化内容（先在内存里成型，落盘前再过闸）。"""
        return {
            "schema": LEDGER_SCHEMA,
            "accession_no": view.accession_no,
            "exported_at": exported_at or utcnow(),
            "exported_by": exported_by,
            **view.as_dict(),
        }

    def export(
        self,
        accession_no: str,
        dest: str | Path,
        *,
        exported_by: str = "",
        exported_at: str = "",
    ) -> Path:
        """导出一份内审留档文件，返回落盘路径。

        先在内存里成型并扫过身份闸，再落盘——文件一旦存在就会被邮件发出去、
        被归档进病案，事后补救的成本远高于这一步的正则扫描。
        """
        view = self.query(accession_no)
        payload = self.build_payload(
            view, exported_by=exported_by, exported_at=exported_at
        )
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        assert_no_patient_identity_in(payload, text)
        path = Path(dest)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
        return path


def export_ledger(
    store: ItemStore,
    accession_no: str,
    dest: str | Path,
    *,
    exported_by: str = "",
    exported_at: str = "",
) -> Path:
    """便捷入口：一次查询一次导出。"""
    return AuditLedger(store).export(
        accession_no, dest, exported_by=exported_by, exported_at=exported_at
    )


__all__ = [
    "AuditLedger",
    "LEDGER_SCHEMA",
    "SEGMENT_ORDER",
    "IDENTITY_PATTERN",
    "LedgerEvent",
    "LedgerView",
    "PatientIdentityLeak",
    "assert_no_patient_identity_in",
    "export_ledger",
    "safe_filename_component",
    "scan_for_patient_identity",
    "scan_keys_for_patient_identity",
    "utcnow",
]
