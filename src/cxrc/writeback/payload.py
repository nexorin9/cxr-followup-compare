"""随访文档报文：字段规范 + 出站前的两道硬拦截。

一份随访文档报文要同时满足三件互相牵制的事，缺一件就不能发出去：

1. **对端能定位**——必须带幂等键（重发不重复写）、条目摘要（医师看得到结论）、
   依据帧引用（能点回原图核）。缺任何一项，对端只能存下一段无主的话。
2. **不能带身份**——本项目的身份纪律是「DB 列、日志、报文一律不落 PatientID /
   EMPI / 患者姓名」。随访文档是写进病历的，比审计台账更敏感，因此拦截放在
   **出站前**而不是落库前：:func:`assert_body_has_no_identity` 直接扫序列化
   后的报文全文（键名与取值都扫），命中即抛 :class:`FollowupIdentityLeak`。
3. **不能带诊断性措辞**——护栏拦下的措辞若原样出站，就等于绕开了
   :mod:`cxrc.sr.guardrails`。:func:`build_request` 在**构造阶段**就把每条
   条目的结论文本过一遍护栏，被拦的条目直接换成
   :data:`~cxrc.sr.guardrails.SAFE_FALLBACK_TEXT`，而不是发出去再解释。

报文键名用英文 snake_case：本模块的产物是**跨系统线格式**，字段名要经得起
对端 Java/Go 侧的 DTO 校验；界面文案与错误说明仍是中文，两层不混。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from ..dicomweb.receipt import IDENTITY_PATTERN, _EMPI_VALUE
from ..sr import guardrails

#: 报文 schema 版本。对端按此值挑解析分支，改字段规范必须同步升版。
SCHEMA_VERSION = "followup-doc/1"

#: 身份拦截的补充记号：随访文档里可能出现的其他身份字段名
_EXTRA_IDENTITY_PATTERN = (
    r"patient_?id|patientname|patient_name|empi|patientid|住院号|门诊号|身份证"
)
_EXTRA_IDENTITY = re.compile(_EXTRA_IDENTITY_PATTERN, re.IGNORECASE)


class FollowupIdentityLeak(RuntimeError):
    """报文里出现了患者身份明文。出站前拦下——不发，不静默替换。"""


@dataclass(frozen=True)
class EvidenceFrame:
    """一条依据帧引用：结论由哪张图支撑，医师据此点回原图核。"""

    sop_instance_uid: str
    series_instance_uid: str = ""
    view_position: str = ""
    study_date: str = ""

    def as_wire(self) -> dict[str, str]:
        return {
            "sop_instance_uid": self.sop_instance_uid,
            "series_instance_uid": self.series_instance_uid,
            "view_position": self.view_position,
            "study_date": self.study_date,
        }


@dataclass(frozen=True)
class PacsWritebackRef:
    """本次随访文档所依附的 SR 写回结果，用于两条写回面的互相追溯。"""

    sop_instance_uid: str
    result_code: str

    def as_wire(self) -> dict[str, str]:
        return {
            "sop_instance_uid": self.sop_instance_uid,
            "result_code": self.result_code,
        }


@dataclass(frozen=True)
class FollowupEntry:
    """一条对比结论的摘要。字段与 :class:`~cxrc.compare.delta.DifferenceItem`
    对齐，但**不带**窗口参数等纯计算中间量——病历里放这些只会干扰阅读。"""

    item_id: str
    verdict: str
    description: str
    delta_score: float = 0.0
    changed_pixel_ratio: float = 0.0
    now_study_uid: str = ""
    now_sop_uid: str = ""
    prior_study_uid: str = ""
    prior_sop_uid: str = ""
    #: 该条目是否被护栏拦下（被拦时 description 已是兜底文案）
    guarded: bool = False

    def as_wire(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "verdict": self.verdict,
            "delta_score": round(float(self.delta_score), 4),
            "changed_pixel_ratio": round(float(self.changed_pixel_ratio), 4),
            "description": self.description,
            "now_study_uid": self.now_study_uid,
            "now_sop_uid": self.now_sop_uid,
            "prior_study_uid": self.prior_study_uid,
            "prior_sop_uid": self.prior_sop_uid,
            "guarded": bool(self.guarded),
        }


@dataclass(frozen=True)
class FollowupDocRequest:
    """一次随访文档 POST 的完整报文（含幂等键与确认信息）。"""

    idempotency_key: str
    study_instance_uid: str
    entries: tuple[FollowupEntry, ...]
    accession_no: str = ""
    study_date: str = ""
    confirmed_by: str = ""
    confirmed_at: str = ""
    evidence_frames: tuple[EvidenceFrame, ...] = field(default_factory=tuple)
    pacs_writebacks: tuple[PacsWritebackRef, ...] = field(default_factory=tuple)
    schema_version: str = SCHEMA_VERSION

    def to_body(self) -> dict[str, Any]:
        """报文本体（Python 结构，未序列化）。"""
        return {
            "schema_version": self.schema_version,
            "idempotency_key": self.idempotency_key,
            "study_instance_uid": self.study_instance_uid,
            "accession_no": self.accession_no,
            "study_date": self.study_date,
            "confirmed_by": self.confirmed_by,
            "confirmed_at": self.confirmed_at,
            "entries": [e.as_wire() for e in self.entries],
            "evidence_frames": [f.as_wire() for f in self.evidence_frames],
            "pacs_writebacks": [w.as_wire() for w in self.pacs_writebacks],
        }

    def to_json(self) -> str:
        """线上真正发出去的字节文本。**出站前扫的就是这一份**，不是结构体。"""
        return json.dumps(self.to_body(), ensure_ascii=False, sort_keys=True)

    def headers(self, token: str) -> dict[str, str]:
        """请求头。凭据只在这里出现一次，值来自环境变量，不入日志不入台账。"""
        return {
            "Content-Type": "application/json; charset=utf-8",
            "Authorization": f"Bearer {token}",
            "Idempotency-Key": self.idempotency_key,
            "X-Schema-Version": self.schema_version,
        }


def assert_body_has_no_identity(body: str | dict[str, Any]) -> None:
    """扫报文全文（键名 + 取值），命中身份明文即抛错。

    扫的是**序列化后**的文本而不是 Python 结构：JSON 转义、大小写、全角
    字符这类绕过方式只有在字节层面才看得见，结构体的 ``in`` 判断看不出来。
    """
    blob = body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)
    hit = IDENTITY_PATTERN.search(blob) or _EMPI_VALUE.search(blob) or _EXTRA_IDENTITY.search(blob)
    if hit:
        raise FollowupIdentityLeak(
            f"随访文档报文里出现疑似患者身份明文「{hit.group(0)}」，已拦截出站"
        )


def entry_from_difference(item: Any, *, description: str | None = None) -> FollowupEntry:
    """把一条 :class:`~cxrc.compare.delta.DifferenceItem` 转成条目摘要。

    ``description`` 缺省用条目自带的 ``summary``。**护栏不在这里跑**——
    一条目护栏判定可能要连带审计，交给 :func:`build_request` 统一做，
    免得两处口径不一致。
    """
    return FollowupEntry(
        item_id=str(item.item_id),
        verdict=str(item.verdict),
        description=str(item.summary if description is None else description),
        delta_score=float(item.delta_score),
        changed_pixel_ratio=float(item.changed_pixel_ratio),
        now_study_uid=str(item.now_study_uid),
        now_sop_uid=str(item.now_sop_uid),
        prior_study_uid=str(item.prior_study_uid),
        prior_sop_uid=str(item.prior_sop_uid),
    )


def evidence_frames_from_uids(
    uids: Sequence[str], *, view_position: str = "", study_date: str = ""
) -> tuple[EvidenceFrame, ...]:
    """从一组 SOP Instance UID 构造依据帧引用。

    输入直接用 :func:`~cxrc.agent.binding.frame_instance_uids` 的输出——
    那里已做过 UID 形态判定与有序去重，这里不再重复一遍。
    """
    return tuple(
        EvidenceFrame(sop_instance_uid=uid, view_position=view_position, study_date=study_date)
        for uid in uids
        if uid
    )


def build_request(
    *,
    idempotency_key: str,
    study_instance_uid: str,
    entries: Iterable[Any],
    evidence_frames: Iterable[EvidenceFrame] = (),
    pacs_writebacks: Iterable[PacsWritebackRef] = (),
    accession_no: str = "",
    study_date: str = "",
    confirmed_by: str = "",
    confirmed_at: str = "",
    audit_recorder: Any = None,
) -> FollowupDocRequest:
    """组装一份**可直接出站**的随访文档报文。

    这一步是护栏唯一生效的位置：每条条目先过
    :func:`~cxrc.sr.guardrails.apply_guardrails`，被拦的条目结论文本替换为
    :data:`~cxrc.sr.guardrails.SAFE_FALLBACK_TEXT`，并在 ``guarded`` 上留痕。
    报文组装完立刻过一次 :func:`assert_body_has_no_identity`——**在客户端拿到
    报文之前**就拦下身份明文，而不是寄希望于调用方记得检查。

    ``audit_recorder`` 可注入护栏审计记录器（沿用 ``record_guardrail`` 的签名），
    为空时护栏只改文本、不落审计。
    """
    guarded_entries: list[FollowupEntry] = []
    for raw in entries:
        entry = raw if isinstance(raw, FollowupEntry) else entry_from_difference(raw)
        outcome = guardrails.apply_guardrails(
            verdict=entry.verdict,
            description=entry.description,
            item_id=entry.item_id,
            audit_recorder=audit_recorder,
            created_at=confirmed_at,
        )
        guarded_entries.append(
            FollowupEntry(
                item_id=entry.item_id,
                verdict=outcome.verdict,
                description=outcome.description,
                delta_score=entry.delta_score,
                changed_pixel_ratio=entry.changed_pixel_ratio,
                now_study_uid=entry.now_study_uid,
                now_sop_uid=entry.now_sop_uid,
                prior_study_uid=entry.prior_study_uid,
                prior_sop_uid=entry.prior_sop_uid,
                guarded=outcome.blocked,
            )
        )

    request = FollowupDocRequest(
        idempotency_key=idempotency_key,
        study_instance_uid=study_instance_uid,
        entries=tuple(guarded_entries),
        accession_no=accession_no,
        study_date=study_date,
        confirmed_by=confirmed_by,
        confirmed_at=confirmed_at,
        evidence_frames=tuple(evidence_frames),
        pacs_writebacks=tuple(pacs_writebacks),
    )
    assert_body_has_no_identity(request.to_json())
    return request


__all__ = [
    "SCHEMA_VERSION",
    "EvidenceFrame",
    "FollowupDocRequest",
    "FollowupEntry",
    "FollowupIdentityLeak",
    "PacsWritebackRef",
    "assert_body_has_no_identity",
    "build_request",
    "entry_from_difference",
    "evidence_frames_from_uids",
]