"""M3 降级路径：把模型网关的失败信号映射为「无法判定」触发器。

网关只负责把失败分类（``CallMeta.error_kind``：超时 / 不可达 / HTTP / 凭据位 /
协议 / 结构化校验）如实报出来——**不抛业务异常，也不重试到成功**。本模块是
这条失败信号进入判定层的**唯一入口**，做三件事：

1. 失败分类 → 一句医师看得懂的中文原因，机器可读的分类码原样保留；
2. 走 :func:`cxrc.compare.entry.judge_entry` 统一判定入口触发 ④，
   **保留**确定性工具（统一窗归一后的像素路径）已经算出的结论与描述，
   并附「待人工补写」标记；
3. 把状态钉死在「待医师确认」，``writeback_allowed`` 恒 ``False``。

刻意不做的事：不猜概率、不填 0、不替模型编一句描述、不把条目推到「已回写」。
降级期间也**没有任何出站写回动作**——本模块不 import STOW 客户端，
物理上无法发起写回，测试用出站计数器守住这条不变式。

写在本网关包内而非 ``compare`` 包，是为了避开环状依赖：本模块消费
:class:`cxrc.gateway.model.ModelResult`，而网关已经依赖 ``compare``。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ..compare.delta import STATUS_PENDING_CONFIRMATION, VERDICT_INDETERMINATE
from ..compare.entry import VerdictSignals, judge_entry
from ..compare.indeterminate import (
    IndeterminateReason,
    VerdictOutcome,
)
from .model import (
    ERROR_AUTH,
    ERROR_HTTP,
    ERROR_PROTOCOL,
    ERROR_SCHEMA,
    ERROR_TIMEOUT,
    ERROR_UNREACHABLE,
    ModelResult,
)

#: 附在确定性结论后面的标记：这一条的描述缺了模型侧那一半，等人来补。
MANUAL_WRITE_FLAG = "待人工补写"

#: 失败分类 → 院内说法。新增分类必须同时补一条，否则展示成「分类未登记」。
KIND_LABELS: Mapping[str, str] = {
    ERROR_TIMEOUT: "模型调用超时",
    ERROR_UNREACHABLE: "模型端点不可达（连接被拒或域名解析失败）",
    ERROR_HTTP: "模型端点返回 HTTP 错误",
    ERROR_AUTH: "模型凭据位被拒（401/403）",
    ERROR_PROTOCOL: "模型响应不是合法 JSON 或结构不符协议",
    ERROR_SCHEMA: "模型结构化输出未通过 18 类征象锚点校验",
}

#: 未登记分类的兜底说法（分类码仍原样带出，便于运维定位）
UNKNOWN_KIND_LABEL = "模型调用失败（分类未登记）"


class DegradeContractError(ValueError):
    """降级路径的入参违约：成功结果不得当降级走，确定性结论不得为空。"""


@dataclass(frozen=True)
class DegradeDecision:
    """一次降级的结果：判定对象 + 失败分类 + 兜底描述。

    不变式：

    * ``status`` 恒为「待医师确认」，``writeback_allowed`` 恒 ``False``；
    * ``deterministic_summary`` 原样保留确定性工具结论，不被模型文案覆盖；
    * ``summary`` 在确定性结论后附「待人工补写」标记与降级原因。
    """

    outcome: VerdictOutcome
    error_kind: str
    attempts: int
    degrade_reason: str
    summary: str

    @property
    def verdict(self) -> str:
        return self.outcome.verdict

    @property
    def status(self) -> str:
        return self.outcome.status

    @property
    def triggers(self) -> tuple[str, ...]:
        return self.outcome.reasons

    @property
    def deterministic_verdict(self) -> str:
        return self.outcome.deterministic_verdict

    @property
    def deterministic_summary(self) -> str:
        return self.outcome.deterministic_summary

    @property
    def writeback_allowed(self) -> bool:
        return self.outcome.writeback_allowed

    @property
    def manual_write_required(self) -> bool:
        return self.outcome.requires_manual_write

    @property
    def model_unavailable(self) -> bool:
        """是否因模型不可用而降级（与「锚点本身不可信」区分开）。"""
        return IndeterminateReason.MODEL_UNAVAILABLE.value in self.outcome.reasons

    def as_dict(self) -> dict[str, object]:
        payload: dict[str, object] = dict(self.outcome.as_dict())
        payload.update(
            {
                "degraded_by": self.error_kind,
                "degrade_reason": self.degrade_reason,
                "degrade_attempts": self.attempts,
                "manual_write_flag": MANUAL_WRITE_FLAG,
                "manual_write_required": self.manual_write_required,
                "model_unavailable": self.model_unavailable,
                "summary": self.summary,
            }
        )
        return payload


def degrade_reason_text(error_kind: str, *, attempts: int = 0, error: str = "") -> str:
    """失败分类 → 一句中文原因。分类码与尝试次数原样带出，便于运维与审计对账。"""
    parts = [KIND_LABELS.get(str(error_kind or ""), UNKNOWN_KIND_LABEL)]
    if error_kind:
        parts.append(f"分类 {error_kind}")
    if attempts:
        parts.append(f"有界重试 {attempts} 次后仍失败")
    text = "，".join(parts)
    detail = str(error or "").strip()
    return f"{text}：{detail}" if detail else text


def verdict_from_model_result(
    result: ModelResult,
    *,
    deterministic_verdict: str,
    deterministic_summary: str,
    thresholds=None,
) -> DegradeDecision:
    """把一次失败的模型调用接进判定层：判「无法判定」+ 保留确定性结论。

    参数
    ----
    result
        网关返回值，**必须** ``ok=False``。成功结果走降级是调用方的错，
        宁可在这里炸掉，也不让一条本来可确认的条目被无声降级。
    deterministic_verdict / deterministic_summary
        确定性工具已经得出的结论与描述文本。**两者都必须非空**：降级不是
        丢弃理由，没有兜底结论就不该让条目停在待确认等一个不存在的描述。

    返回对象的 ``status`` 恒为「待医师确认」，``writeback_allowed`` 恒
    ``False``；本函数不触碰条目状态，也不发起任何出站写回。
    """
    if getattr(result, "ok", False):
        raise DegradeContractError(
            f"模型调用成功（分类 {result.meta.error_kind or 'ok'}）不得走降级路径"
        )
    verdict_text = str(deterministic_verdict or "").strip()
    summary_text = str(deterministic_summary or "").strip()
    if not verdict_text or not summary_text:
        raise DegradeContractError("降级必须带确定性工具结论与描述，不得静默丢弃条目")

    meta = result.meta
    reason = degrade_reason_text(meta.error_kind, attempts=meta.attempts, error=result.error)
    outcome = judge_entry(
        VerdictSignals(
            now_probabilities=None,
            prior_probabilities=None,
            model_ok=False,  # ④：这条失败信号本身就是触发条件
            model_error=reason,
            model_description="",
            deterministic_verdict=verdict_text,
            deterministic_summary=summary_text,
        ),
        thresholds=thresholds,
        # prior_conclusion 为空本会再触发⑤；judge_entry 见 model_ok=False 已自动
        # 跳过锚点触发（④ 已说清「模型不可用」，重复报一条只会把归因指错）
    )
    if outcome.status != STATUS_PENDING_CONFIRMATION:  # 兜底断言，不变式不成立就当场炸
        raise DegradeContractError(f"降级后状态必须停在待确认，实际为 {outcome.status}")
    if outcome.verdict != VERDICT_INDETERMINATE or outcome.writeback_allowed:
        raise DegradeContractError("降级后判定必须为无法判定且不可写回")

    summary = (
        f"{summary_text}（模型不可用已降级：{reason}；"
        f"本条描述来自确定性工具结论，{MANUAL_WRITE_FLAG}模型侧差异描述，"
        f"并经放射科医师核对前后两帧后方可确认；未经确认不写回 PACS。）"
    )
    return DegradeDecision(
        outcome=outcome,
        error_kind=meta.error_kind,
        attempts=meta.attempts,
        degrade_reason=reason,
        summary=summary,
    )


__all__ = [
    "MANUAL_WRITE_FLAG",
    "UNKNOWN_KIND_LABEL",
    "KIND_LABELS",
    "DegradeContractError",
    "DegradeDecision",
    "degrade_reason_text",
    "verdict_from_model_result",
]
