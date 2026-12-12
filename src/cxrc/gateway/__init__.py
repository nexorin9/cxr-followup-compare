"""模型网关包：本项目**唯一**的模型出入口。

业务层只经 :class:`cxrc.gateway.model.ModelGateway` 调用模型，不直接引用任何
厂商 SDK，也不直接拼 HTTP 报文。协议只有一族：OpenAI-compatible
``POST {base_url}/chat/completions``。

网关失败（超时 / 不可达 / 凭据位被拒 / 协议 / 结构化校验）由
:mod:`cxrc.gateway.degrade` 统一接进判定层：判「无法判定」、退回确定性工具
结论并标「待人工补写」、状态停在「待医师确认」，不自行推进也不写回。
"""

from .degrade import (
    KIND_LABELS,
    MANUAL_WRITE_FLAG,
    UNKNOWN_KIND_LABEL,
    DegradeContractError,
    DegradeDecision,
    degrade_reason_text,
    verdict_from_model_result,
)
from .model import (
    COMPLETIONS_PATH,
    ERROR_AUTH,
    ERROR_HTTP,
    ERROR_PROTOCOL,
    ERROR_SCHEMA,
    ERROR_TIMEOUT,
    ERROR_UNREACHABLE,
    PROTOCOL,
    RETRYABLE_ERRORS,
    CallMeta,
    GatewayError,
    ModelGateway,
    ModelResult,
    build_messages,
    endpoint_host_of,
    mask_secret,
    scrub_text,
)

__all__ = [
    "COMPLETIONS_PATH",
    "CallMeta",
    "DegradeContractError",
    "DegradeDecision",
    "ERROR_AUTH",
    "ERROR_HTTP",
    "ERROR_PROTOCOL",
    "ERROR_SCHEMA",
    "ERROR_TIMEOUT",
    "ERROR_UNREACHABLE",
    "GatewayError",
    "KIND_LABELS",
    "MANUAL_WRITE_FLAG",
    "ModelGateway",
    "ModelResult",
    "PROTOCOL",
    "RETRYABLE_ERRORS",
    "UNKNOWN_KIND_LABEL",
    "build_messages",
    "degrade_reason_text",
    "endpoint_host_of",
    "mask_secret",
    "scrub_text",
    "verdict_from_model_result",
]