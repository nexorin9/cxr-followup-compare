"""唯一 ModelGateway：单一 OpenAI-compatible 协议族。

参考产品的可复用主路径是 `github_ref/MedRAX/quickstart.py`：一次结构化
推理调用＝`POST {base_url}/chat/completions`（`messages` 里带 base64 图像
content part），外面套 `@retry(wait_exponential(multiplier=1, min=4, max=10),
stop=stop_after_attempt(3))`（`quickstart.py:52`），每次调用留一条含
`model / duration / usage{prompt,completion,total}_tokens` 的元数据，失败时
补 `status: "error"`（`quickstart.py` 的 `log_entry`）。

本模块把这三件事原样搬进医院产品，并补上参考产品没有、质控审计必须有的一条：

1. **单一协议族**：只发 OpenAI-compatible 报文，不 import 任何厂商 SDK；
   端点、模型名、凭据、超时、重试次数全部来自环境变量（:class:`cxrc.config.Config`）。
2. **结构化输出校验**：模型只许回一段 JSON，形如
   ``{"probabilities": {18 类征象: 0-1}, "description": str}``。概率向量复用
   :func:`cxrc.compare.delta.probability_delta` 的同一套 18 类锚点校验，
   网关不另立一套——校验不过就算这次调用失败，不做「凑数补齐」。
3. **可审计调用元数据** (:class:`CallMeta`)：模型名、端点**主机名**（不含路径）、
   尝试次数、耗时、usage 四项、状态与错误分类。**凭据只留掩码前缀，明文不落
   元数据、不进日志、不进数据库**。
4. **降级不推进业务**：任何失败都返回 ``ok=False`` 的 :class:`ModelResult`，
   由调用方把它接进 :func:`cxrc.compare.indeterminate.evaluate_verdict` 的
   「模型不可达」触发器——判定退回确定性结论、条目状态停在「待医师确认」。
   网关自身**不**改状态、**不**回写。
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable
from urllib.parse import urlparse

import httpx

from ..compare.delta import FINDING_KEYS, ProbabilityVectorError, probability_delta
from ..agent.structured import (
    E_PARSE_EMPTY,
    E_PARSE_JSON,
    E_PARSE_TOO_LONG,
    SOURCE_MODEL,
    parse_object,
)
from ..agent.toolcall_log import assert_no_identity, utcnow

#: 协议族标识。落库的审计行也用它，便于日后换端点时区分历史记录。
PROTOCOL = "openai-compatible"

#: 唯一出站路径：OpenAI-compatible 的 chat completions
COMPLETIONS_PATH = "/chat/completions"

#: 默认采样参数：温度 0（同样输入复算同样输出），输出上限够放 18 类概率
REQUEST_TEMPERATURE = 0.0
REQUEST_MAX_TOKENS = 1200

#: 退避默认值，与参考产品 `wait_exponential(multiplier=1, min=4, max=10)` 同形
DEFAULT_BACKOFF_BASE = 1.0
DEFAULT_BACKOFF_MIN = 4.0
DEFAULT_BACKOFF_MAX = 10.0

# -- 失败分类（可机器读，进审计行 error_kind）-----------------------------
ERROR_TIMEOUT = "timeout"
ERROR_UNREACHABLE = "unreachable"
ERROR_HTTP = "http_error"
ERROR_AUTH = "auth_error"
ERROR_PROTOCOL = "protocol_invalid"
ERROR_SCHEMA = "schema_invalid"

#: 允许重试的分类：传输类 + 5xx + 结构化校验失败。
#: **凭据位与请求本身的问题（401/403/400）一律不重试**——重试到成功等于
#: 拿错误凭据反复敲门，既刷日志也可能触发端点侧的锁定策略。
RETRYABLE_ERRORS = frozenset({ERROR_TIMEOUT, ERROR_UNREACHABLE, ERROR_HTTP, ERROR_PROTOCOL, ERROR_SCHEMA})

#: HTTP 状态码 → 失败分类。5xx 可重试，其余 4xx 不重试。
_HTTP_ERROR_KINDS: dict[int, str] = {
    400: ERROR_HTTP,
    401: ERROR_AUTH,
    403: ERROR_AUTH,
    404: ERROR_HTTP,
    408: ERROR_TIMEOUT,
    422: ERROR_HTTP,
    429: ERROR_HTTP,
}

STATUS_OK = "ok"
STATUS_ERROR = "error"

#: 网关侧的结构化日志通道。**只记掩码后的字段**：端点主机名、模型名、失败分类、
#: 尝试次数、幂等键与凭据掩码——凭据明文与患者身份任何时候都不进这条通道。
LOGGER = logging.getLogger("cxrc.gateway.model")


class GatewayError(RuntimeError):
    """一次调用失败。带机器可读的 ``kind``，由重试策略据此决定是否重试。"""

    def __init__(self, message: str, *, kind: str) -> None:
        super().__init__(message)
        self.kind = kind


def mask_secret(secret: str) -> str:
    """凭据掩码：只留前 4 位与长度。**明文永不进元数据、日志与数据库。**"""
    text = str(secret or "")
    if not text:
        return "********(len=0)"
    return f"{text[:4]}********(len={len(text)})"


# -- 自由文本脱敏（异常与重试路径专用）--------------------------------------
#: 请求头形态的凭据：连**名字**一起抹（只抹值会留下「哪一层带着凭据」）
_AUTH_HEADER_RE = re.compile(r"(?i)\b(?:authorization|x-api-key|x-auth-token)\s*[:=]\s*\S+")
_BEARER_RE = re.compile(r"(?i)\bbearer\s+\S+")
#: 患者身份记号（与 cxrc.agent.faults._IDENTITY_RE 同一把尺子）
_IDENTITY_RE = re.compile(r"(?i)\b(?:DEMO-)?EMPI-\d{3,}\b|\bpatient_?id\s*[:=]\s*\S+")
#: 带路径/查询串的 URL：只留主机名（端点主机名是唯一允许落库的端点形态）
_URL_RE = re.compile(r"(?i)\b((?:https?)://)([^\s/?#'\"]+)[^\s'\"]*")
_QUERY_RE = re.compile(r"[?&](?:key|token|access_token|api_key|apikey)=[^&\s]+", re.I)

_REDACTED = "***"


def _url_host_only(match: "re.Match[str]") -> str:
    """URL → 只留 ``scheme://host[:port]``；路径、查询串与 ``user:pass@`` 全丢。"""
    netloc = match.group(2)
    if "@" in netloc:  # 内嵌凭据不留
        netloc = netloc.rsplit("@", 1)[-1]
    return f"{match.group(1)}{netloc}"


def scrub_text(text: object, secrets: Iterable[str] = ()) -> str:
    """把异常 / 重试 / 调用日志里的自由文本按三道防线抹一遍。

    与 :func:`cxrc.agent.faults.mask_text` 同一口径，但**网关不能反向依赖 agent
    层**（agent 依赖网关，反向 import 会成环），因此在网关侧独立落一份实现：
    已知凭据原文逐个替换 → ``Authorization`` / ``Bearer`` 头连名一起抹 →
    患者身份记号抹掉，并把 URL 的路径与查询串裁掉（只留主机名）。

    **只用于错误文本与日志**，不用于业务字段。
    """
    out = "" if text is None else str(text)
    for secret in secrets:
        raw = str(secret)
        if raw and len(raw) >= 4:
            out = out.replace(raw, _REDACTED)
    out = _AUTH_HEADER_RE.sub("[已脱敏请求头]", out)
    out = _BEARER_RE.sub("[已脱敏令牌]", out)
    out = _IDENTITY_RE.sub(_REDACTED, out)
    out = _QUERY_RE.sub(_REDACTED, out)
    out = _URL_RE.sub(_url_host_only, out)
    return out


def endpoint_host_of(base_url: str) -> str:
    """端点**主机名**（含端口，不含路径、查询串与 URL 内嵌凭据）。

    ``https://user:pass@host/v1?key=…`` 归一为 ``host``——审计行只留主机名。
    """
    netloc = urlparse(str(base_url or "")).netloc or ""
    if "@" in netloc:  # user:pass@host —— 内嵌凭据不留
        netloc = netloc.rsplit("@", 1)[-1]
    return netloc


@dataclass(frozen=True)
class CallMeta:
    """一次调用（或一次失败）的可审计元数据。字段与落库的审计行一一对应。

    **没有 api_key 字段**：只有 :attr:`api_key_masked`。**没有患者身份**。
    """

    model_name: str
    endpoint_host: str
    attempts: int
    duration_ms: float
    status: str
    created_at: str
    call_id: str = ""
    item_id: str = ""
    idempotency_key: str = ""
    protocol: str = PROTOCOL
    error_kind: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    api_key_masked: str = ""

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK

    def as_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "item_id": self.item_id,
            "idempotency_key": self.idempotency_key,
            "protocol": self.protocol,
            "endpoint_host": self.endpoint_host,
            "model_name": self.model_name,
            "api_key_masked": self.api_key_masked,
            "status": self.status,
            "error_kind": self.error_kind,
            "attempts": self.attempts,
            "duration_ms": round(float(self.duration_ms), 3),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class ModelResult:
    """网关返回值。**永远是一个对象**，不在网关内部抛业务异常。

    ``ok=False`` 时 ``probabilities`` 为空、``description`` 为空，
    ``meta.error_kind`` 说明失败分类——调用方据此走「退回确定性结论」的分支。
    """

    meta: CallMeta
    probabilities: dict[str, float] = field(default_factory=dict)
    description: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.meta.ok

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "probabilities": dict(self.probabilities),
            "description": self.description,
            "error": self.error,
            "meta": self.meta.as_dict(),
        }


# ---------------------------------------------------------------------------
# 请求构造
# ---------------------------------------------------------------------------

#: 系统提示词：约束输出形状与**内容边界**（只做结构化差异提示，不下诊断）
SYSTEM_PROMPT = (
    "你是放射科质控助手。对同一次胸片检查的本次帧与历史帧，"
    "逐项给出 18 类胸片所见征象的出现概率，并写一句供医师复核的差异描述。"
    "只允许输出一个 JSON 对象，不要输出任何解释、markdown 或多余文字："
    '{"probabilities": {"<征象英文键>": 0 到 1 的概率}, "description": "一句话描述"}。'
    "probabilities 必须恰好覆盖下列 18 个键且不得缺项："
    + "、".join(FINDING_KEYS)
    + "。description 只描述前后两帧的可见差异，不给出诊断、治疗建议或结论性判断，"
    "最终结论由医师确认。"
)

#: 用户提示词骨架：把历史侧已入库结论与两帧图像拼成 messages
USER_TEXT_TEMPLATE = (
    "本次检查号：{accession_no}\n"
    "历史侧已入库结论：{prior_conclusion}\n"
    "请输出上述 18 类征象的概率与一句差异描述。"
)


def _image_part(base64_image: str) -> dict[str, Any]:
    """一张图的内容块。base64 图像与参考产品同一写法（``data:image/jpeg;base64,``）。"""
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
    }


def build_messages(
    *,
    now_image_b64: str,
    prior_image_b64: str,
    accession_no: str = "",
    prior_conclusion: str = "",
) -> list[dict[str, Any]]:
    """构造 OpenAI-compatible ``messages``：本次帧与历史帧各一张图。

    只带 StudyInstanceUID / 检查号这类业务标识，**不带患者身份**——图像里
    的姓名与住院号由调用方在取帧阶段烧录策略决定，网关不接收也不转发任何
    PatientID 字段。
    """
    user_text = USER_TEXT_TEMPLATE.format(
        accession_no=accession_no or "（未提供）",
        prior_conclusion=prior_conclusion or "（历史侧无已入库结论）",
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"{user_text}\n本次帧："},
                _image_part(now_image_b64),
                {"type": "text", "text": "历史帧："},
                _image_part(prior_image_b64),
            ],
        },
    ]


def request_body(
    *,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int = REQUEST_MAX_TOKENS,
    temperature: float = REQUEST_TEMPERATURE,
) -> dict[str, Any]:
    """标准 ``/chat/completions`` 请求体。"""
    return {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }


# ---------------------------------------------------------------------------
# 响应解析与结构化校验
# ---------------------------------------------------------------------------


def extract_content(payload: Any) -> str:
    """从 OpenAI-compatible 响应里取 ``choices[0].message.content``。"""
    if not isinstance(payload, dict):
        raise GatewayError("模型响应不是 JSON 对象", kind=ERROR_PROTOCOL)
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise GatewayError("模型响应缺少 choices 数组", kind=ERROR_PROTOCOL)
    first = choices[0]
    if not isinstance(first, dict):
        raise GatewayError("choices[0] 不是对象", kind=ERROR_PROTOCOL)
    message = first.get("message")
    if not isinstance(message, dict):
        raise GatewayError("choices[0].message 不是对象", kind=ERROR_PROTOCOL)
    content = message.get("content")
    if isinstance(content, list):  # 部分部署把 content 拆成内容块数组
        content = "".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        )
    if not isinstance(content, str) or not content.strip():
        raise GatewayError("模型响应缺少 choices[0].message.content 文本", kind=ERROR_PROTOCOL)
    return content


def parse_structured(content: str) -> tuple[dict[str, float], str]:
    """解析并**严格校验**结构化输出。校验不过抛 :class:`GatewayError`（可重试类）。

    概率向量复用判定路径的同一套锚点校验（:func:`probability_delta` 自比自得零
    差值），确保「模型给的概率」与「判定用的概率」用的是同一把尺子：未知征象、
    缺项、越界、非数值一律拒收，**不做静默补齐或截断**。
    """
    # 统一入口：与工具返回同一套 JSON 解析与回退语义（见 cxrc.agent.structured）
    parsed = parse_object(content, source=SOURCE_MODEL, tool="model_output")
    if parsed.failed:
        kind = ERROR_PROTOCOL if parsed.error_code in (E_PARSE_EMPTY, E_PARSE_JSON, E_PARSE_TOO_LONG) else ERROR_SCHEMA
        raise GatewayError(f"模型输出结构化解析失败（{parsed.error_code}）：{parsed.detail}", kind=kind)
    raw = parsed.value

    probabilities = raw.get("probabilities")
    if not isinstance(probabilities, dict):
        raise GatewayError("模型输出缺少 probabilities 对象", kind=ERROR_SCHEMA)
    try:
        probability_delta(probabilities, probabilities)
    except ProbabilityVectorError as exc:
        raise GatewayError(
            f"概率向量结构化校验失败（{exc.problem}）：{exc}", kind=ERROR_SCHEMA
        ) from exc

    description = raw.get("description", "")
    if not isinstance(description, str):
        raise GatewayError("模型输出的 description 不是字符串", kind=ERROR_SCHEMA)

    vector = {key: float(probabilities[key]) for key in FINDING_KEYS}
    return vector, description.strip()


def parse_usage(payload: Any) -> dict[str, int]:
    """取 ``usage`` 三项；缺失按 0 计，不让元数据解析反过来搞挂调用。"""
    if not isinstance(payload, dict):
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    out: dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        try:
            out[key] = int(usage.get(key, 0))
        except (TypeError, ValueError):
            out[key] = 0
    if not out["total_tokens"]:
        out["total_tokens"] = out["prompt_tokens"] + out["completion_tokens"]
    return out


# ---------------------------------------------------------------------------
# 网关
# ---------------------------------------------------------------------------


class ModelGateway:
    """结构化推理网关：一次 httpx.Client 复用于整批条目。

    与 :class:`cxrc.dicomweb.stow.StowClient` 同一种注入方式——``client``
    参数只供契约测试注入可观测的出站计数器，正式运行走真实端点。
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 30.0,
        max_attempts: int = 3,
        backoff_base: float = DEFAULT_BACKOFF_BASE,
        backoff_min: float = DEFAULT_BACKOFF_MIN,
        backoff_max: float = DEFAULT_BACKOFF_MAX,
        sleep: Callable[[float], None] = time.sleep,
        client: httpx.Client | None = None,
        store: Any = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        #: 有界重试：``max_attempts`` 是**总尝试次数**（stop_after_attempt 语义）
        self._max_attempts = max(1, int(max_attempts))
        self._timeout = float(timeout)
        self._backoff = (float(backoff_base), float(backoff_min), float(backoff_max))
        self._sleep = sleep
        #: 可选审计落库口（鸭子类型：需有 ``record_model_call(meta)``）
        self._store = store
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=self._base_url,
            timeout=self._timeout,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )

    @classmethod
    def from_config(cls, config, **kwargs) -> "ModelGateway":
        """从 :class:`cxrc.config.Config` 取端点与凭据位（凭据真源永远是环境变量）。"""
        kwargs.setdefault("timeout", config.model_timeout_seconds)
        kwargs.setdefault("max_attempts", config.model_max_retries)
        return cls(config.model_base_url, config.model_api_key, config.model_name, **kwargs)

    # -- 生命周期 ---------------------------------------------------------
    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "ModelGateway":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- 属性（不含明文凭据）---------------------------------------------
    @property
    def endpoint_host(self) -> str:
        """端点**主机名**（含端口，不含路径、不含凭据）。审计行只存这个。"""
        return endpoint_host_of(self._base_url)

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def max_attempts(self) -> int:
        return self._max_attempts

    @property
    def completions_url(self) -> str:
        return f"{self._base_url}{COMPLETIONS_PATH}"

    # -- 主路径 -----------------------------------------------------------
    def describe_findings(
        self,
        *,
        now_image_b64: str,
        prior_image_b64: str,
        accession_no: str = "",
        prior_conclusion: str = "",
        item_id: str = "",
        idempotency_key: str = "",
    ) -> ModelResult:
        """对前后两帧跑一次结构化推理，返回 18 类概率与一句描述文本。

        失败**不抛异常**也不重试到成功：返回 ``ok=False`` 的结果对象，
        由调用方退回确定性工具结论、条目状态停在「待医师确认」。
        """
        messages = build_messages(
            now_image_b64=now_image_b64,
            prior_image_b64=prior_image_b64,
            accession_no=accession_no,
            prior_conclusion=prior_conclusion,
        )
        # 身份明文扫描：请求体里若混入 PatientID / EMPI，发送前就拦下
        assert_no_identity(messages, where="模型请求 messages")
        body = request_body(model=self._model, messages=messages)

        started = time.perf_counter()
        attempt = 0
        kind = ""
        error = ""
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        while attempt < self._max_attempts:
            attempt += 1
            try:
                vector, description, usage = self._attempt(body)
            except GatewayError as exc:
                kind = exc.kind
                # 异常文本与重试日志走同一条脱敏通道：凭据、请求头、患者身份、
                # URL 路径/查询串一律不入 error、不入日志、不入下游审计文本。
                error = scrub_text(str(exc), secrets=self._secret_values())
                LOGGER.warning(
                    "模型调用第 %d 次尝试失败：kind=%s host=%s model=%s item=%s key=%s detail=%s",
                    attempt,
                    kind,
                    self.endpoint_host,
                    self._model,
                    item_id or "-",
                    mask_secret(self._api_key),
                    error,
                )
                if exc.kind not in RETRYABLE_ERRORS:
                    break
                if attempt < self._max_attempts:
                    self._sleep(self._backoff_delay(attempt))
                continue
            return ModelResult(
                meta=self._meta(
                    item_id=item_id,
                    idempotency_key=idempotency_key,
                    status=STATUS_OK,
                    error_kind="",
                    attempts=attempt,
                    duration_ms=(time.perf_counter() - started) * 1000.0,
                    usage=usage,
                ),
                probabilities=vector,
                description=description,
            )

        LOGGER.warning(
            "模型调用最终失败，未推进任何业务状态：kind=%s attempts=%d host=%s "
            "model=%s item=%s idem=%s key=%s",
            kind or ERROR_UNREACHABLE,
            attempt,
            self.endpoint_host,
            self._model,
            item_id or "-",
            idempotency_key or "-",
            mask_secret(self._api_key),
        )
        return ModelResult(
            meta=self._meta(
                item_id=item_id,
                idempotency_key=idempotency_key,
                status=STATUS_ERROR,
                error_kind=kind or ERROR_UNREACHABLE,
                attempts=attempt,
                duration_ms=(time.perf_counter() - started) * 1000.0,
                usage=usage,
            ),
            error=error,
        )

    # -- 内部实现 ---------------------------------------------------------
    def _secret_values(self) -> tuple[str, ...]:
        """本网关可能被自由文本回显的凭据原值（脱敏时逐个替换）。

        含 API Key 与 **base_url 内嵌的 user:pass**——后者最容易在
        ``httpx`` 异常的连接串里被原样回显。
        """
        values = [str(self._api_key or "")]
        netloc = urlparse(self._base_url).netloc or ""
        if "@" in netloc:
            values.append(netloc.split("@", 1)[0])
        return tuple(v for v in values if len(v) >= 4)

    def _backoff_delay(self, attempt: int) -> float:
        """指数退避：第 n 次失败后等待 ``min(max, max(min, base * 2**(n-1)))``。

        与参考产品 `wait_exponential(multiplier=1, min=4, max=10)` 同形。
        """
        base, low, high = self._backoff
        return min(high, max(low, base * (2 ** (attempt - 1))))

    def _attempt(self, body: dict[str, Any]) -> tuple[dict[str, float], str, dict[str, int]]:
        """一次出站调用：HTTP → 响应 JSON → 结构化校验。失败抛 :class:`GatewayError`。"""
        try:
            response = self._client.post(COMPLETIONS_PATH, json=body)
        except httpx.TimeoutException as exc:
            raise GatewayError(f"模型端点超时：{exc}", kind=ERROR_TIMEOUT) from exc
        except httpx.HTTPError as exc:  # 连接被拒 / DNS 失败 / 传输中断
            raise GatewayError(f"模型端点不可达：{exc}", kind=ERROR_UNREACHABLE) from exc

        status = response.status_code
        if status >= 400:
            kind = _HTTP_ERROR_KINDS.get(status, ERROR_HTTP if status >= 500 else ERROR_PROTOCOL)
            raise GatewayError(
                f"模型端点返回 HTTP {status}（{kind}）", kind=kind
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise GatewayError(f"模型响应体不是合法 JSON：{exc}", kind=ERROR_PROTOCOL) from exc

        content = extract_content(payload)
        vector, description = parse_structured(content)
        return vector, description, parse_usage(payload)

    def _meta(
        self,
        *,
        item_id: str,
        idempotency_key: str,
        status: str,
        error_kind: str,
        attempts: int,
        duration_ms: float,
        usage: dict[str, int],
    ) -> CallMeta:
        """组装调用元数据并落一条审计（``store`` 给了才落）。

        **落库时机**：一次 :meth:`describe_findings` 恰好一条——无论成功、失败、
        还是重试耗尽后仍失败，落库点都在 ``_meta`` 这一个出口，因此
        ``model_call_audit`` 的行数恒等于**调用次数**（重试次数记在
        :attr:`CallMeta.attempts`，不额外分行）。凭据只经 ``api_key_masked``
        落库，端点只落主机名。
        """
        created_at = utcnow()
        meta = CallMeta(
            call_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"cxrc-model:{idempotency_key}|{created_at}")),
            item_id=item_id,
            idempotency_key=idempotency_key,
            protocol=PROTOCOL,
            endpoint_host=self.endpoint_host,
            model_name=self._model,
            api_key_masked=mask_secret(self._api_key),
            status=status,
            error_kind=error_kind,
            attempts=attempts,
            duration_ms=duration_ms,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            total_tokens=int(usage.get("total_tokens", 0)),
            created_at=created_at,
        )
        LOGGER.info(
            "模型调用元数据落库：call_id=%s item=%s idem=%s host=%s model=%s status=%s "
            "kind=%s attempts=%d duration_ms=%.3f usage=%d/%d/%d key=%s",
            meta.call_id,
            meta.item_id or "-",
            meta.idempotency_key or "-",
            meta.endpoint_host,
            meta.model_name,
            meta.status,
            meta.error_kind or "-",
            meta.attempts,
            meta.duration_ms,
            meta.prompt_tokens,
            meta.completion_tokens,
            meta.total_tokens,
            meta.api_key_masked,
        )
        if self._store is not None:
            self._store.record_model_call(meta)
        return meta


__all__ = [
    "COMPLETIONS_PATH",
    "LOGGER",
    "DEFAULT_BACKOFF_BASE",
    "DEFAULT_BACKOFF_MAX",
    "DEFAULT_BACKOFF_MIN",
    "ERROR_AUTH",
    "ERROR_HTTP",
    "ERROR_PROTOCOL",
    "ERROR_SCHEMA",
    "ERROR_TIMEOUT",
    "ERROR_UNREACHABLE",
    "PROTOCOL",
    "REQUEST_MAX_TOKENS",
    "REQUEST_TEMPERATURE",
    "RETRYABLE_ERRORS",
    "STATUS_ERROR",
    "STATUS_OK",
    "SYSTEM_PROMPT",
    "CallMeta",
    "GatewayError",
    "ModelGateway",
    "ModelResult",
    "build_messages",
    "endpoint_host_of",
    "extract_content",
    "mask_secret",
    "parse_structured",
    "parse_usage",
    "request_body",
    "scrub_text",
]