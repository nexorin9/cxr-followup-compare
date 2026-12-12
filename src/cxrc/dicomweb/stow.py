"""STOW-RS 写回：把 Comprehensive SR 存回 PACS（写）。

这是产品**唯一改变院内系统状态**的读转写环节：PACS 落一份 SR，
放射科医师在工作站里就能看到本次随访的对比结论草稿。

协议：DICOM PS3.18 §10.5
  POST {base}/studies/{StudyInstanceUID}
  Content-Type: multipart/related; type="application/dicom"; boundary=<b>
  每个分段：Content-Type: application/dicom + Content-Length + DICOM 字节流

字段规范（本模块强校验，见 :func:`validate_instance`）：
- 路径里的 StudyInstanceUID 必须与实例内的 (0020,000D) 一致，否则跨检查错投；
- SOPClassUID 必须是 Comprehensive SR（1.2.840.10008.5.1.4.1.1.88.33）；
- 必有 (0008,0023) ContentDate 与 (0008,0018) SOPInstanceUID；
- 内容含非 ASCII 文本时必须带 (0008,0005) SpecificCharacterSet = ISO_IR 192，
  否则接收端按 ISO-IR 6 解码，中文复核提示语会变成乱码；
- 实例内不得出现患者身份标签（由 `sr.tid1500.assert_no_patient_identity` 兜底）。

响应语义（spec.md 写回语义逐条落在这里）：

| HTTP      | 结果码            | 条目状态迁移        | 是否重试 |
|-----------|-------------------|---------------------|----------|
| 200       | 已入账            | 待确认 → 已回写     | 否       |
| 202       | 已受理            | 待确认 → 已回写     | 否       |
| 400       | 报文被拒          | 保持待确认（源数据不改） | 否  |
| 409       | 重复入库（幂等命中）| 待确认 → 已回写     | 否（绝不重发）|
| 401       | 凭据位不足        | 退回待确认          | **否，禁止重试到成功** |
| 403       | 无写权限          | 退回待确认          | **否，禁止重试到成功** |
| 5xx       | 对端故障          | 标记推理失败        | 有界退避重试 |
| 连接失败   | 对端不可达        | 标记推理失败        | 有界退避重试 |

重试策略（指数退避 + 最多 3 次）沿用参考实现的调用链形态：
``wait_exponential(multiplier=1, min=4, max=10), stop_after_attempt(3)``。
**只有 5xx 与连接失败进入重试**；4xx 一律不重试——401/403 是凭据位问题，
反复重发只会把同一条权限错误刷成日志风暴，且不会变成成功。

凭据只从环境变量经 ``config.Config`` 传入（``StowClient.from_config``），
**不接受命令行传入**，也绝不写进异常消息或日志。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from io import BytesIO
from typing import Callable, Iterable, Sequence

import httpx
from pydicom.dataset import Dataset
from pydicom.filewriter import dcmwrite

from ..compare.delta import STATUS_PENDING_CONFIRMATION
from ..sr.tid1500 import SR_SOP_CLASS_UID
from .errors import DicomwebBadRequest

# ---------------------------------------------------------------------------
# 结果码
# ---------------------------------------------------------------------------

#: 200：全部实例已入库
STOW_STORED = "已入账"
#: 202：对端受理、异步入库
STOW_ACCEPTED = "已受理"
#: 400：报文或字段被拒（源数据一律不改）
STOW_REJECTED = "报文被拒"
#: 409：同一 SR 实例已存在，幂等命中
STOW_DUPLICATE = "重复入库"
#: 401：凭据位缺失或无效
STOW_AUTH_FAILED = "凭据位不足"
#: 403：凭据有效但无写权限
STOW_FORBIDDEN = "无写权限"
#: 5xx：对端故障
STOW_SERVER_ERROR = "对端故障"
#: 连接失败 / 超时且已重试耗尽
STOW_UNREACHABLE = "对端不可达"

#: 条目进入「已回写」的状态文本（Task 9 状态机接入后由状态机持有，此处先落同一常量）
STATUS_WRITTEN_BACK = "已回写"
#: 条目进入「推理失败」的状态文本
STATUS_STOW_FAILED = "推理失败"

#: 与参考实现一致的退避参数：指数退避、下限 4s、上限 10s、最多 3 次
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_BASE = 1.0
DEFAULT_BACKOFF_MIN = 4.0
DEFAULT_BACKOFF_MAX = 10.0


@dataclass(frozen=True)
class StowResult:
    """一次 STOW-RS 调用的可核对结论。**永远不抛 HTTP 状态类异常**，
    状态码语义全部落到字段里，供状态机与审计直接消费。"""

    result_code: str
    http_status: int | None
    next_status: str
    retryable: bool
    #: 对端返回体的前 200 字（排障用，不含凭据；PACS 报错体里不会回显 token）
    detail: str = ""
    #: 实际出站调用次数（契约测试据此断言「401/403 恰好 1 次」）
    attempts: int = 1

    @property
    def accepted(self) -> bool:
        """是否已落到 PACS（含 409 幂等命中）。"""
        return self.next_status == STATUS_WRITTEN_BACK

    def as_dict(self) -> dict[str, object]:
        return {
            "结果码": self.result_code,
            "HTTP状态": self.http_status,
            "条目状态": self.next_status,
            "可重试": self.retryable,
            "出站次数": self.attempts,
            "对端说明": self.detail,
        }


# ---------------------------------------------------------------------------
# multipart/related 组包与字段规范
# ---------------------------------------------------------------------------


def _serialize(ds: Dataset) -> bytes:
    """Dataset → DICOM Part 10 字节流（含 file_meta 头）。

    ``encode_measurement_report`` 产出的 SR 已带 file_meta，直接 dcmwrite 即可。
    """
    buf = BytesIO()
    dcmwrite(buf, ds, write_like_original=False)
    return buf.getvalue()


def _tag(ds: Dataset, keyword: str) -> str:
    """取一个元素的字符串值。``Dataset.get`` 返回原始值（UID/str），
    但从文件读回的实例上可能是 DataElement，两种都兼容。"""
    value = ds.get(keyword)
    if value is None:
        return ""
    raw = getattr(value, "value", value)
    return "" if raw is None else str(raw)


def validate_instance(ds: Dataset, study_instance_uid: str) -> None:
    """字段规范校验。任一条不满足即**在出站前**抛错，绝不发出会失败的报文。"""
    sop_class_uid = _tag(ds, "SOPClassUID")
    if sop_class_uid != SR_SOP_CLASS_UID:
        raise DicomwebBadRequest(
            f"仅接受 Comprehensive SR（{SR_SOP_CLASS_UID}），实际 {sop_class_uid or '缺失'}"
        )
    if not _tag(ds, "SOPInstanceUID"):
        raise DicomwebBadRequest("SR 实例缺 SOPInstanceUID，重发将无法幂等")
    if not _tag(ds, "ContentDate"):
        raise DicomwebBadRequest("SR 实例缺 ContentDate，不满足存储 SOP 必返字段")
    inner_study = _tag(ds, "StudyInstanceUID")
    if inner_study != study_instance_uid:
        raise DicomwebBadRequest(
            f"SR 内 StudyInstanceUID({inner_study or '缺失'}) 与路径({study_instance_uid}) 不一致"
        )
    # 中文复核提示语没有 SpecificCharacterSet 会被接收端按 ASCII 解码成乱码
    if ds.get("SpecificCharacterSet") is None and _has_non_ascii(ds):
        raise DicomwebBadRequest("SR 内容含非 ASCII 文本但缺 SpecificCharacterSet(0008,0005)")


def _has_non_ascii(ds: Dataset) -> bool:
    """数据集里是否存在非 ASCII 文本（只扫文本型元素，不碰 PixelData）。"""
    for elem in ds:
        if elem.tag == 0x7FE00010 or elem.VR not in ("LO", "SH", "ST", "LT", "UT", "PN", "UC"):
            continue
        value = elem.value
        values = value if isinstance(value, (list, tuple)) else [value]
        for item in values:
            if isinstance(item, str) and any(ord(ch) > 127 for ch in item):
                return True
    return False


def build_multipart_related(
    instances: Sequence[Dataset], *, boundary: str
) -> tuple[bytes, str]:
    """组 multipart/related 报文。返回 ``(请求体, Content-Type 头值)``。

    boundary 由调用方确定性派生（同一条对比结论每次重发字节级一致），
    不使用随机串——否则审计留痕里的报文指纹不可复算。
    """
    body = bytearray()
    for ds in instances:
        payload = _serialize(ds)
        body += f"--{boundary}\r\n".encode("ascii")
        body += b'Content-Type: application/dicom\r\n'
        body += f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii")
        body += payload
        body += b"\r\n"
    body += f"--{boundary}--\r\n".encode("ascii")
    content_type = (
        'multipart/related; type="application/dicom"; boundary=' + boundary
    )
    return bytes(body), content_type


def make_boundary(study_instance_uid: str, sop_instance_uids: Iterable[str]) -> str:
    """由检查 UID + SOP UID 确定性派生 boundary（不含随机数、不含患者身份）。"""
    import hashlib

    seed = "|".join([study_instance_uid, *sorted(sop_instance_uids)])
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
    return f"cxrc-{digest}"


@dataclass(frozen=True)
class StowRequest:
    """一次 STOW-RS 出站的**完整请求**，可脱离客户端单独核对。

    把组包结果摊平成一个可检查的值对象，契约测试就能在不启服务器的情况下
    逐项断言：Content-Type 与 boundary 一致、分段头齐全、HTTP 层
    Content-Length 等于报文体实际字节数。
    """

    url: str
    headers: dict[str, str]
    body: bytes
    boundary: str
    content_type: str

    @property
    def declared_length(self) -> int:
        """HTTP 层声明的报文长度（用于和 ``len(body)`` 对账）。"""
        return int(self.headers["Content-Length"])


def build_stow_request(study_instance_uid: str, sr: Dataset) -> StowRequest:
    """由一份已校验的 SR 实例构造出站请求（**不做任何网络调用**）。

    boundary 确定性派生，报文逐字节可复算；HTTP 头显式带 ``Content-Length``，
    部分 PACS 网关会拒收没有长度的 chunked STOW 请求。
    """
    validate_instance(sr, study_instance_uid)
    sop_instance_uid = _tag(sr, "SOPInstanceUID")
    boundary = make_boundary(study_instance_uid, [sop_instance_uid])
    body, content_type = build_multipart_related([sr], boundary=boundary)
    return StowRequest(
        url=f"/studies/{study_instance_uid}",
        headers={"Content-Type": content_type, "Content-Length": str(len(body))},
        body=body,
        boundary=boundary,
        content_type=content_type,
    )


# ---------------------------------------------------------------------------
# 七类响应 → 条目状态 映射表
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResponseContract:
    """一类响应的**确定行为**：结果码、条目落到哪、能不能重发、班怎么交。

    这张表是「七类响应」的唯一事实来源：:func:`classify_status` 直接读它，
    契约测试也按它逐行断言，因此文档里那张语义表与运行时的分歧不会各说各话。
    """

    key: str
    result_code: str
    next_status: str
    retryable: bool
    #: 该类响应下产品允许的出站次数（409 幂等命中为 1；5xx 为有界重试预算）
    outbound_budget: int
    #: 命中这一类时，条目该怎么向下一棒解释（中文，交班可直接照念）
    action: str

    def to_result(self, status_code: int, *, detail: str = "", attempts: int = 1) -> StowResult:
        return StowResult(
            self.result_code, status_code, self.next_status, self.retryable, detail, attempts
        )


#: spec.md「写回语义」一节的七类响应，逐条落成数据。顺序即排查时的阅读顺序。
RESPONSE_CONTRACT: tuple[ResponseContract, ...] = (
    ResponseContract(
        key="stored",
        result_code=STOW_STORED,
        next_status=STATUS_WRITTEN_BACK,
        retryable=False,
        outbound_budget=1,
        action="PACS 已落这份 SR，条目转「已回写」，医师可在工作站查看本次对比结论草稿。",
    ),
    ResponseContract(
        key="accepted",
        result_code=STOW_ACCEPTED,
        next_status=STATUS_WRITTEN_BACK,
        retryable=False,
        outbound_budget=1,
        action="对端已受理、异步入库，条目同样转「已回写」；**不重发**以免产生第二份实例。",
    ),
    ResponseContract(
        key="rejected",
        result_code=STOW_REJECTED,
        next_status=STATUS_PENDING_CONFIRMATION,
        retryable=False,
        outbound_budget=1,
        action="报文被显式拒绝。源数据与条目状态一律不动，条目留在「待确认」，由人工核对报文后再处置。",
    ),
    ResponseContract(
        key="duplicate",
        result_code=STOW_DUPLICATE,
        next_status=STATUS_WRITTEN_BACK,
        retryable=False,
        outbound_budget=1,
        action="幂等键命中：同一 SOP Instance UID 已在 PACS。**绝不重发**，按已入账处理。",
    ),
    ResponseContract(
        key="auth_failed",
        result_code=STOW_AUTH_FAILED,
        next_status=STATUS_PENDING_CONFIRMATION,
        retryable=False,
        outbound_budget=1,
        action="凭据位不足。条目退回「待确认」，出站**恰好 1 次**——重发不会变成功，只会把权限错误刷成日志风暴。",
    ),
    ResponseContract(
        key="forbidden",
        result_code=STOW_FORBIDDEN,
        next_status=STATUS_PENDING_CONFIRMATION,
        retryable=False,
        outbound_budget=1,
        action="凭据有效但无写权限。条目退回「待确认」，出站**恰好 1 次**，由信息科开通写权限后重跑。",
    ),
    ResponseContract(
        key="server_error",
        result_code=STOW_SERVER_ERROR,
        next_status=STATUS_STOW_FAILED,
        retryable=True,
        outbound_budget=DEFAULT_MAX_ATTEMPTS,
        action="对端故障。按指数退避有界重试，耗尽后显式置「推理失败」，不静默吞掉。",
    ),
)

#: 按 key 取（界面与审计按语义名引用，避免到处写裸状态码）
CONTRACT_BY_KEY: dict[str, ResponseContract] = {c.key: c for c in RESPONSE_CONTRACT}

#: 精确状态码 → 契约。5xx 由 :func:`contract_for` 单独兜住，不逐个枚举。
_CONTRACT_BY_EXACT_STATUS: dict[int, ResponseContract] = {
    200: CONTRACT_BY_KEY["stored"],
    202: CONTRACT_BY_KEY["accepted"],
    400: CONTRACT_BY_KEY["rejected"],
    401: CONTRACT_BY_KEY["auth_failed"],
    403: CONTRACT_BY_KEY["forbidden"],
    409: CONTRACT_BY_KEY["duplicate"],
}

#: 七类之外的 4xx（404 端点不存在 / 405 方法不允许 / 422 字段不合规……）。
#: 与「报文被拒」同语义：显式报错、不重试、不改源数据。
OTHER_4XX_CONTRACT = ResponseContract(
    key="other_4xx",
    result_code=STOW_REJECTED,
    next_status=STATUS_PENDING_CONFIRMATION,
    retryable=False,
    outbound_budget=1,
    action="未列入七类的 4xx（如 404/405/422），按「报文被拒」处理：显式报错、不重试、条目留在「待确认」。",
)


def contract_for(status_code: int) -> ResponseContract:
    """HTTP 状态码 → 契约条目。**纯查表，不做任何网络调用。**"""
    exact = _CONTRACT_BY_EXACT_STATUS.get(status_code)
    if exact is not None:
        return exact
    if 500 <= status_code < 600:
        return CONTRACT_BY_KEY["server_error"]
    return OTHER_4XX_CONTRACT


def classify_status(status_code: int, *, detail: str = "") -> StowResult:
    """HTTP 状态码 → 结果码 + 条目状态迁移。查 :data:`RESPONSE_CONTRACT` 表。"""
    return contract_for(status_code).to_result(status_code, detail=detail)


def _detail(resp: httpx.Response) -> str:
    """取对端说明前 200 字，便于排障；空体返回空串。"""
    try:
        text = resp.text or ""
    except (UnicodeDecodeError, ValueError):  # pragma: no cover - 非文本体
        return ""
    return text[:200]


# ---------------------------------------------------------------------------
# 客户端
# ---------------------------------------------------------------------------


class StowClient:
    """STOW-RS 客户端：一个 httpx.Client 复用于整批写回。"""

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        timeout: float = 10.0,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        backoff_base: float = DEFAULT_BACKOFF_BASE,
        backoff_min: float = DEFAULT_BACKOFF_MIN,
        backoff_max: float = DEFAULT_BACKOFF_MAX,
        sleep: Callable[[float], None] = time.sleep,
        client: httpx.Client | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._max_attempts = max(1, int(max_attempts))
        self._backoff = (backoff_base, backoff_min, backoff_max)
        self._sleep = sleep
        # `client` 仅供契约测试注入可观测的出站计数器；正式运行走真实端点
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=self._base_url,
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/dicom+json",
            },
        )

    @classmethod
    def from_config(cls, config, **kwargs) -> "StowClient":
        """从 ``config.Config`` 取端点与凭据位（凭据真源永远是环境变量）。"""
        return cls(
            config.pacs_stow_base_url,
            config.pacs_stow_auth_token,
            **kwargs,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "StowClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def store_report(self, study_instance_uid: str, sr: Dataset) -> StowResult:
        """把一份 SR 写回该次检查（真实出站 HTTP 调用）。

        返回值**总是** ``StowResult``：调用方按 ``next_status`` 迁移条目状态，
        不需要在业务层再写一遍 HTTP 状态码分支。
        """
        request = build_stow_request(study_instance_uid, sr)

        result: StowResult | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                resp = self._client.post(
                    request.url, content=request.body, headers=request.headers
                )
            except (httpx.TimeoutException, httpx.TransportError):
                # 连接失败 / 超时：唯一允许重试的传输类分支
                result = StowResult(STOW_UNREACHABLE, None, STATUS_STOW_FAILED, True, attempts=attempt)
            else:
                contract = contract_for(resp.status_code)
                result = contract.to_result(
                    resp.status_code, detail=_detail(resp), attempts=attempt
                )
                if not result.retryable:
                    return result
            if attempt < self._max_attempts:
                self._sleep(self._delay(attempt))
        assert result is not None  # max_attempts >= 1，循环必赋值
        return result

    def _delay(self, attempt: int) -> float:
        """指数退避，与参考实现的 ``wait_exponential(multiplier=1, min=4, max=10)`` 同形。"""
        base, low, high = self._backoff
        return min(max(base * (2 ** attempt), low), high)


__all__ = [
    "StowClient",
    "StowRequest",
    "StowResult",
    "ResponseContract",
    "RESPONSE_CONTRACT",
    "CONTRACT_BY_KEY",
    "OTHER_4XX_CONTRACT",
    "classify_status",
    "contract_for",
    "build_multipart_related",
    "build_stow_request",
    "make_boundary",
    "validate_instance",
    "STOW_STORED",
    "STOW_ACCEPTED",
    "STOW_REJECTED",
    "STOW_DUPLICATE",
    "STOW_AUTH_FAILED",
    "STOW_FORBIDDEN",
    "STOW_SERVER_ERROR",
    "STOW_UNREACHABLE",
    "STATUS_WRITTEN_BACK",
    "STATUS_STOW_FAILED",
]