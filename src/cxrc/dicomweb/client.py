"""DICOMweb 读侧出站客户端（QIDO-RS / WADO-RS 共用传输层）。

这一层是「本端 → PACS」唯一的出站通道，管四件院内运维真正会盯的事：

1. **凭据位**：端点与 token **只从环境变量读**（:data:`ENV_BASE_URL` /
   :data:`ENV_AUTH_TOKEN`），缺任一项**在发出任何请求之前**就抛
   :class:`~cxrc.dicomweb.errors.DicomwebConfigMissing` 并一次性列全缺失项。
   不接受命令行传入、不写死默认值、不从配置文件兜底。
2. **超时**：连接与读取超时分开配（``connect_timeout`` / ``read_timeout``）——
   PACS 常见故障是「连不上」或「连上了不回」，一个总超时没法区分两者，
   排障时也看不出卡在哪一段。
3. **重试**：5xx 与连接 / 超时按指数退避重试，**上限 3 次**
   （含首次，即最多 3 次出站）；**401 / 403 一次都不重试**——凭据位问题
   反复重发只会把同一条权限错误刷成日志风暴，且不会变成成功。
   其余 4xx（400 / 404 / 422…）同样不重试：请求本身有问题，重发还是有问题。
4. **不留痕**：token 与 `Authorization` 头**永不进入日志与异常消息**。
   :func:`scrub_secrets` 是唯一的文本出口，出站日志里的 URL、状态码、重试轮次
   都先过它；测试用正则扫日志断言明文不出现。

读侧字段映射（:func:`map_read_side_fields`）把对端返回的 DICOM JSON / 数据集
收敛成 :class:`InstanceReadFields`——只保留 :data:`READ_SIDE_FIELDS` 里
**显式请求过**的字段，PatientID 之类从不请求的标签不会出现在产品模型里，
因此也无处落库、无处进日志。
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from io import BytesIO
from typing import Callable, Mapping, Sequence

import httpx
from pydicom import dcmread
from pydicom.datadict import tag_for_keyword
from pydicom.dataset import Dataset
from pydicom.multival import MultiValue

from .errors import (
    DicomwebAuthFailed,
    DicomwebBadRequest,
    DicomwebConfigMissing,
    DicomwebNotFound,
    DicomwebProtocolError,
    DicomwebServerError,
    DicomwebTimeout,
    DicomwebUnavailable,
)

# ---------------------------------------------------------------------------
# 凭据位（真源：环境变量）
# ---------------------------------------------------------------------------

#: 读侧端点变量名，与 ``config.REQUIRED_ENV_VARS`` 保持一致
ENV_BASE_URL = "PACS_DICOMWEB_BASE_URL"
ENV_AUTH_TOKEN = "PACS_DICOMWEB_AUTH_TOKEN"

#: 出站日志的 logger 名。日志只记方法 / 路径 / 状态码 / 重试轮次
LOG = logging.getLogger("cxrc.dicomweb.client")

# ---------------------------------------------------------------------------
# 退避参数
# ---------------------------------------------------------------------------

#: 含首次在内最多 3 次出站（与 STOW-RS 写回侧一致，避免两条腿的重试预算不同）
DEFAULT_MAX_ATTEMPTS = 3
#: 读侧退避取「亚秒到数秒」而非写回侧的 4~10s：读侧在医生等待路径上，
#: 让请求挂十几秒不如尽快失败、把「取片失败」显式摆到界面上。
DEFAULT_BACKOFF_BASE = 0.25
DEFAULT_BACKOFF_MIN = 0.25
DEFAULT_BACKOFF_MAX = 4.0
DEFAULT_CONNECT_TIMEOUT = 5.0
DEFAULT_READ_TIMEOUT = 20.0


def scrub_secrets(text: str, *secrets: str | None) -> str:
    """把凭据明文从任意文本里抹掉。

    只按**非空且够长**的串替换：太短（如 1~3 字符）会误伤正常文案，
    所以宁可漏掉也不把整篇日志打成星号。返回值至少要能让人看出「这里曾经有值」。
    """
    out = text
    for secret in secrets:
        if secret and len(secret) >= 4:
            out = out.replace(secret, "***")
    return out


@dataclass(frozen=True)
class DicomwebEndpoint:
    """读侧端点 + 凭据位。**唯一构造入口是 :meth:`from_env`。**"""

    base_url: str
    auth_token: str

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "DicomwebEndpoint":
        """从环境变量取端点与 token；缺失项一次性列全。

        缺失或空串都算缺失——PACS 侧把空 token 配成「放行匿名」的情况虽然少见，
        但那等于凭据位形同虚设，这里一律当缺失处理。
        """
        src = os.environ if env is None else env
        base_url = (src.get(ENV_BASE_URL) or "").strip()
        token = (src.get(ENV_AUTH_TOKEN) or "").strip()
        missing = [
            name
            for name, value in ((ENV_BASE_URL, base_url), (ENV_AUTH_TOKEN, token))
            if not value
        ]
        if missing:
            raise DicomwebConfigMissing(missing)
        return cls(base_url=base_url.rstrip("/"), auth_token=token)

    @classmethod
    def from_config(cls, config) -> "DicomwebEndpoint":
        """从 :class:`cxrc.config.Config` 取（其字段本身也只来自环境变量）。"""
        return cls(
            base_url=str(config.pacs_dicomweb_base_url).rstrip("/"),
            auth_token=str(config.pacs_dicomweb_auth_token),
        )

    def masked(self) -> dict[str, str]:
        """脱敏回显：只留前 4 位 + 长度，绝不回显明文。"""
        token = self.auth_token
        shown = (token[:4] + "*" * 8 + f"(len={len(token)})") if token else "<未设置>"
        return {"base_url": self.base_url, "auth_token": shown}


# ---------------------------------------------------------------------------
# 读侧字段映射
# ---------------------------------------------------------------------------

#: 读侧产品模型需要的 DICOM 字段。
#: 任务书表述为「15 个读侧字段」，逐条列出的是 16 个（``Rows`` / ``Columns``
#: 是一对几何量，合并计 1）；这里按**列出的字段**实现，宁多不少。
READ_SIDE_FIELDS: tuple[str, ...] = (
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "SOPInstanceUID",
    "StudyDate",
    "Modality",
    "BodyPartExamined",
    "ViewPosition",
    "ImagePositionPatient",
    "PixelSpacing",
    "Rows",
    "Columns",
    "WindowCenter",
    "WindowWidth",
    "RescaleSlope",
    "RescaleIntercept",
    "InstanceNumber",
)

#: 整型字段（缺失即 ``None``，不补 0：0 行的片子不存在，补 0 会把「字段缺失」
#: 变成「图像损坏」，两者的排查方向完全不同）
_INT_FIELDS = frozenset({"Rows", "Columns", "InstanceNumber"})
#: 浮点字段。RescaleSlope / RescaleIntercept 在 DX 影像上**常缺**（恒等变换），
#: 这里保持 ``None`` 表示「未声明」，由消费方决定按 1.0 / 0.0 还是按缺省处理。
_FLOAT_FIELDS = frozenset({"WindowCenter", "WindowWidth", "RescaleSlope", "RescaleIntercept"})
#: 几何向量字段（定长多值）
_VECTOR_FIELDS = {"ImagePositionPatient": 3, "PixelSpacing": 2}


def _read_side_tags() -> tuple[str, ...]:
    """读侧字段的八位十六进制 tag 串，供 QIDO-RS ``includefield`` 使用。"""
    return tuple(f"{int(tag_for_keyword(kw)):08X}" for kw in READ_SIDE_FIELDS)


#: QIDO-RS ``includefield`` 用的 tag 串（PS3.18 §6.7.1.2）
READ_SIDE_TAGS: tuple[str, ...] = _read_side_tags()


def _raw(ds: Dataset, keyword: str) -> object:
    """取 DICOM 元素的原始值，摊平单值 / 多值 / ``None`` 三种形态。"""
    value = getattr(ds.get(keyword), "value", ds.get(keyword))
    if isinstance(value, (list, tuple, MultiValue)):
        seq = list(value)
        return seq[0] if seq else None
    return value


def _as_text(ds: Dataset, keyword: str) -> str:
    value = _raw(ds, keyword)
    return "" if value is None else str(value)


def _as_int(ds: Dataset, keyword: str) -> int | None:
    value = _raw(ds, keyword)
    if value is None or value == "":
        return None
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def _as_float(ds: Dataset, keyword: str) -> float | None:
    value = _raw(ds, keyword)
    if value is None or value == "":
        return None
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return None


def _as_vector(ds: Dataset, keyword: str) -> tuple[float, ...] | None:
    """几何向量：整段缺失返回 ``None``，部分缺失的分量补 ``nan`` 而不是 0。

    整段缺失与「缺失分量为 0」在排查方向上完全不同（前者是老设备没写、
    后者几乎一定是设备写错），所以不给默认值。``nan`` 只用于已有向量里的
    残缺分量，且 :meth:`InstanceReadFields.as_dict` 会把它们转成 ``None``
    再输出——裸 ``NaN`` 不是合法 JSON，落库或对外回显都会炸。
    """
    width = _VECTOR_FIELDS[keyword]
    value = ds.get(keyword)
    value = getattr(value, "value", value)
    # 几何标签写成单值（老设备只写了一个分量）时 pydicom 给的是标量
    # DSfloat 而非 MultiValue，直接 list() 会炸——统一摊成单元素序列。
    if value is None:
        return None
    if isinstance(value, (list, tuple)) or not isinstance(value, (str, bytes)):
        try:
            values = list(value)
        except TypeError:
            values = [value]
    else:
        values = [value]
    if not values:
        return None
    out: list[float] = []
    for i in range(width):
        if i < len(values):
            try:
                out.append(float(str(values[i])))
            except (TypeError, ValueError):
                out.append(float("nan"))
        else:
            out.append(float("nan"))
    return tuple(out)


def _json_vector(vector: tuple[float, ...] | None) -> list[float] | None:
    """把几何向量转成可 JSON 序列化的形态（``nan`` → ``None``）。"""
    if vector is None:
        return None
    return [None if v != v else v for v in vector]


@dataclass(frozen=True)
class InstanceReadFields:
    """一条 DICOM 实例的读侧字段（产品模型）。

    刻意**不含 PatientID**：读侧从不请求该标签，映射层也不给它开口子，
    所以「患者标识不外传」是结构保证，不靠调用方自觉。
    """

    study_instance_uid: str
    series_instance_uid: str
    sop_instance_uid: str
    study_date: str
    modality: str
    body_part_examined: str
    view_position: str
    image_position_patient: tuple[float, ...] | None = None
    pixel_spacing: tuple[float, ...] | None = None
    rows: int | None = None
    columns: int | None = None
    window_center: float | None = None
    window_width: float | None = None
    rescale_slope: float | None = None
    rescale_intercept: float | None = None
    instance_number: int | None = None

    @classmethod
    def from_dataset(cls, ds: Dataset) -> "InstanceReadFields":
        """从 :class:`pydicom.dataset.Dataset` 映射（WADO-RS 取回的实例）。"""
        return cls(
            study_instance_uid=_as_text(ds, "StudyInstanceUID"),
            series_instance_uid=_as_text(ds, "SeriesInstanceUID"),
            sop_instance_uid=_as_text(ds, "SOPInstanceUID"),
            study_date=_as_text(ds, "StudyDate"),
            modality=_as_text(ds, "Modality"),
            body_part_examined=_as_text(ds, "BodyPartExamined"),
            view_position=_as_text(ds, "ViewPosition"),
            image_position_patient=_as_vector(ds, "ImagePositionPatient"),
            pixel_spacing=_as_vector(ds, "PixelSpacing"),
            rows=_as_int(ds, "Rows"),
            columns=_as_int(ds, "Columns"),
            window_center=_as_float(ds, "WindowCenter"),
            window_width=_as_float(ds, "WindowWidth"),
            rescale_slope=_as_float(ds, "RescaleSlope"),
            rescale_intercept=_as_float(ds, "RescaleIntercept"),
            instance_number=_as_int(ds, "InstanceNumber"),
        )

    @classmethod
    def from_dicom_json(cls, payload: Mapping[str, object]) -> "InstanceReadFields":
        """从 QIDO-RS 的 DICOM JSON 对象映射（键为八位十六进制 tag）。

        JSON 的 ``Value`` 在单值字段上可能是标量、也可能是单元素数组，
        交给 :meth:`from_dataset` 统一摊平，避免两处各写一遍取值的分支。
        """
        return cls.from_dataset(Dataset.from_json(dict(payload)))

    @property
    def sop_instance_missing(self) -> bool:
        """实例缺 SOPInstanceUID：无法定位帧，不能进入配对。"""
        return not self.sop_instance_uid

    def as_dict(self) -> dict[str, object]:
        return {
            "study_instance_uid": self.study_instance_uid,
            "series_instance_uid": self.series_instance_uid,
            "sop_instance_uid": self.sop_instance_uid,
            "study_date": self.study_date,
            "modality": self.modality,
            "body_part_examined": self.body_part_examined,
            "view_position": self.view_position,
            "image_position_patient": _json_vector(self.image_position_patient),
            "pixel_spacing": _json_vector(self.pixel_spacing),
            "rows": self.rows,
            "columns": self.columns,
            "window_center": self.window_center,
            "window_width": self.window_width,
            "rescale_slope": self.rescale_slope,
            "rescale_intercept": self.rescale_intercept,
            "instance_number": self.instance_number,
        }


def map_read_side_fields(
    source: Dataset | Mapping[str, object],
) -> InstanceReadFields:
    """把对端返回体映射成 :class:`InstanceReadFields`（数据集或 DICOM JSON 皆可）。"""
    if isinstance(source, Dataset):
        return InstanceReadFields.from_dataset(source)
    return InstanceReadFields.from_dicom_json(source)


# ---------------------------------------------------------------------------
# 传输层
# ---------------------------------------------------------------------------


@dataclass
class AttemptLog:
    """一次出站的可核对记录（测试与运维读它，不解析日志文案）。"""

    service: str
    method: str
    url: str
    status_code: int | None = None
    attempts: int = 0
    error_code: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "服务": self.service,
            "方法": self.method,
            "路径": self.url,
            "HTTP状态": self.status_code,
            "出站次数": self.attempts,
            "错误码": self.error_code,
        }


class DicomwebTransport:
    """带凭据位、超时与有界退避重试的出站通道。

    一个传输实例复用于整批读操作（连接复用），因此 QIDO-RS 与 WADO-RS
    在同一批召回里共用同一个连接池，对 PACS 少一次 TLS 握手。

    ``client`` 参数仅供契约测试注入可观测计数器；正式运行不传，走真实端点。
    """

    def __init__(
        self,
        endpoint: DicomwebEndpoint,
        *,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        read_timeout: float = DEFAULT_READ_TIMEOUT,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        backoff_base: float = DEFAULT_BACKOFF_BASE,
        backoff_min: float = DEFAULT_BACKOFF_MIN,
        backoff_max: float = DEFAULT_BACKOFF_MAX,
        sleep: Callable[[float], None] = time.sleep,
        client: httpx.Client | None = None,
    ) -> None:
        self._endpoint = endpoint
        self._token = endpoint.auth_token
        self._max_attempts = max(1, int(max_attempts))
        self._backoff = (backoff_base, backoff_min, backoff_max)
        self._sleep = sleep
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=endpoint.base_url,
            timeout=httpx.Timeout(
                # httpx 要求四个参数显式给全：写回（STOW-RS）由 stow 侧自己
                # 配超时，这里沿用读超时以免留下 UNSET 的隐式默认
                connect=connect_timeout,
                read=read_timeout,
                write=read_timeout,
                pool=connect_timeout,
            ),
            headers={
                "Authorization": f"Bearer {endpoint.auth_token}",
                "Accept": "application/dicom+json, application/dicom",
            },
        )
        #: 最近一次出站的记录，供 CLI / 审计读
        self.last_attempt: AttemptLog | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, **kwargs) -> "DicomwebTransport":
        """凭据位只从环境变量取；缺项即抛（**不发任何请求**）。"""
        return cls(DicomwebEndpoint.from_env(env), **kwargs)

    @property
    def endpoint(self) -> DicomwebEndpoint:
        return self._endpoint

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "DicomwebTransport":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- 文本出口 --------------------------------------------------------
    def scrub(self, text: str) -> str:
        """本传输实例的脱敏出口（日志与异常文案都走它）。"""
        return scrub_secrets(text, self._token)

    def _log(self, level: int, service: str, url: str, status: object, attempt: int) -> None:
        LOG.log(
            level,
            "%s",
            self.scrub(f"dicomweb {service} {url} -> {status}（第 {attempt} 次出站）"),
        )

    # -- 出站 ------------------------------------------------------------
    def request(
        self,
        method: str,
        url: str,
        *,
        service: str,
        headers: Mapping[str, str] | None = None,
        params: Mapping[str, str] | None = None,
        content: bytes | None = None,
    ) -> httpx.Response:
        """发一次（必要时退避重试的）请求，失败按 :mod:`.errors` 抛异常。

        重试矩阵（与 STOW-RS 写回侧同一套语义，避免两条腿行为分叉）：

        ======================  ==========  ============================
        分支                    重试        抛错
        ======================  ==========  ============================
        5xx                     退避重试    用尽后 ``DicomwebServerError``
        连接失败 / 超时         退避重试    用尽后 ``DicomwebTimeout`` /
                                         ``DicomwebUnavailable``
        401 / 403               **不重试**  ``DicomwebAuthFailed``
        404                     不重试      返回响应（调用方判定语义）
        400 / 422               不重试      ``DicomwebBadRequest``
        其余 4xx                不重试      返回响应
        ======================  ==========  ============================
        """
        record = AttemptLog(service=service, method=method, url=self.scrub(url))
        self.last_attempt = record

        last_transport_exc: httpx.TransportError | None = None
        for attempt in range(1, self._max_attempts + 1):
            record.attempts = attempt
            try:
                resp = self._client.request(
                    method,
                    url,
                    headers=dict(headers) if headers else None,
                    params=dict(params) if params else None,
                    content=content,
                )
            except httpx.TimeoutException as exc:
                last_transport_exc = exc
                self._log(logging.WARNING, service, url, "超时", attempt)
            except httpx.TransportError as exc:
                last_transport_exc = exc
                self._log(logging.WARNING, service, url, "连接失败", attempt)
            else:
                record.status_code = resp.status_code
                if resp.status_code >= 500:
                    # 对端故障：退避重试；用尽后抛 —— 不是「没有历史片」
                    self._log(logging.WARNING, service, url, resp.status_code, attempt)
                    if attempt < self._max_attempts:
                        self._sleep(self._delay(attempt))
                        continue
                    record.error_code = "qido_server_error"
                    raise DicomwebServerError(
                        self.scrub(f"{service} 对端故障（HTTP {resp.status_code}）：{url}")
                    )
                if resp.status_code in (401, 403):
                    # 凭据位问题：一次都不重发，避免把权限错误刷成日志风暴
                    record.error_code = "qido_auth_failed"
                    self._log(logging.WARNING, service, url, resp.status_code, attempt)
                    raise DicomwebAuthFailed(
                        self.scrub(f"{service} 凭据位不足（HTTP {resp.status_code}）")
                    )
                if resp.status_code in (400, 422):
                    record.error_code = "qido_query_rejected"
                    self._log(logging.WARNING, service, url, resp.status_code, attempt)
                    raise DicomwebBadRequest(
                        self.scrub(f"{service} 请求被对端拒绝（HTTP {resp.status_code}）")
                    )
                self._log(logging.INFO, service, url, resp.status_code, attempt)
                return resp

            if attempt < self._max_attempts:
                self._sleep(self._delay(attempt))

        record.error_code = (
            "qido_timeout"
            if isinstance(last_transport_exc, httpx.TimeoutException)
            else "qido_unreachable"
        )
        message = self.scrub(f"{service} 出站失败（已重试 {self._max_attempts} 次）：{url}")
        if isinstance(last_transport_exc, httpx.TimeoutException):
            raise DicomwebTimeout(message) from last_transport_exc
        raise DicomwebUnavailable(message) from last_transport_exc

    def get(
        self,
        url: str,
        *,
        service: str,
        headers: Mapping[str, str] | None = None,
        params: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        """GET；404 与其余 4xx 原样返回给调用方判定业务语义。"""
        return self.request("GET", url, service=service, headers=headers, params=params)

    def get_dicom_json(
        self,
        url: str,
        *,
        service: str,
        params: Mapping[str, str] | None = None,
    ) -> object:
        """GET 并要求响应是 DICOM JSON（PS3.18 Annex F）；非 JSON 即协议错误。"""
        resp = self.get(
            url,
            service=service,
            headers={"Accept": "application/dicom+json"},
            params=params,
        )
        if resp.status_code == 404:
            raise DicomwebNotFound(self.scrub(f"{service} 对象不存在（HTTP 404）：{url}"))
        try:
            return resp.json()
        except ValueError as exc:
            raise DicomwebProtocolError(f"{service} 响应不是合法 DICOM JSON") from exc

    def get_dicom_instance(
        self,
        url: str,
        *,
        service: str,
    ) -> Dataset:
        """WADO-RS 取回单实例的 Part 10 字节流并解析。"""
        resp = self.get(url, service=service, headers={"Accept": "application/dicom"})
        if resp.status_code == 404:
            raise DicomwebNotFound(self.scrub(f"{service} 实例不存在（HTTP 404）：{url}"))
        if resp.status_code >= 400:
            raise DicomwebBadRequest(
                self.scrub(f"{service} 返回 HTTP {resp.status_code}：{url}")
            )
        try:
            return dcmread(BytesIO(resp.content), force=True)
        except Exception as exc:  # pydicom 抛的异常类型较杂，统一归为协议错误
            raise DicomwebProtocolError(f"{service} 响应不是可解析的 DICOM 实例") from exc

    def _delay(self, attempt: int) -> float:
        """指数退避：第 1 次失败等 base×2，第 2 次等 base×4，并夹在 [min, max]。"""
        base, low, high = self._backoff
        return min(max(base * (2**attempt), low), high)


# ---------------------------------------------------------------------------
# 客户端（QIDO-RS + WADO-RS 业务动作）
# ---------------------------------------------------------------------------


@dataclass
class DicomwebClient:
    """读侧客户端：一个传输 + QIDO-RS 查询 + WADO-RS 取帧 + 读侧字段映射。"""

    transport: DicomwebTransport
    #: 对端每次出站的记录（契约测试断言「5xx 重试 3 次 / 401 只发 1 次」）
    attempts: list[AttemptLog] = field(default_factory=list)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, **kwargs) -> "DicomwebClient":
        """凭据位只从环境变量取；缺项在出站前即报错。"""
        return cls(DicomwebTransport.from_env(env, **kwargs))

    @classmethod
    def from_config(cls, config, **kwargs) -> "DicomwebClient":
        return cls(DicomwebTransport(DicomwebEndpoint.from_config(config), **kwargs))

    def close(self) -> None:
        self.transport.close()

    def __enter__(self) -> "DicomwebClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _record(self) -> AttemptLog | None:
        record = self.transport.last_attempt
        if record is not None:
            self.attempts.append(record)
        return record

    # -- QIDO-RS ---------------------------------------------------------
    def qido_series(
        self,
        study_instance_uid: str,
        *,
        extra_filters: Mapping[str, str] | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, object]]:
        """召回检查下的序列（DICOM JSON 原文列表）。

        ``includefield`` **只带读侧字段**：QIDO-RS 只回显被请求的标签，
        少请求一个就少回显一个，患者标识这类标签因此不会出现在链路上。
        """
        params: dict[str, str] = {
            "includefield": ",".join(READ_SIDE_TAGS),
            "limit": str(limit),
            "offset": str(offset),
        }
        params.update({k: v for k, v in (extra_filters or {}).items()})
        url = f"/studies/{study_instance_uid}/series"
        payload = self.transport.get_dicom_json(url, service="QIDO-RS", params=params)
        self._record()
        if not isinstance(payload, list):
            raise DicomwebProtocolError("QIDO-RS 序列响应应为 DICOM JSON 对象数组")
        return payload

    def qido_instances(
        self,
        study_instance_uid: str,
        series_instance_uid: str,
    ) -> list[InstanceReadFields]:
        """召回序列内的实例，并直接映射到读侧产品模型。"""
        url = f"/studies/{study_instance_uid}/series/{series_instance_uid}/instances"
        payload = self.transport.get_dicom_json(url, service="QIDO-RS")
        self._record()
        if not isinstance(payload, list):
            raise DicomwebProtocolError("QIDO-RS 实例响应应为 DICOM JSON 对象数组")
        rows = [map_read_side_fields(obj) for obj in payload]
        rows.sort(key=lambda r: (r.instance_number is None, r.instance_number or 0))
        return rows

    # -- WADO-RS ---------------------------------------------------------
    def wado_instance(
        self,
        study_instance_uid: str,
        series_instance_uid: str,
        sop_instance_uid: str,
    ) -> tuple[Dataset, InstanceReadFields]:
        """WADO-RS 取回单实例，返回 ``(数据集, 读侧字段)``。

        原始像素只在内存里，调用方拿到的 :class:`InstanceReadFields` 不含
        PixelData——**读侧字段映射刻意不含像素**，落库 / 进日志的只有这些。
        """
        url = (
            f"/studies/{study_instance_uid}/series/{series_instance_uid}"
            f"/instances/{sop_instance_uid}"
        )
        ds = self.transport.get_dicom_instance(url, service="WADO-RS")
        self._record()
        return ds, map_read_side_fields(ds)

    def read_side_fields(
        self,
        study_instance_uid: str,
        series_instance_uid: str,
        sop_instance_uid: str,
    ) -> InstanceReadFields:
        """只取读侧字段（不需要像素时用这个，省一次下游计算）。"""
        return self.wado_instance(
            study_instance_uid, series_instance_uid, sop_instance_uid
        )[1]


def includefield_param() -> str:
    """读侧 ``includefield`` 取参串（QIDO-RS PS3.18 §6.7.1.2）。"""
    return ",".join(READ_SIDE_TAGS)


def series_request_params(
    *,
    modality: str = "",
    body_part_examined: str = "",
    limit: int = 50,
    offset: int = 0,
) -> dict[str, str]:
    """序列召回的完整查询参数（查询条件 + includefield + 分页）。"""
    params = {"includefield": includefield_param(), "limit": str(limit), "offset": str(offset)}
    if modality:
        params["Modality"] = modality
    if body_part_examined:
        params["BodyPartExamined"] = body_part_examined
    return params


def instance_request_params() -> dict[str, str]:
    """实例召回的查询参数（只带 includefield，不带过滤条件）。"""
    return {"includefield": includefield_param()}


__all__ = [
    "ENV_BASE_URL",
    "ENV_AUTH_TOKEN",
    "READ_SIDE_FIELDS",
    "READ_SIDE_TAGS",
    "DEFAULT_MAX_ATTEMPTS",
    "AttemptLog",
    "DicomwebClient",
    "DicomwebEndpoint",
    "DicomwebTransport",
    "InstanceReadFields",
    "includefield_param",
    "instance_request_params",
    "map_read_side_fields",
    "scrub_secrets",
    "series_request_params",
]