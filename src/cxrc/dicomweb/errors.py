"""DICOMweb 传输与协议错误。

只在这一层把 httpx 的异常翻译成院内可读的语义错误，避免业务层出现
裸 httpx 异常类型。所有异常均不含凭据内容。

每个异常类都带一个**可枚举错误码** `DicomwebErrorCode`：调用方（状态机、
审计台账、SSE 事件、CLI 退出码）据此做分支，而不必去 match 异常类或解析
错误文案。错误码是稳定契约，文案会改、码不会改。
"""

from __future__ import annotations

from enum import Enum


class DicomwebErrorCode(str, Enum):
    """出站交互失败的可枚举原因码。

    取值用小写下划线，便于直接进 JSON / 事件流 / 审计台账；
    ``str`` 混入基类使 ``json.dumps`` 序列化为可读字符串。
    """

    TIMEOUT = "qido_timeout"
    UNREACHABLE = "qido_unreachable"
    SERVER_ERROR = "qido_server_error"
    AUTH_FAILED = "qido_auth_failed"
    NOT_FOUND = "qido_not_found"
    QUERY_REJECTED = "qido_query_rejected"
    BAD_DICOM_JSON = "qido_bad_dicom_json"
    #: 凭据位 / 端点环境变量缺失或为空（**出站前**失败，不发任何请求）
    CREDENTIAL_MISSING = "qido_credential_missing"


class DicomwebError(RuntimeError):
    """DICOMweb 交互失败的基类。"""

    http_status: int | None = None
    #: 可枚举错误码；业务层按它分支，不解析文案
    code: DicomwebErrorCode = DicomwebErrorCode.UNREACHABLE

    @property
    def error_code(self) -> str:
        """错误码的字符串形态（供 JSON / 台账字段直接落盘）。"""
        return self.code.value


class DicomwebUnavailable(DicomwebError):
    """连接失败 / 服务端 5xx：对端 PACS 不可达或自身故障。"""

    code = DicomwebErrorCode.UNREACHABLE


class DicomwebTimeout(DicomwebUnavailable):
    """超时：请求已发出但对端未在期限内应答。"""

    code = DicomwebErrorCode.TIMEOUT


class DicomwebServerError(DicomwebUnavailable):
    """5xx：对端明确报错（非本端原因，不宜重试同一路径）。"""

    code = DicomwebErrorCode.SERVER_ERROR


class DicomwebAuthFailed(DicomwebError):
    """401 / 403：凭据位不足或无权限（不回显 token）。"""

    code = DicomwebErrorCode.AUTH_FAILED


class DicomwebBadRequest(DicomwebError):
    """400 / 422：请求或字段不被对端接受。"""

    code = DicomwebErrorCode.QUERY_REJECTED


class DicomwebNotFound(DicomwebError):
    """404：序列 / 实例不存在。"""

    code = DicomwebErrorCode.NOT_FOUND


class DicomwebProtocolError(DicomwebError):
    """200 但响应不是合法 DICOM JSON / DICOM 字节流。"""

    code = DicomwebErrorCode.BAD_DICOM_JSON


class DicomwebConfigMissing(DicomwebError):
    """凭据位 / 端点环境变量缺失或为空串。

    **出站前**即失败：宁可一条请求都不发，也不带着空 token 去打 PACS——
    那种 401 会在对端审计日志里留下「无凭据访问」记录，且看不出是本端配置漏了。
    """

    code = DicomwebErrorCode.CREDENTIAL_MISSING

    def __init__(self, missing: list[str]) -> None:
        self.missing = list(missing)
        super().__init__(
            "缺少必需环境变量: " + ", ".join(self.missing) + "（凭据只从环境变量读取）"
        )


#: 错误码 → 异常类。业务层要「按码兜住」时用它反查，不依赖异常继承树。
CODE_TO_EXCEPTION: dict[DicomwebErrorCode, type[DicomwebError]] = {
    DicomwebErrorCode.TIMEOUT: DicomwebTimeout,
    DicomwebErrorCode.UNREACHABLE: DicomwebUnavailable,
    DicomwebErrorCode.SERVER_ERROR: DicomwebServerError,
    DicomwebErrorCode.AUTH_FAILED: DicomwebAuthFailed,
    DicomwebErrorCode.NOT_FOUND: DicomwebNotFound,
    DicomwebErrorCode.QUERY_REJECTED: DicomwebBadRequest,
    DicomwebErrorCode.BAD_DICOM_JSON: DicomwebProtocolError,
    DicomwebErrorCode.CREDENTIAL_MISSING: DicomwebConfigMissing,
}


__all__ = [
    "DicomwebError",
    "DicomwebUnavailable",
    "DicomwebTimeout",
    "DicomwebServerError",
    "DicomwebAuthFailed",
    "DicomwebBadRequest",
    "DicomwebNotFound",
    "DicomwebProtocolError",
    "DicomwebConfigMissing",
    "DicomwebErrorCode",
    "CODE_TO_EXCEPTION",
]
