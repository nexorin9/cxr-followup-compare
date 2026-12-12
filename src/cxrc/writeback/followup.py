"""随访文档 POST 客户端与响应分流：第二真实写回面。

**为什么不复用 SR 写回那条路径**——PACS 的 STOW-RS 是 DICOM 语境，对端认
``multipart/related`` 与 SOP Instance UID；随访文档对端认 JSON、认幂等键。
端点、报文、响应码含义三样都不同，硬套会把两条路的失败语义搅在一起。
但**分流口径必须一致**：4xx 一律显式报错不重试、5xx 才退避重发、失败不
静默吞掉。因此本模块只做一件 STOW 那边没有的事——把 2xx 补进契约表，
其余状态码全部委托 :func:`~cxrc.dicomweb.stow.contract_for`。

于是「4xx 一次都不重试、5xx 退避后显式报错」这两条纪律在这里不是各写一遍，
而是**同一张表**（:data:`~cxrc.dicomweb.stow.RESPONSE_CONTRACT`）的两行。

回执落库复用 ``writeback_ledger``，幂等键加 :data:`FOLLOWUP_RECEIPT_PREFIX`
前缀：两类写回面的键空间因此天然隔离，SR 回执重发不会撞掉随访回执，反之亦然。
台账每行仍然是**条目级**的（ledger 以 item_id 组织），一份文档含几条条目就落
几行，审计按条目查随访记录时不必再解报文。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any, Callable

import httpx

from ..dicomweb.receipt import utcnow
from ..dicomweb.stow import (
    DEFAULT_BACKOFF_BASE,
    DEFAULT_BACKOFF_MAX,
    DEFAULT_BACKOFF_MIN,
    DEFAULT_MAX_ATTEMPTS,
    RESPONSE_CONTRACT,
    STATUS_STOW_FAILED,
    STATUS_WRITTEN_BACK,
    ResponseContract,
    StowResult,
    contract_for,
    OTHER_4XX_CONTRACT,
)
from ..state.lifecycle import STATUS_PENDING_CONFIRMATION
from .payload import FollowupDocRequest, assert_body_has_no_identity

#: 台账里随访回执的结果码前缀。与 SR 回执共用一张表、同一批列，用前缀区分写入面。
FOLLOWUP_RECEIPT_PREFIX = "随访文档/"

#: 对端不可达（超时 / 连接失败 / 传输层报错）时的结果码
FOLLOWUP_UNREACHABLE = f"{FOLLOWUP_RECEIPT_PREFIX}对端不可达"

#: 随访文档端点路径。院内 EMR 侧按「一次随访一份文档」组织，不带条目 id 段。
FOLLOWUP_DOC_PATH = "/api/followup/documents"

#: 2xx 在七类响应表里没有对应行——STOW 的 200/202 是 STOW 语境（实例入库），
#: 随访文档的 200/201/202 一律表示「文档已落库」。这里单独补一行，
#: 其余状态码仍然查 :func:`contract_for`，不复制第二张表。
FOLLOWUP_2XX_CONTRACT = ResponseContract(
    key="followup_stored",
    result_code=f"{FOLLOWUP_RECEIPT_PREFIX}文档已写入",
    next_status=STATUS_WRITTEN_BACK,
    retryable=False,
    outbound_budget=1,
    action="随访文档已写入病历：条目标记「已回写」，两条写回面均已送达。",
)


def prefixed(result_code: str) -> str:
    """给结果码加随访文档前缀（已带前缀的原样返回）。"""
    return result_code if result_code.startswith(FOLLOWUP_RECEIPT_PREFIX) else (
        f"{FOLLOWUP_RECEIPT_PREFIX}{result_code}"
    )


def unprefixed(result_code: str) -> str:
    """去掉前缀还原成 STOW 语境的裸结果码，便于反查共享的那张契约表。"""
    return result_code[len(FOLLOWUP_RECEIPT_PREFIX) :] if result_code.startswith(
        FOLLOWUP_RECEIPT_PREFIX
    ) else result_code


def followup_contract(status_code: int) -> ResponseContract:
    """HTTP 状态码 → 随访写回面的契约条目。

    2xx 走 :data:`FOLLOWUP_2XX_CONTRACT`；其余**原样委托**
    :func:`~cxrc.dicomweb.stow.contract_for`，只把结果码加上前缀，
    条目去向与可否重发一律沿用共享表里的那几行。
    """
    if 200 <= status_code < 300:
        return FOLLOWUP_2XX_CONTRACT
    base = contract_for(status_code)
    if base.result_code.startswith(FOLLOWUP_RECEIPT_PREFIX):
        return base
    return replace(base, result_code=prefixed(base.result_code))


def followup_contract_action(result_code: str) -> str:
    """按（带前缀的）结果码取交班说明，界面在回执旁直接显示「接下来怎么办」。"""
    if result_code == FOLLOWUP_2XX_CONTRACT.result_code:
        return FOLLOWUP_2XX_CONTRACT.action
    bare = unprefixed(result_code)
    for contract in (FOLLOWUP_2XX_CONTRACT,) + RESPONSE_CONTRACT:
        if contract.result_code == bare:
            return contract.action
    if bare == unprefixed(FOLLOWUP_UNREACHABLE):
        return "对端不可达：条目留在「待确认」，待网络恢复后人工重发，不自动补发。"
    return OTHER_4XX_CONTRACT.action


@dataclass(frozen=True)
class FollowupResult:
    """一次随访文档 POST 的可核对结论。字段与 :class:`StowResult` 同构，
    这样状态机与失败摘要不必为第二个写入面再写一套读法。"""

    result_code: str
    http_status: int | None
    next_status: str
    retryable: bool
    detail: str = ""
    attempts: int = 1
    idempotency_key: str = ""

    @property
    def accepted(self) -> bool:
        return self.next_status == STATUS_WRITTEN_BACK

    @property
    def failed(self) -> bool:
        return not self.accepted

    @property
    def key(self) -> str:
        """台账幂等键：加前缀与 SR 写回面隔离。"""
        return prefixed(self.idempotency_key)

    def as_stow_result(self) -> StowResult:
        """转成 STOW 语境的 :class:`StowResult`，供 :mod:`cxrc.state.guard`
        现有的失败摘要直接复用——不重写一份摘要结构。"""
        return StowResult(
            result_code=self.result_code,
            http_status=self.http_status,
            next_status=self.next_status,
            retryable=self.retryable,
            detail=self.detail,
            attempts=self.attempts,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "结果码": self.result_code,
            "HTTP状态": self.http_status,
            "条目状态": self.next_status,
            "可重试": self.retryable,
            "出站次数": self.attempts,
            "对端说明": self.detail,
            "幂等键": self.idempotency_key,
        }


def _detail(resp: httpx.Response) -> str:
    """取对端说明前 200 字，空体返回空串。凭据不会出现在这一段里。"""
    try:
        return (resp.text or "")[:200]
    except Exception:  # pragma: no cover - 响应体不可解码时不影响分流
        return ""


class FollowupDocClient:
    """随访文档 HTTP POST 客户端。

    出站纪律与 SR 写回完全一致：

    - **凭据只从环境变量进**（``EMR_FOLLOWUP_DOC_TOKEN``），构造函数收到什么就
      用什么，不从命令行参数取、不写死在代码里、不进日志；
    - **只重试可重试的失败**——由契约表的 ``retryable`` 决定，401/403/400
      一次都不重发（否则对端鉴权日志会被刷爆）；
    - **失败不静默**——对端不可达与被拒都返回带结果码/响应码/出站次数的
      :class:`FollowupResult`，由调用方决定把条目留在「待确认」还是别的处置。
    """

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
        path: str = FOLLOWUP_DOC_PATH,
        sleep: Callable[[float], None] = time.sleep,
        client: httpx.Client | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._token = token
        self._path = path
        self._max_attempts = max(1, int(max_attempts))
        self._backoff_base = backoff_base
        self._backoff_min = backoff_min
        self._backoff_max = backoff_max
        self._sleep = sleep
        self._owns_client = client is None
        self._client = client or httpx.Client(base_url=self._base_url, timeout=timeout)

    @classmethod
    def from_config(cls, config: Any, **kwargs: Any) -> "FollowupDocClient":
        """从 ``config.Config`` 取端点与凭据位（凭据真源永远是环境变量）。"""
        return cls(config.emr_followup_doc_base_url, config.emr_followup_doc_token, **kwargs)

    @property
    def endpoint(self) -> str:
        return f"{self._base_url}{self._path}"

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "FollowupDocClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def post_document(self, request: FollowupDocRequest) -> FollowupResult:
        """把一份已组装好的报文 POST 给随访文档端点。

        **出站前再扫一次报文**——:func:`build_request` 已经扫过，这里是第二道，
        防止调用方绕过构造器直接塞一个自己拼的报文对象进来。
        """
        payload = request.to_json()
        assert_body_has_no_identity(payload)
        headers = request.headers(self._token)

        for attempt in range(1, self._max_attempts + 1):
            try:
                resp = self._client.post(self.endpoint, content=payload, headers=headers)
            except (httpx.TimeoutException, httpx.TransportError):
                if attempt >= self._max_attempts:
                    return FollowupResult(
                        result_code=FOLLOWUP_UNREACHABLE,
                        http_status=None,
                        next_status=STATUS_STOW_FAILED,
                        retryable=True,
                        detail="连接随访文档端点失败（超时或传输层错误）",
                        attempts=attempt,
                        idempotency_key=request.idempotency_key,
                    )
                self._sleep(self._backoff(attempt))
                continue

            contract = followup_contract(resp.status_code)
            result = FollowupResult(
                result_code=contract.result_code,
                http_status=resp.status_code,
                next_status=contract.next_status,
                retryable=contract.retryable,
                detail=_detail(resp),
                attempts=attempt,
                idempotency_key=request.idempotency_key,
            )
            if not result.retryable or attempt >= self._max_attempts:
                return result
            self._sleep(self._backoff(attempt))
        # 循环必然返回；保留一行以免静态检查报缺省返回
        return FollowupResult(  # pragma: no cover
            result_code=FOLLOWUP_UNREACHABLE,
            http_status=None,
            next_status=STATUS_STOW_FAILED,
            retryable=True,
            detail="重试预算耗尽",
            attempts=self._max_attempts,
            idempotency_key=request.idempotency_key,
        )

    def _backoff(self, attempt: int) -> float:
        """指数退避并夹在下限/上限之间，与 SR 写回同一公式。"""
        return max(self._backoff_min, min(self._backoff_max, self._backoff_base * 2**attempt))


def receipt_from_followup_result(
    result: FollowupResult,
    *,
    item_id: str,
    study_instance_uid: str,
    sop_instance_uid: str = "",
    clock: Callable[[], str] = utcnow,
) -> dict[str, Any]:
    """把一次随访 POST 的结果转成台账行参数（每个条目一行）。

    台账以条目为单位组织，而一份文档含多条条目，因此行键在报文幂等键后缀上
    ``item_id``：同一份文档的各条目各自占一行，重发整份文档时行键不变、
    依旧命中唯一约束（返回 False、原记录不覆盖）。

    回执里没有患者身份：随访文档只以 Study/SOP Instance UID 与幂等键定位对象。
    """
    return {
        "idempotency_key": f"{result.key}#{item_id}",
        "item_id": item_id,
        "study_instance_uid": study_instance_uid,
        "sop_instance_uid": sop_instance_uid,
        "result_code": result.result_code,
        "http_status": result.http_status,
        "outbound_attempts": result.attempts,
        "peer_message": result.detail,
        "receipted_at": clock(),
    }


def record_followup_receipt(
    store: Any, rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """把一批条目级回执行入审计台账。

    返回每行的落库结果（True=新入账，False=幂等键已存在、原记录未改）。
    **失败不写台账**——失败走 ``writeback_failure``，这样台账里出现的每一行
    都是「对端确实收到了」，而条目状态轨迹不会被一次没发出去的尝试污染。
    判定口径就是契约表的 ``next_status``：只有落到「已回写」的那类结果码才入账。

    重发整份文档时，已经落定的随访回执**原样保留**：不追加对端原文、不累加
    出站次数（``record_writeback`` 自带的升级逻辑只服务于「上次失败这次成功」，
    对已经成功的那一行必须短路，否则重发会把回执改写掉）。
    """
    out: list[bool] = []
    for row in rows:
        code = str(row.get("result_code") or "")
        if _next_status_of(code) != STATUS_WRITTEN_BACK:
            continue
        key = str(row.get("idempotency_key") or "")
        existing = store.find_writeback(key) if key else None
        if existing is not None and _next_status_of(
            str(existing.get("result_code") or "")
        ) == STATUS_WRITTEN_BACK:
            out.append(False)
            continue
        out.append(bool(store.record_writeback(**row)))
    return out


def list_followup_receipts(store: Any, *, item_id: str | None = None) -> list[dict[str, Any]]:
    """按条目回读**随访文档面**的回执（过滤掉 SR 写回面的行）。"""
    rows = store.list_writebacks(item_id=item_id)
    out: list[dict[str, Any]] = []
    for row in rows:
        code = str(row.get("result_code") or "")
        if not code.startswith(FOLLOWUP_RECEIPT_PREFIX):
            continue
        out.append(
            {
                "幂等键": row.get("idempotency_key"),
                "条目": row.get("item_id"),
                "检查UID": row.get("study_instance_uid"),
                "SR实例UID": row.get("sop_instance_uid"),
                "结果码": code,
                "响应码": row.get("http_status"),
                "出站次数": row.get("outbound_attempts"),
                "对端消息": row.get("peer_message"),
                "回执时间": row.get("receipted_at"),
                "条目状态": _next_status_of(code),
                "可重试": _retryable_of(code),
                "交班说明": followup_contract_action(code),
            }
        )
    return out


def _next_status_of(result_code: str) -> str:
    bare = unprefixed(result_code)
    if bare == unprefixed(FOLLOWUP_UNREACHABLE):
        return STATUS_STOW_FAILED
    for contract in (FOLLOWUP_2XX_CONTRACT,) + RESPONSE_CONTRACT:
        if unprefixed(contract.result_code) == bare:
            return contract.next_status
    return STATUS_PENDING_CONFIRMATION


def _retryable_of(result_code: str) -> bool:
    bare = unprefixed(result_code)
    for contract in (FOLLOWUP_2XX_CONTRACT,) + RESPONSE_CONTRACT:
        if unprefixed(contract.result_code) == bare:
            return contract.retryable
    return True


__all__ = [
    "FOLLOWUP_2XX_CONTRACT",
    "FOLLOWUP_DOC_PATH",
    "FOLLOWUP_RECEIPT_PREFIX",
    "FOLLOWUP_UNREACHABLE",
    "FollowupDocClient",
    "FollowupResult",
    "followup_contract",
    "followup_contract_action",
    "list_followup_receipts",
    "prefixed",
    "receipt_from_followup_result",
    "record_followup_receipt",
    "unprefixed",
]