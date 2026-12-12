"""QIDO-RS 序列召回（读）。

主路径第一步：按检查号 / StudyInstanceUID 向 PACS 召回「本次检查」的候选序列。
凭据只从环境变量经config.Config 传入，**不接受命令行传入**，也不写进日志。

协议：DICOM PS3.18 §10.3
  GET {base}/studies/{StudyInstanceUID}/series
      ?Modality=...&BodyPartExamined=...&includefield=00200013,00080020
        &limit=...&offset=...
Accept: application/dicom+json

分页按 PS3.18 §8.9.5 的 ``limit`` / ``offset`` 语义循环翻页，并以
:data:`DEFAULT_MAX_PAGES` 作为**硬上限**：真实 PACS 在极端情况下可能对空页
反复返回满页，不设上限就会变成无界拉取。命中上限时置 ``truncated=True``
显式上报，而不是悄悄少给几条。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date

from pydicom.datadict import tag_for_keyword
from pydicom.dataset import Dataset
from pydicom.multival import MultiValue

from .client import DicomwebEndpoint, DicomwebTransport
from .errors import (
    DicomwebBadRequest,
    DicomwebNotFound,
    DicomwebProtocolError,
    DicomwebUnavailable,
)

#: 需要从实例级属性里带上来的标签（QIDO-RS includefield，见 PS3.18 §6.7.1.2）
#: StudyInstanceUID 必须显式请求：真实 PACS 只回显被请求的字段，不请求就没有，
#: 而四键绑定要靠它确认候选序列确实属于本次检查（防跨检查混入）；
#: Modality / BodyPartExamined 同理，否则模态与部位层只能空洞通过。
INCLUDE_FIELDS = (
    "0020000D",
    "0020000E",
    "00185101",
    "00080020",
    "00080060",
    "00180015",
)

#: 单页条数上限（PS3.18 §8.9.5：limit 为 0 时服务端自行决定页大小，
#: 实现差异大，这里固定页大小，不依赖对端默认）。
DEFAULT_PAGE_SIZE = 50
#: 单次召回落页数硬上限：1 页 50 条 × 10 页 = 500 条序列候选，
#: 远超一次随访对比所需，超过即视为异常，停在上限并上报 truncated。
DEFAULT_MAX_PAGES = 10
MAX_PAGE_SIZE = 200

#: 常用标签（用关键字查表，避免手写十六进制出错）
TAG_STUDY_UID = tag_for_keyword("StudyInstanceUID")
TAG_SERIES_UID = tag_for_keyword("SeriesInstanceUID")
TAG_SOP_UID = tag_for_keyword("SOPInstanceUID")
TAG_INSTANCE_NUMBER = tag_for_keyword("InstanceNumber")
TAG_MODALITY = tag_for_keyword("Modality")
TAG_BODY_PART = tag_for_keyword("BodyPartExamined")
TAG_VIEW_POSITION = tag_for_keyword("ViewPosition")
TAG_STUDY_DATE = tag_for_keyword("StudyDate")
TAG_SERIES_INSTANCES = tag_for_keyword("NumberOfSeriesRelatedInstances")


@dataclass(frozen=True)
class SeriesCandidate:
    """一次召回得到的序列级候选（尚不构成配对结论）。

    刻意**不含 PatientID**：患者标识只在内存中用于四键绑定，不外传、不落库。
    """

    study_instance_uid: str
    series_instance_uid: str
    modality: str
    body_part_examined: str
    view_position: str
    study_date: str
    instance_count: int

    @property
    def study_date_missing(self) -> bool:
        """检查日期缺失或不可解析。

        真实 PACS 里老设备导出的序列常缺 (0008,0020) StudyDate。这类候选
        不能被当成「历史最早」参与倒序，只能排到末位由人判断——所以这里
        单列一个可查询标记，而不是把空串当日期去比大小。
        """
        return parse_study_date(self.study_date) is None

    def as_dict(self) -> dict[str, object]:
        return {
            "study_instance_uid": self.study_instance_uid,
            "series_instance_uid": self.series_instance_uid,
            "modality": self.modality,
            "body_part_examined": self.body_part_examined,
            "view_position": self.view_position,
            "study_date": self.study_date,
            "instance_count": self.instance_count,
        }


@dataclass(frozen=True)
class SeriesPage:
    """一次分页召回的结果与元信息（便于契约测试核对出站次数）。"""

    items: list[SeriesCandidate] = field(default_factory=list)
    #: 本次召回实际发出的出站 GET 次数（= 翻了多少页）
    pages_fetched: int = 0
    page_size: int = DEFAULT_PAGE_SIZE
    offset: int = 0
    #: 因命中 max_pages 上限而**未取全**，调用方须按「候选可能不全」处理
    truncated: bool = False

    def __len__(self) -> int:
        return len(self.items)


def parse_study_date(raw: str) -> date | None:
    """把 DICOM DA（YYYYMMDD，可带时间与小数秒）解析成 ``date``。

    空串、缺位、非法月份一律返回 ``None``（不可用），交由调用方排序兜底。
    """
    if not raw:
        return None
    digits = "".join(ch for ch in raw[:8] if ch.isdigit())
    if len(digits) != 8:
        return None
    try:
        return date(int(digits[:4]), int(digits[4:6]), int(digits[6:8]))
    except ValueError:
        return None


def _descending_date_key(candidate: SeriesCandidate) -> tuple[bool, date, str]:
    """倒序排序键：可用日期优先，同日按 SeriesInstanceUID 稳定排序。

    ``False``（缺日期）排在所有可用日期之后——``reverse=True`` 下布尔量为
    False 的项落末位。SeriesInstanceUID 兜底保证同一检查内多序列的顺序
    不随服务端返回顺序漂移。
    """
    parsed = parse_study_date(candidate.study_date)
    return (parsed is not None, parsed or date.min, candidate.series_instance_uid)


def sort_series_by_study_date_desc(candidates: list[SeriesCandidate]) -> list[SeriesCandidate]:
    """按检查日期倒序（新的在前），缺日期排末位；不修改入参。"""
    return sorted(candidates, key=_descending_date_key, reverse=True)


def _first_value(raw: object) -> str:
    """取 DICOM 元素的第一个值。

    `Dataset.get` 返回的是 ``DataElement``，DICOM JSON 里单值字段又可能是
    str 或 list，三种形态都要摊平，否则会把 "(0018,5101) View Position…"
    这种 repr 当成真实值带进业务对象。
    """
    value = getattr(raw, "value", raw)
    if isinstance(value, (list, tuple, MultiValue)):
        seq = list(value)
        if not seq:
            return ""
        first = seq[0]
        return "" if first is None else str(first)
    return "" if value is None else str(value)


class QidoClient:
    """QIDO-RS 客户端：复用 :class:`.client.DicomwebTransport` 的出站通道。

    出站语义（凭据位 / 超时 / 5xx 有界退避重试 / 401·403 不重试 / 日志脱敏）
    统一由传输层承担，这里只做 **QIDO-RS 的协议语义**：URL 拼装、查询参数、
    分页与响应映射。WADO-RS 走同一个传输层，两条腿的重试预算不会分叉。
    """

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        timeout: float = 10.0,
        transport: DicomwebTransport | None = None,
        **transport_kwargs,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        if transport is not None:
            self._transport = transport
        else:
            transport_kwargs.setdefault("sleep", time.sleep)
            self._transport = DicomwebTransport(
                DicomwebEndpoint(base_url=self._base_url, auth_token=token),
                read_timeout=timeout,
                **transport_kwargs,
            )

    @property
    def transport(self) -> DicomwebTransport:
        """共用传输层（CLI / 契约测试读它的 ``last_attempt`` 与 ``attempts``）。"""
        return self._transport

    def close(self) -> None:
        self._transport.close()

    def __enter__(self) -> "QidoClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- 序列召回 --------------------------------------------------------
    def recall_series(
        self,
        study_instance_uid: str,
        *,
        modality: str = "DX",
        body_part_examined: str = "CHEST",
        page_size: int = DEFAULT_PAGE_SIZE,
        offset: int = 0,
        max_pages: int = DEFAULT_MAX_PAGES,
        sort_by_study_date: bool = True,
    ) -> list[SeriesCandidate]:
        """召回该次检查下的候选序列（真实出站 HTTP 调用，按页循环）。

        返回空列表只表示对端确实回报「本次检查无可用序列」；对端超时 /
        401 / 404 / 5xx 一律抛 :mod:`.errors` 里的异常（各带可枚举错误码），
        **不会**退化成空列表冒充「没有历史片」——那会让业务侧把取片失败
        误判成无需随访。是否「无历史片」由调用方结合异常情况判断。
        """
        return self.recall_series_page(
            study_instance_uid,
            modality=modality,
            body_part_examined=body_part_examined,
            page_size=page_size,
            offset=offset,
            max_pages=max_pages,
            sort_by_study_date=sort_by_study_date,
        ).items

    def recall_series_page(
        self,
        study_instance_uid: str,
        *,
        modality: str = "DX",
        body_part_examined: str = "CHEST",
        page_size: int = DEFAULT_PAGE_SIZE,
        offset: int = 0,
        max_pages: int = DEFAULT_MAX_PAGES,
        sort_by_study_date: bool = True,
    ) -> SeriesPage:
        """分页召回并附带元信息（页数 / 是否取全）。

        每页一次出站 GET，`limit` 固定、``offset`` 递增；返回空页或不满页即停。
        翻到 ``max_pages`` 仍为满页则停止并置 ``truncated=True``。
        """
        if not 1 <= page_size <= MAX_PAGE_SIZE:
            raise DicomwebBadRequest(f"页大小须在 1..{MAX_PAGE_SIZE} 之间（收到 {page_size}）")
        if offset < 0:
            raise DicomwebBadRequest(f"offset 不能为负（收到 {offset}）")
        if max_pages < 1:
            raise DicomwebBadRequest(f"页数上限至少为 1（收到 {max_pages}）")

        items: list[SeriesCandidate] = []
        pages = 0
        truncated = False
        skip = offset
        while pages < max_pages:
            page = self._request_series_page(
                study_instance_uid,
                modality=modality,
                body_part_examined=body_part_examined,
                limit=page_size,
                offset=skip,
            )
            pages += 1
            items.extend(page)
            # 不满页 = 到底了；有满页且已到上限 = 可能没取全
            if len(page) < page_size:
                break
            skip += page_size
            if pages >= max_pages:
                truncated = True
        if sort_by_study_date:
            items = sort_series_by_study_date_desc(items)
        return SeriesPage(
            items=items,
            pages_fetched=pages,
            page_size=page_size,
            offset=offset,
            truncated=truncated,
        )

    def _request_series_page(
        self,
        study_instance_uid: str,
        *,
        modality: str,
        body_part_examined: str,
        limit: int,
        offset: int,
    ) -> list[SeriesCandidate]:
        """发一次 QIDO-RS 请求并解析一页。异常一律带可枚举错误码。"""
        url = f"/studies/{study_instance_uid}/series"
        params = {
            "Modality": modality,
            "BodyPartExamined": body_part_examined,
            "includefield": ",".join(INCLUDE_FIELDS),
            "limit": str(limit),
            "offset": str(offset),
        }
        # 传输层已处理 5xx 重试 / 401·403 / 400·422 / 超时，这里只补
        # QIDO-RS 特有的两个语义：404 = 检查不存在、其余 4xx = 不可用。
        resp = self._transport.get(
            url,
            service="QIDO-RS",
            headers={"Accept": "application/dicom+json"},
            params=params,
        )
        if resp.status_code == 404:
            raise DicomwebNotFound(f"检查不存在（HTTP 404）：{study_instance_uid}")
        if resp.status_code >= 400:
            raise DicomwebUnavailable(f"QIDO-RS 返回 HTTP {resp.status_code}")

        try:
            payload = resp.json()
        except ValueError as exc:
            raise DicomwebProtocolError("QIDO-RS 响应不是合法 JSON") from exc
        if not isinstance(payload, list):
            raise DicomwebProtocolError("QIDO-RS 响应应为序列对象数组")

        candidates: list[SeriesCandidate] = []
        for obj in payload:
            ds = Dataset.from_json(obj)
            series_uid = _first_value(ds.get(TAG_SERIES_UID))
            if not series_uid:
                raise DicomwebProtocolError("QIDO-RS 序列对象缺 SeriesInstanceUID")
            raw_count = _first_value(ds.get(TAG_SERIES_INSTANCES))
            try:
                instance_count = int(raw_count) if raw_count else 1
            except ValueError:
                instance_count = 1
            candidates.append(
                SeriesCandidate(
                    study_instance_uid=_first_value(ds.get(TAG_STUDY_UID)),
                    series_instance_uid=series_uid,
                    modality=_first_value(ds.get(TAG_MODALITY)),
                    body_part_examined=_first_value(ds.get(TAG_BODY_PART)),
                    view_position=_first_value(ds.get(TAG_VIEW_POSITION)),
                    study_date=_first_value(ds.get(TAG_STUDY_DATE)),
                    instance_count=instance_count,
                )
            )
        return candidates

    def recall_instances(self, study_uid: str, series_uid: str) -> list[str]:
        """召回某序列的实例 UID 列表（按 InstanceNumber 排序）。

        主路径据此为每一侧选出唯一一帧；同一序列多帧时的选帧策略
        （正中位 / 最接近前片者）由后续任务补充。
        """
        url = f"/studies/{study_uid}/series/{series_uid}/instances"
        resp = self._transport.get(
            url,
            service="QIDO-RS",
            headers={"Accept": "application/dicom+json"},
            params={"includefield": ",".join(INCLUDE_FIELDS)},
        )
        if resp.status_code == 404:
            raise DicomwebNotFound(f"序列不存在（HTTP 404）：{series_uid}")
        if resp.status_code >= 400:
            raise DicomwebUnavailable(f"QIDO-RS 返回 HTTP {resp.status_code}")

        try:
            payload = resp.json()
        except ValueError as exc:
            raise DicomwebProtocolError("QIDO-RS 响应不是合法 JSON") from exc
        if not isinstance(payload, list):
            raise DicomwebProtocolError("QIDO-RS 实例响应应为对象数组")

        rows: list[tuple[int, str]] = []
        for obj in payload:
            ds = Dataset.from_json(obj)
            sop_uid = _first_value(ds.get(TAG_SOP_UID))
            if not sop_uid:
                raise DicomwebProtocolError("QIDO-RS 实例对象缺 SOPInstanceUID")
            raw_no = _first_value(ds.get(TAG_INSTANCE_NUMBER))
            try:
                number = int(raw_no) if raw_no else 0
            except ValueError:
                number = 0
            rows.append((number, sop_uid))
        rows.sort(key=lambda r: r[0])
        return [sop for _, sop in rows]


__all__ = [
    "QidoClient",
    "SeriesCandidate",
    "SeriesPage",
    "INCLUDE_FIELDS",
    "DEFAULT_PAGE_SIZE",
    "DEFAULT_MAX_PAGES",
    "MAX_PAGE_SIZE",
    "parse_study_date",
    "sort_series_by_study_date_desc",
]
