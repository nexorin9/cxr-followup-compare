"""WADO-RS 实例取帧 + 窗宽窗位归一（读）。

主路径第三步：把配对好的两次检查各取一帧，按**统一**窗宽窗位归一，
使双帧并排在同一灰阶刻度上可看、可算。

窗口化算法沿用参考实现（`medrax/tools/dicom.py::_apply_windowing`：
先按 center ± width/2 截断，再线性映射到 0–255）。本模块按产品需要
改为浮点连续上下界（不做整除），并允许两帧共用同一「统一窗」。
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from pydicom.dataelem import DataElement
from pydicom.datadict import tag_for_keyword
from pydicom.multival import MultiValue

from ..matching.view_display import unify_window_params
from .client import DicomwebEndpoint, DicomwebTransport
from .errors import DicomwebProtocolError

TAG_STUDY_UID = tag_for_keyword("StudyInstanceUID")
TAG_SERIES_UID = tag_for_keyword("SeriesInstanceUID")
TAG_SOP_UID = tag_for_keyword("SOPInstanceUID")
TAG_VIEW_POSITION = tag_for_keyword("ViewPosition")
TAG_WINDOW_CENTER = tag_for_keyword("WindowCenter")
TAG_WINDOW_WIDTH = tag_for_keyword("WindowWidth")
TAG_RESCALE_SLOPE = tag_for_keyword("RescaleSlope")
TAG_RESCALE_INTERCEPT = tag_for_keyword("RescaleIntercept")


@dataclass(frozen=True)
class Window:
    """统一窗：两帧共用同一 center / width。"""

    center: float
    width: float

    def as_dict(self) -> dict[str, float]:
        return {"center": round(self.center, 2), "width": round(self.width, 2)}


@dataclass(frozen=True)
class Frame:
    """取回并做过模态 LUT 变换的单帧。原始像素只在内存中，不落盘。"""

    study_instance_uid: str
    series_instance_uid: str
    sop_instance_uid: str
    view_position: str
    window: Window
    pixels: np.ndarray  # (rows, cols) float32，模态 LUT 之后、窗口化之前

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.pixels.shape[0]), int(self.pixels.shape[1])


def _first_number(value: object, default: float = 0.0) -> float:
    """窗宽窗位 / LUT 系数可能是单值也可能多值（MultiValue），取第一个。

    入参既可能是裸值，也可能是 pydicom 3 的 ``DataElement``（``Dataset.get``
    对某些元素返回的是元素本身）——不拆包就会把元素 repr 当数字解析，静默
    退回「按本帧像素范围兜底」，让统一窗悄悄偏离设备声明的显示条件。
    """
    if value is None:
        return default
    if isinstance(value, DataElement):
        value = value.value
    if value is None:
        return default
    if isinstance(value, MultiValue) or isinstance(value, (list, tuple)):
        seq = list(value)
        if not seq:
            return default
        value = seq[0]
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return default


def _element_text(ds, tag: str) -> str:
    """取单值文本元素的真实值（缺失返回空串）。

    ``Dataset.get(tag)`` 返回 ``DataElement``，直接 ``str()`` 会拿到元素的
    repr 文本而不是 UID——多值元素取首值，与 :func:`read_window` 同一口径。
    """
    element = ds.get(tag)
    if element is None:
        return ""
    value = getattr(element, "value", element)
    if isinstance(value, MultiValue):
        return "" if len(value) == 0 else str(value[0])
    return "" if value is None else str(value)


def read_window(ds) -> Window:
    """读窗宽窗位；缺失或非法时回退到「本帧全量程」，不抛错。"""
    arr = ds.pixel_array.astype(np.float32)
    lo_fallback = float(arr.min())
    hi_fallback = float(arr.max())
    center = _first_number(ds.get(TAG_WINDOW_CENTER), default=float("nan"))
    width = _first_number(ds.get(TAG_WINDOW_WIDTH), default=float("nan"))
    if np.isnan(center) or np.isnan(width) or width <= 1:
        center = (lo_fallback + hi_fallback) / 2.0
        width = max(hi_fallback - lo_fallback, 1.0)
    return Window(center=center, width=width)


def rescale_to_hounsfield(pixels: np.ndarray, ds) -> np.ndarray:
    """按 RescaleSlope / RescaleIntercept 做模态 LUT 变换（CR/DX 多为恒等）。"""
    slope = _first_number(ds.get(TAG_RESCALE_SLOPE), default=1.0) or 1.0
    intercept = _first_number(ds.get(TAG_RESCALE_INTERCEPT), default=0.0)
    return pixels.astype(np.float32) * slope + intercept


def apply_windowing(img: np.ndarray, window: Window) -> np.ndarray:
    """截断到 [center-width/2, center+width/2] 后线性映射到 uint8 灰阶。"""
    lo = window.center - window.width / 2.0
    hi = window.center + window.width / 2.0
    clipped = np.clip(img.astype(np.float32), lo, hi)
    scaled = (clipped - lo) / max(window.width, 1.0) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8)


def unify_window(frame_now: Frame, frame_prior: Frame) -> Window:
    """由两帧各自的窗参数求统一窗：中心取均值、窗宽取较小者。

    取较小窗宽是为保证两帧都不丢灰阶。规则本体在
    :func:`cxrc.matching.view_display.unify_window_params`（第⑤层判据
    「显示条件」用的就是它），这里只做一次转调——**判据与渲染不允许
    各算各的**，否则会出现「系统判可比、医生看到的却是两套灰阶」。
    """
    selected = unify_window_params(
        prior_center=frame_prior.window.center,
        prior_width=frame_prior.window.width,
        now_center=frame_now.window.center,
        now_width=frame_now.window.width,
    )
    return Window(center=selected.center, width=selected.width)


def render_with_window(frame: Frame, window: Window) -> np.ndarray:
    """把一帧渲染到给定统一窗下（uint8）。"""
    return apply_windowing(frame.pixels, window)


class WadoClient:
    """WADO-RS 实例取帧客户端。

    与 :class:`~cxrc.dicomweb.qido.QidoClient` 共用
    :class:`~cxrc.dicomweb.client.DicomwebTransport`：凭据位、超时、
    5xx 有界退避重试、401·403 不重试、日志脱敏都只在传输层实现一次。
    本类只负责「取回字节流 → 解析数据集 → LUT + 窗参数」。
    """

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        timeout: float = 20.0,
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
        """共用传输层（与 QIDO-RS 同一实例时连接池也复用）。"""
        return self._transport

    def close(self) -> None:
        self._transport.close()

    def __enter__(self) -> "WadoClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def retrieve_instance(self, study_uid: str, series_uid: str, sop_uid: str) -> Frame:
        """取回单实例并完成 LUT + 窗参数提取。"""
        url = f"/studies/{study_uid}/series/{series_uid}/instances/{sop_uid}"
        # 404 = 实例不存在（业务语义）；其余非 2xx 由传输层先行分类抛出
        ds = self._transport.get_dicom_instance(url, service="WADO-RS")

        try:
            raw = ds.pixel_array
            window = read_window(ds)
        except Exception as exc:  # pydicom 抛的异常类型较杂，统一归为协议错误
            raise DicomwebProtocolError("WADO-RS 响应不是可解析的 DICOM 实例") from exc

        view = ds.get(TAG_VIEW_POSITION)
        view_position = str(list(view)[0]) if view is not None else ""
        # ds.get(tag) 返回的是 DataElement，str() 会得到 "(0008,0018) SOP
        # Instance UID  UI: 1.2.3…" 这种 repr——必须取 .value，否则下游按
        # UID 比对/写回时全对不上。
        return Frame(
            study_instance_uid=_element_text(ds, TAG_STUDY_UID),
            series_instance_uid=_element_text(ds, TAG_SERIES_UID),
            sop_instance_uid=_element_text(ds, TAG_SOP_UID),
            view_position=view_position,
            window=window,
            pixels=rescale_to_hounsfield(raw, ds),
        )


__all__ = [
    "Window",
    "Frame",
    "WadoClient",
    "apply_windowing",
    "read_window",
    "rescale_to_hounsfield",
    "unify_window",
    "render_with_window",
]