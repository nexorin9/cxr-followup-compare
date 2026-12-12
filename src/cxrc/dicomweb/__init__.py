"""DICOMweb 读侧：QIDO-RS 召回 / WADO-RS 取帧。

STOW-RS 写回在 `.stow` 子模块里，**刻意不在此再导出**：`compare.delta` 需要
`dicomweb.wado.Window`，若本文件再导入 `.stow`（它按条目状态引用
`compare.delta`），三者会构成 `compare.delta → dicomweb.wado → dicomweb →
stow → compare.delta` 的循环。调用方按路径导入即可：
`from cxrc.dicomweb.stow import StowClient`。
"""

from __future__ import annotations

from .client import (
    READ_SIDE_FIELDS,
    DicomwebClient,
    DicomwebEndpoint,
    DicomwebTransport,
    InstanceReadFields,
    map_read_side_fields,
)
from .qido import QidoClient, SeriesCandidate
from .thumbs import (
    DEFAULT_MAX_ITEMS,
    THUMBNAIL_STEM_PREFIX,
    CacheEvictionSafetyError,
    EvictionReport,
    RawFrameLeakError,
    ThumbnailRecord,
    assert_no_raw_frame,
    audit_cache_dir,
    cache_thumbnail,
    enforce_thumbnail_quota,
    mark_thumbnail_used,
    thumbnail_key,
)
from .wado import Frame, WadoClient, Window, apply_windowing, render_with_window, unify_window

__all__ = [
    "QidoClient",
    "SeriesCandidate",
    "WadoClient",
    "Frame",
    "Window",
    "apply_windowing",
    "render_with_window",
    "unify_window",
    "ThumbnailRecord",
    "RawFrameLeakError",
    "CacheEvictionSafetyError",
    "EvictionReport",
    "DEFAULT_MAX_ITEMS",
    "THUMBNAIL_STEM_PREFIX",
    "cache_thumbnail",
    "enforce_thumbnail_quota",
    "mark_thumbnail_used",
    "thumbnail_key",
    "audit_cache_dir",
    "assert_no_raw_frame",
    "DicomwebClient",
    "DicomwebEndpoint",
    "DicomwebTransport",
    "InstanceReadFields",
    "READ_SIDE_FIELDS",
    "map_read_side_fields",
]
