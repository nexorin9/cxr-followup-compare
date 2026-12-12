"""缩略图缓存：**只落缩略图**，原始 DICOM 帧永不写文件。

取帧回来的原始像素是唯一不可还原的敏感面（一张 12 位胸片原帧足以复原
可辨认影像）。因此本模块把落盘口径写死：

1. **写什么**：只有按统一窗渲染后、缩小到 ``max_side`` 以内的 uint8 PNG
   （缩略图）。文件名的摘要只取 SOPInstanceUID 与窗参数，**不含**患者
   标识、不含任何 DICOM 元数据，PNG 也不写文本块。
2. **不写什么**：原始 ``.dcm``、原始像素数组（``.npy``/``.npz``）、原始
   字节流一律不落盘。:func:`cache_thumbnail` 的入参已经是渲染后的 uint8
   矩阵——拿不到原始 ``Dataset``，就没有「顺手存一份原帧」的入口。
3. **怎么查**：:func:`audit_cache_dir` / :func:`assert_no_raw_frame` 可在任何
   时点核对缓存目录，发现原始帧或非缩略图文件即抛
   :class:`RawFrameLeakError`，而不是等到出问题再回溯。
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .wado import Frame, Window, render_with_window

#: 允许落在缓存目录里的扩展名——只有 PNG 缩略图
ALLOWED_SUFFIXES: tuple[str, ...] = (".png",)

#: 明令不得出现的扩展名（原始帧与原始像素数组）
FORBIDDEN_SUFFIXES: tuple[str, ...] = (
    ".dcm",
    ".dicom",
    ".ima",
    ".raw",
    ".npy",
    ".npz",
    ".json",
)

#: 默认缩略图最长边（像素）
DEFAULT_MAX_SIDE = 128

#: 缩略图文件名固定前缀。淘汰只认这个前缀——**白名单而非黑名单**：
#: 将来即便有人往缓存目录里放别的文件（例如临时导出），也不会被 LRU 顺手删掉。
THUMBNAIL_STEM_PREFIX = "thumb-"

#: 缩略图缓存的默认条数上限（配置项 ``THUMBNAIL_CACHE_MAX_ITEMS`` 的同名缺省）
DEFAULT_MAX_ITEMS = 200


class RawFrameLeakError(RuntimeError):
    """缓存目录里出现了原始帧/非缩略图文件。"""

    def __init__(self, offenders: list[str]):
        self.offenders = offenders
        super().__init__("缓存目录出现非缩略图文件（疑似原始帧落盘）：" + "、".join(offenders))


class CacheEvictionSafetyError(RuntimeError):
    """要求保护的文件落在缩略图缓存目录里——拒绝执行淘汰。

    这条不是防御性摆设：台账（SQLite ``db_path``）、审计留痕
    （``tool_call_log_dir``）一旦被误配到缓存目录内，「按条数淘汰」就会
    顺手删掉证据。与其事后追责，不如在动手前直接拒绝。
    """

    def __init__(self, offenders: list[str]):
        self.offenders = offenders
        super().__init__("受保护文件落在缩略图缓存目录内，拒绝淘汰：" + "、".join(offenders))


@dataclass(frozen=True)
class EvictionReport:
    """一次配额淘汰的可核对凭据。"""

    #: 本次被删掉的缩略图文件名（按淘汰顺序）
    evicted: tuple[str, ...]
    #: 淘汰后目录里剩下的缩略图条数
    kept: int
    #: 本次生效的条数上限
    limit: int
    #: 目录里非缩略图文件（一个都没删，只报出来）
    skipped_non_thumbnail: tuple[str, ...] = ()
    #: 本次显式声明保护的文件（已确认不在缓存目录内）
    protected: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "evicted": list(self.evicted),
            "kept": self.kept,
            "limit": self.limit,
            "skipped_non_thumbnail": list(self.skipped_non_thumbnail),
            "protected": list(self.protected),
        }


@dataclass(frozen=True)
class ThumbnailRecord:
    """一次缩略图落盘的可核对凭据。"""

    path: str
    width: int
    height: int
    source_sop_instance_uid: str
    cache_hit: bool
    window: dict[str, float]

    def as_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "width": self.width,
            "height": self.height,
            "source_sop_instance_uid": self.source_sop_instance_uid,
            "cache_hit": self.cache_hit,
            "window": self.window,
        }


def thumbnail_key(
    frame: Frame,
    window: Window,
    *,
    max_side: int = DEFAULT_MAX_SIDE,
) -> str:
    """由 SOPInstanceUID + 窗参数 + 目标尺寸派生确定性文件名（不含患者标识）。

    同一帧同一窗重复调用得到同一个键 → 重复请求直接命中缓存，不会因为
    「同一张片子被两个会话同时看」写出两份。窗参数进键是因为灰阶刻度变了
    缩略图就不再可比；混用会让人拿旧刻度的图去比新刻度的图。
    """
    raw = "|".join(
        [
            frame.sop_instance_uid,
            frame.series_instance_uid,
            f"{window.center:.2f}",
            f"{window.width:.2f}",
            str(int(max_side)),
        ]
    )
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]
    return f"thumb-{digest}"


def render_thumbnail(pixels_u8: np.ndarray, *, max_side: int = DEFAULT_MAX_SIDE) -> np.ndarray:
    """把已归一的 uint8 帧按最长边缩小（等比），供并排一屏展示。

    用面积平均（BOX）而不是最近邻：胸片纹理是低对比的，抽样会让「阴影」
    在缩小后凭空出现或消失，医生据此比较就没意义了。
    """
    if pixels_u8.ndim != 2:
        raise ValueError(f"缩略图只接受二维灰阶帧，实际形状 {pixels_u8.shape}")
    if max_side < 1:
        raise ValueError("max_side 必须 ≥ 1")
    rows, cols = pixels_u8.shape[:2]
    longest = max(rows, cols)
    if longest <= max_side:
        return np.ascontiguousarray(pixels_u8.astype(np.uint8))
    scale = max_side / float(longest)
    target = (max(1, int(round(cols * scale))), max(1, int(round(rows * scale))))
    image = Image.fromarray(pixels_u8.astype(np.uint8), mode="L")
    resized = image.resize(target, Image.Resampling.BOX)
    return np.asarray(resized, dtype=np.uint8)


def cache_thumbnail(
    frame: Frame,
    window: Window,
    cache_dir: str | os.PathLike[str],
    *,
    max_side: int = DEFAULT_MAX_SIDE,
    max_items: int = DEFAULT_MAX_ITEMS,
    protect: tuple[str | os.PathLike[str], ...] | list[str | os.PathLike[str]] = (),
) -> ThumbnailRecord:
    """按统一窗渲染 → 缩小 → 落 PNG 缩略图；命中缓存则不重复写。

    落盘前先写临时文件再改名，避免并发下留下半张缩略图被当成有效缓存。

    ``max_items`` 是缓存条数上限，超出部分按 mtime 淘汰；``protect`` 传台账
    （SQLite ``db_path``）与审计留痕（``tool_call_log_dir``）路径，淘汰前先确认
    它们不在缓存目录内——详见 :func:`enforce_thumbnail_quota`。
    """
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    stem = thumbnail_key(frame, window, max_side=max_side)
    target = root / f"{stem}.png"
    window_dict = window.as_dict()

    if target.exists():
        enforce_thumbnail_quota(root, max_items, protect=protect)
        thumb = render_thumbnail(render_with_window(frame, window), max_side=max_side)
        return ThumbnailRecord(
            path=str(target),
            width=int(thumb.shape[1]),
            height=int(thumb.shape[0]),
            source_sop_instance_uid=frame.sop_instance_uid,
            cache_hit=True,
            window=window_dict,
        )

    thumb = render_thumbnail(render_with_window(frame, window), max_side=max_side)
    tmp = root / f".{stem}.part"
    Image.fromarray(thumb, mode="L").save(tmp, format="PNG")
    os.replace(tmp, target)

    enforce_thumbnail_quota(root, max_items, protect=protect)
    assert_no_raw_frame(root)

    return ThumbnailRecord(
        path=str(target),
        width=int(thumb.shape[1]),
        height=int(thumb.shape[0]),
        source_sop_instance_uid=frame.sop_instance_uid,
        cache_hit=False,
        window=window_dict,
    )


def audit_cache_dir(cache_dir: str | os.PathLike[str]) -> list[str]:
    """返回缓存目录里**不该**存在的文件名（原始帧、原始像素、非缩略图）。

    连临时文件（``.*.part``）一并计入：进程被强杀时留下的半张缩略图同样
    不该被当成有效缓存，更不该一直躺在目录里。
    """
    root = Path(cache_dir)
    if not root.exists():
        return []
    offenders: list[str] = []
    for path in sorted(root.iterdir()):
        if not path.is_file():
            continue
        name = path.name
        if name.startswith("."):
            offenders.append(name)
            continue
        if path.suffix.lower() not in ALLOWED_SUFFIXES:
            offenders.append(name)
        elif path.suffix.lower() in FORBIDDEN_SUFFIXES:  # pragma: no cover - 防御性
            offenders.append(name)
    return offenders


def assert_no_raw_frame(cache_dir: str | os.PathLike[str]) -> None:
    """缓存目录只允许有缩略图；否则抛 :class:`RawFrameLeakError`。"""
    offenders = audit_cache_dir(cache_dir)
    if offenders:
        raise RawFrameLeakError(offenders)


def enforce_thumbnail_quota(
    cache_dir: str | os.PathLike[str],
    max_items: int = DEFAULT_MAX_ITEMS,
    *,
    protect: tuple[str | os.PathLike[str], ...] | list[str | os.PathLike[str]] = (),
) -> EvictionReport:
    """把缩略图缓存目录收敛到 ``max_items`` 条，超出的**按 mtime 从旧到新**淘汰。

    配额是**条数**不是字节数：缩略图尺寸已被 ``max_side`` 卡死，条数就能可靠
    推出占用上限，因此条数是最容易核对、也最容易在运维面板上解释的口径。

    淘汰是白名单式的，只删 ``thumb-*.png``：

    - 别的文件（临时导出、人工放的对照图）一律不删，只在
      :attr:`EvictionReport.skipped_non_thumbnail` 里报出来；
    - ``protect`` 里显式声明的台账/审计文件**必须**在缓存目录外，一旦发现落在
      目录内就抛 :class:`CacheEvictionSafetyError` 而不是照删——缩略图是可再生的
      缓存，审计留痕不是，两者被同一条淘汰规则对待就是事故。

    ``max_items < 1`` 视为「不启用配额」，原样返回、不删任何东西。
    """
    root = Path(cache_dir)
    protected: list[str] = []
    for raw in protect:
        resolved = Path(raw).resolve()
        protected.append(resolved.name)
        if root.exists() and _is_inside(resolved, root.resolve()):
            raise CacheEvictionSafetyError([resolved.name])

    if not root.exists():
        return EvictionReport(evicted=(), kept=0, limit=int(max_items), protected=tuple(protected))
    if max_items < 1:
        files = _thumbnail_files(root)
        return EvictionReport(
            evicted=(),
            kept=len(files),
            limit=int(max_items),
            skipped_non_thumbnail=_non_thumbnail_names(root),
            protected=tuple(protected),
        )

    files = _thumbnail_files(root)
    ordered = sorted(files, key=lambda p: (p.stat().st_mtime, p.name))
    overflow = max(0, len(ordered) - max_items)
    evicted: list[str] = []
    for path in ordered[:overflow]:
        path.unlink(missing_ok=True)
        evicted.append(path.name)

    return EvictionReport(
        evicted=tuple(evicted),
        kept=len(ordered) - len(evicted),
        limit=int(max_items),
        skipped_non_thumbnail=_non_thumbnail_names(root),
        protected=tuple(protected),
    )


def mark_thumbnail_used(path: str | os.PathLike[str]) -> bool:
    """把缩略图的 mtime 推到当下，表示「这一张刚被看过」。

    LRU 认的是 mtime，而 mtime 默认只在写入时更新：一张被反复查看的旧片子和
    一张从没被看过的旧片子，按写入时间排下来会把前者先淘汰掉。复用队列命中
    缓存时调一次这里，热点缩略图就能活到没人再看为止。文件已不存在时返回
    ``False``，不抛——读缓存失败本来就该退回重渲染，而不是打断主路径。
    """
    target = Path(path)
    try:
        os.utime(target, None)
    except (FileNotFoundError, NotADirectoryError, PermissionError):
        return False
    return True


def _thumbnail_files(root: Path) -> list[Path]:
    """目录里**可淘汰**的文件：只认 ``thumb-*.png``。"""
    return [
        path
        for path in root.iterdir()
        if path.is_file()
        and path.name.startswith(THUMBNAIL_STEM_PREFIX)
        and path.suffix.lower() in ALLOWED_SUFFIXES
    ]


def _non_thumbnail_names(root: Path) -> tuple[str, ...]:
    """目录里不是缩略图的文件名（只报不删）。"""
    names = []
    for path in sorted(root.iterdir()):
        if not path.is_file():
            continue
        if path.name.startswith(THUMBNAIL_STEM_PREFIX) and path.suffix.lower() in ALLOWED_SUFFIXES:
            continue
        names.append(path.name)
    return tuple(names)


def _is_inside(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
    except ValueError:
        return False
    return True


def _enforce_quota(root: Path, max_items: int) -> EvictionReport:
    return enforce_thumbnail_quota(root, max_items)


__all__ = [
    "ALLOWED_SUFFIXES",
    "FORBIDDEN_SUFFIXES",
    "DEFAULT_MAX_ITEMS",
    "DEFAULT_MAX_SIDE",
    "THUMBNAIL_STEM_PREFIX",
    "CacheEvictionSafetyError",
    "EvictionReport",
    "RawFrameLeakError",
    "ThumbnailRecord",
    "audit_cache_dir",
    "assert_no_raw_frame",
    "cache_thumbnail",
    "enforce_thumbnail_quota",
    "mark_thumbnail_used",
    "render_thumbnail",
    "thumbnail_key",
]