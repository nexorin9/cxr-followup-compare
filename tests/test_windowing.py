"""M4 取帧与统一窗归一：灰阶可比性 + 原始帧不落盘。

覆盖本任务两条硬约束：

1. **同窗参数两帧归一后均值与方差差 < 1%**——两帧都经真实 HTTP 取回
   （WADO-RS 替身），走「LUT → 统一窗 → 渲染」的完整路径，而不是直接
   构造 :class:`Frame` 绕过取帧。
2. **进程内不生成原始 .dcm**——跑一次完整主路径，遍历工作目录核对：唯一
   落盘的图像产物是按统一窗缩小后的 PNG 缩略图。

像素相同的合成底图（``tools/make_sample_dicom.py``）只作测试数据层，
产品代码里不出现任何样例生成逻辑。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pydicom
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = PROJECT_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from make_sample_dicom import ACCESSION_NOW, ACCESSION_PRIOR, _base_pixels, _write  # noqa: E402

from cxrc.compare.delta import STATUS_PENDING_CONFIRMATION  # noqa: E402
from cxrc.config import load_config  # noqa: E402
from cxrc.dicomweb.thumbs import (  # noqa: E402
    ALLOWED_SUFFIXES,
    RawFrameLeakError,
    assert_no_raw_frame,
    audit_cache_dir,
    cache_thumbnail,
    render_thumbnail,
    thumbnail_key,
)
from cxrc.dicomweb.wado import Frame, Window, WadoClient, render_with_window, unify_window  # noqa: E402
from cxrc.mainpath import run_mainpath  # noqa: E402
from cxrc.matching.identity import EntityHandle  # noqa: E402

from dicomweb_stub import STUB_TOKEN, DicomwebStub  # noqa: E402

EMPI = "DEMO-EMPI-0001"
TOLERANCE = 0.01  # 1%
RAW_SUFFIXES = (".dcm", ".dicom", ".ima", ".raw", ".npy", ".npz")


def _rel_diff(left: float, right: float) -> float:
    """相对差；两值同为 0 时返回 0（除零兜底，否则断言会退化成恒真）。"""
    return abs(left - right) / max(abs(left), abs(right), 1e-9)


def _stats(img: np.ndarray) -> tuple[float, float]:
    arr = img.astype(np.float64)
    return float(arr.mean()), float(arr.var())


def _make_samples(samples_dir: Path, *, window_now, window_prior, pixels=None) -> tuple[dict, dict]:
    """写两份**像素内容相同**的合成实例，窗参数可分别指定；返回两侧标识。"""
    samples_dir.mkdir(parents=True, exist_ok=True)
    base = _base_pixels() if pixels is None else pixels
    out: list[dict[str, str]] = []
    for name, tag, window, study_date, accession in (
        ("now", 4, window_now, "20260920", ACCESSION_NOW),
        ("prior", 5, window_prior, "20260919", ACCESSION_PRIOR),
    ):
        # UI 只允许数字与点：用序号区分两侧，避免造出非法 UID
        study = f"1.2.826.0.1.3680043.10.999.1.{tag}"
        series = f"1.2.826.0.1.3680043.10.999.2.{tag}"
        sop = f"1.2.826.0.1.3680043.10.999.3.{tag}"
        _write(
            samples_dir / f"frame_{name}.dcm",
            study_uid=study,
            series_uid=series,
            sop_uid=sop,
            study_date=study_date,
            view_position="PA",
            accession=accession,
            pixels=base,
            window_center=window[0],
            window_width=window[1],
        )
        out.append({"study": study, "series": series, "sop": sop})
    return out[0], out[1]


def _retrieve(base_url: str, identity: dict[str, str]) -> Frame:
    with WadoClient(base_url, STUB_TOKEN) as wado:
        return wado.retrieve_instance(identity["study"], identity["series"], identity["sop"])


def _fetch_pair(samples_dir: Path, *, window_now, window_prior, pixels=None):
    now_id, prior_id = _make_samples(
        samples_dir, window_now=window_now, window_prior=window_prior, pixels=pixels
    )
    with DicomwebStub(samples_dir=samples_dir) as stub:
        frame_now = _retrieve(stub.base_url, now_id)
        frame_prior = _retrieve(stub.base_url, prior_id)
    return frame_now, frame_prior, now_id, prior_id


def test_same_window_params_normalize_within_1_percent(tmp_path):
    """同窗参数两帧：归一后灰阶均值与方差差均 < 1%（本任务的验收断言）。"""
    frame_now, frame_prior, _, _ = _fetch_pair(
        tmp_path / "samples", window_now=(1200, 2000), window_prior=(1200, 2000)
    )
    assert frame_now.window == frame_prior.window, "两侧声明的窗参数应相同"

    window = unify_window(frame_now, frame_prior)
    assert (window.center, window.width) == pytest.approx((1200.0, 2000.0), abs=0.01)

    mean_now, var_now = _stats(render_with_window(frame_now, window))
    mean_prior, var_prior = _stats(render_with_window(frame_prior, window))

    assert _rel_diff(mean_now, mean_prior) < TOLERANCE, f"均值差 {_rel_diff(mean_now, mean_prior):.4%} ≥ 1%"
    assert _rel_diff(var_now, var_prior) < TOLERANCE, f"方差差 {_rel_diff(var_now, var_prior):.4%} ≥ 1%"
    # 灰阶落在 uint8 全量程内，两侧不靠拉伸互相迁就
    for img in (render_with_window(frame_now, window), render_with_window(frame_prior, window)):
        assert img.dtype == np.uint8 and img.shape == (64, 64)


def test_different_window_params_share_common_range(tmp_path):
    """声明窗不同时统一窗取公共可比区间；各用各的窗则统计量必然漂（反证）。"""
    frame_now, frame_prior, _, _ = _fetch_pair(
        tmp_path / "samples", window_now=(1200, 2000), window_prior=(1600, 2500)
    )
    assert frame_now.window.center != frame_prior.window.center

    window = unify_window(frame_now, frame_prior)
    # 中心取两侧均值、窗宽取较小者（判据与渲染同源，见 unify_window_params）
    assert window.center == pytest.approx((1200.0 + 1600.0) / 2, abs=0.01)
    assert window.width == pytest.approx(2000.0, abs=0.01)

    mean_now, var_now = _stats(render_with_window(frame_now, window))
    mean_prior, var_prior = _stats(render_with_window(frame_prior, window))
    assert _rel_diff(mean_now, mean_prior) < TOLERANCE
    assert _rel_diff(var_now, var_prior) < TOLERANCE

    naive_now, naive_prior = (
        _stats(render_with_window(frame_now, frame_now.window)),
        _stats(render_with_window(frame_prior, frame_prior.window)),
    )
    naive_drift = max(_rel_diff(naive_now[0], naive_prior[0]), _rel_diff(naive_now[1], naive_prior[1]))
    assert naive_drift >= TOLERANCE, f"各用各窗本就不可比（漂移 {naive_drift:.2%}），否则本例测不出归一"


def test_rescale_slope_intercept_applied_on_retrieve(tmp_path):
    """RescaleSlope / RescaleIntercept 在取帧时生效，窗参数仍按声明读取。"""
    slope, intercept = 2.0, -100.0
    samples = tmp_path / "samples"
    frame_now, frame_prior, now_id, prior_id = _fetch_pair(
        samples, window_now=(1200, 2000), window_prior=(1200, 2000)
    )
    assert frame_prior.window == frame_now.window

    # 取回一次后改写模态 LUT 系数再取一次：像素应整体平移缩放，窗参数不变
    for side in ("now", "prior"):
        path = samples / f"frame_{side}.dcm"
        ds = pydicom.dcmread(str(path))
        ds.RescaleSlope = str(int(slope))
        ds.RescaleIntercept = str(int(intercept))
        ds.save_as(str(path), enforce_file_format=True)

    with DicomwebStub(samples_dir=samples) as stub:
        scaled_now = _retrieve(stub.base_url, now_id)
        scaled_prior = _retrieve(stub.base_url, prior_id)

    expected = frame_now.pixels.astype(np.float32) * slope + intercept
    assert np.allclose(scaled_now.pixels, expected, atol=1e-3)
    assert np.allclose(scaled_prior.pixels, expected, atol=1e-3)
    # 变换确实作用在像素上，窗参数读的是声明值而非被 LUT 带偏
    assert not np.allclose(scaled_now.pixels, frame_now.pixels, atol=1.0)
    assert scaled_now.window == frame_now.window


def test_mainpath_leaves_only_thumbnails_on_disk(tmp_path, full_env):
    """完整主路径跑完后：工作目录无原始帧，缓存目录只有 PNG 缩略图。"""
    samples = tmp_path / "samples"
    now_id, prior_id = _make_samples(
        samples, window_now=(1200, 2000), window_prior=(1200, 2000)
    )
    workdir = tmp_path / "work"
    workdir.mkdir()
    cache_dir = workdir / "thumbnails"

    with DicomwebStub(samples_dir=samples) as stub:
        env = dict(full_env)
        env.update(
            {
                "PACS_DICOMWEB_BASE_URL": stub.base_url,
                "PACS_DICOMWEB_AUTH_TOKEN": STUB_TOKEN,
                "DB_PATH": str(workdir / "cxrc.db"),
            }
        )
        result = run_mainpath(
            config=load_config(env),
            handle=EntityHandle(EMPI),
            prior_handle=EntityHandle(EMPI),
            accession_no=ACCESSION_NOW,
            now_study_uid=now_id["study"],
            prior_study_uid=prior_id["study"],
            created_at="2026-10-13T09:00:00+08:00",
            thumbnail_cache_dir=str(cache_dir),
        )

    assert result.item.status == STATUS_PENDING_CONFIRMATION
    assert len(result.thumbnails) == 2
    assert all(record.cache_hit is False for record in result.thumbnails)

    files = sorted(p for p in cache_dir.iterdir() if p.is_file())
    assert files, "缩略图缓存目录不应为空"
    assert all(p.suffix in ALLOWED_SUFFIXES for p in files)
    assert audit_cache_dir(cache_dir) == []
    assert_no_raw_frame(cache_dir)

    # 落盘的确实是缩小后的灰阶 PNG，不是改名后的原帧
    for record in result.thumbnails:
        with Image.open(record.path) as img:
            assert img.format == "PNG"
            assert img.size == (record.width, record.height)
            assert max(record.width, record.height) <= 128
        assert record.window == {"center": 1200.0, "width": 2000.0}

    # 整棵工作目录里除输入样例外不得有原始帧或原始像素数组
    leaked = sorted(
        p.relative_to(workdir).as_posix()
        for p in workdir.rglob("*")
        if p.is_file() and p.suffix.lower() in RAW_SUFFIXES
    )
    assert leaked == [], f"进程内生成了原始帧文件：{leaked}"


def test_mainpath_without_cache_writes_no_image_at_all(tmp_path, full_env):
    """不启用缩略图缓存时整棵工作目录不含任何图像文件（原始帧仍不落盘）。"""
    samples = tmp_path / "samples"
    now_id, prior_id = _make_samples(samples, window_now=(1200, 2000), window_prior=(1200, 2000))
    workdir = tmp_path / "work"
    workdir.mkdir()

    with DicomwebStub(samples_dir=samples) as stub:
        env = dict(full_env)
        env.update(
            {
                "PACS_DICOMWEB_BASE_URL": stub.base_url,
                "PACS_DICOMWEB_AUTH_TOKEN": STUB_TOKEN,
                "DB_PATH": str(workdir / "cxrc.db"),
            }
        )
        result = run_mainpath(
            config=load_config(env),
            handle=EntityHandle(EMPI),
            prior_handle=EntityHandle(EMPI),
            accession_no=ACCESSION_NOW,
            now_study_uid=now_id["study"],
            prior_study_uid=prior_id["study"],
            created_at="2026-10-13T09:00:00+08:00",
        )

    assert result.thumbnails == ()
    # SQLite 的 -wal/-shm 属正常副作用，其余一律不应出现
    written = sorted(
        p.name for p in workdir.rglob("*") if p.is_file() and not p.name.endswith(("-wal", "-shm"))
    )
    assert written == ["cxrc.db"], f"不该有图像产物，实际 {written}"


def _frame(tag: str) -> Frame:
    return Frame(
        study_instance_uid=f"1.2.3.4.{tag}",
        series_instance_uid=f"1.2.3.5.{tag}",
        sop_instance_uid=f"1.2.3.6.{tag}",
        view_position="PA",
        window=Window(center=1200.0, width=2000.0),
        pixels=_base_pixels(),
    )


def test_cache_hit_and_window_scoped_key(tmp_path):
    """同帧同窗只写一份；窗参数进键，换窗另存（灰阶刻度不同不可混用）。"""
    frame = _frame("hit")
    cache_dir = tmp_path / "thumbs"

    first = cache_thumbnail(frame, frame.window, cache_dir)
    second = cache_thumbnail(frame, frame.window, cache_dir)
    assert (first.cache_hit, second.cache_hit) == (False, True)
    assert first.path == second.path

    other_window = Window(center=1400.0, width=1600.0)
    third = cache_thumbnail(frame, other_window, cache_dir)
    assert third.cache_hit is False
    assert thumbnail_key(frame, other_window) != thumbnail_key(frame, frame.window)
    assert len(list(cache_dir.iterdir())) == 2
    assert audit_cache_dir(cache_dir) == []


def test_cache_quota_evicts_oldest(tmp_path):
    """超过配额时按最旧淘汰，缓存目录不会无界增长。"""
    cache_dir = tmp_path / "thumbs"
    frames = [_frame(f"q{i}") for i in range(4)]
    for frame in frames:
        cache_thumbnail(frame, frame.window, cache_dir, max_items=10)
    for stamp, frame in enumerate(frames, start=1):  # 显式拉开 mtime，淘汰顺序确定
        path = Path(cache_dir, thumbnail_key(frame, frame.window) + ".png")
        os.utime(path, (stamp, stamp))

    cache_thumbnail(frames[0], frames[0].window, cache_dir, max_items=2)

    kept = sorted(p.name for p in cache_dir.iterdir())
    assert kept == sorted(
        [
            thumbnail_key(frames[2], frames[2].window) + ".png",
            thumbnail_key(frames[3], frames[3].window) + ".png",
        ]
    ), f"配额 2 时应只剩最新两张，实际 {kept}"
    assert audit_cache_dir(cache_dir) == []


def test_audit_flags_raw_frame_and_temp_files(tmp_path):
    """原始帧或残留临时文件进缓存目录必须报错，而不是安静放行。"""
    cache_dir = tmp_path / "thumbs"
    cache_dir.mkdir()
    (cache_dir / "frame.dcm").write_bytes(b"\x00" * 8)
    (cache_dir / ".thumb-abc.part").write_bytes(b"\x00" * 4)
    assert audit_cache_dir(cache_dir) == [".thumb-abc.part", "frame.dcm"]
    with pytest.raises(RawFrameLeakError) as excinfo:
        assert_no_raw_frame(cache_dir)
    assert "frame.dcm" in str(excinfo.value)


def test_render_thumbnail_shape_rules():
    """缩略图只收二维灰阶：缩放按最长边等比，面积平均避免低对比纹理走样。"""
    with pytest.raises(ValueError):
        render_thumbnail(np.zeros((4, 4, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        render_thumbnail(np.zeros((4, 4), dtype=np.uint8), max_side=0)

    assert render_thumbnail(np.full((64, 32), 200, dtype=np.uint8), max_side=16).shape == (16, 8)
    already_small = np.full((16, 16), 7, dtype=np.uint8)
    assert render_thumbnail(already_small, max_side=128).shape == (16, 16)