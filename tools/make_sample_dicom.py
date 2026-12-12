"""生成脱敏胸片 DICOM 样例集（仅测试数据层）。

用途：本地起一个 DICOMweb 协议替身（QIDO-RS / WADO-RS），跑通
「召回 → 配对 → 取帧 → 差异条目落库」的最窄端到端主路径。

样例全部为合成像素，不含任何真实患者数据：
- PatientID 使用 DEMO- 前缀，只在内存中用于四键绑定，不落库、不进日志。
- 同一 EMPI 下含 2 次检查（本次 / 历史），且本次检查额外含一个 AP 序列，
  用于验证「交叉体位不默认配对」时主路径仍能选出唯一可比序列。

用法：python tools/make_sample_dicom.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"

SC_IMAGE_STORAGE = "1.2.840.10008.5.1.4.1.1.7"
IMPL_CLASS_UID = "1.2.826.0.1.3680043.10.1000.1"

DEMO_EMPI = "DEMO-EMPI-0001"
ACCESSION_PRIOR = "DEMO-ACC-PRIOR"
ACCESSION_NOW = "DEMO-ACC-NOW"

ROWS = 64
COLS = 64


def _base_pixels() -> np.ndarray:
    """基础胸片底图：中间亮（纵隔/脊柱区）两侧偏暗（肺野）的合成灰阶。"""
    y, x = np.mgrid[0:ROWS, 0:COLS].astype(np.float32)
    cx, cy = (COLS - 1) / 2.0, (ROWS - 1) / 2.0
    radial = np.sqrt(((x - cx) / (COLS / 2.0)) ** 2 + ((y - cy) / (ROWS / 2.0)) ** 2)
    img = 300.0 + 900.0 * np.exp(-(radial ** 2) / 0.35)
    img[:, COLS // 2 - 3:COLS // 2 + 3] += 700.0  # 纵隔条
    return img


def _with_lesion(base: np.ndarray, row: int, col: int, radius: int, gain: float) -> np.ndarray:
    """在肺野加一处高密度影，制造两次检查之间可测的像素差异。"""
    out = base.copy()
    y, x = np.mgrid[0:ROWS, 0:COLS].astype(np.float32)
    mask = ((x - col) ** 2 + (y - row) ** 2) <= radius ** 2
    out[mask] += gain
    return out


def _write(
    path: Path,
    *,
    study_uid: str,
    series_uid: str,
    sop_uid: str,
    study_date: str,
    view_position: str,
    accession: str,
    pixels: np.ndarray,
    instance_number: int = 1,
    window_center: int = 1200,
    window_width: int = 2000,
    pixel_spacing: tuple[str, str] = ("0.35", "0.35"),
    image_position: tuple[str, str, str] = ("-250.0", "-250.0", "0.0"),
) -> None:
    meta = FileMetaDataset()
    meta.FileMetaInformationVersion = b"\x00\x01"
    meta.MediaStorageSOPClassUID = SC_IMAGE_STORAGE
    meta.MediaStorageSOPInstanceUID = sop_uid
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = IMPL_CLASS_UID

    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = False

    # 患者与检查标识（脱敏占位；PatientID 只用于内存中四键绑定）
    ds.PatientName = "SAMPLE^DEIDENTIFIED"
    ds.PatientID = DEMO_EMPI
    ds.PatientSex = "O"

    # 检查 / 序列 / 实例标识
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.SOPInstanceUID = sop_uid
    ds.SOPClassUID = SC_IMAGE_STORAGE
    ds.StudyDate = study_date
    ds.StudyID = "1"
    ds.AccessionNumber = accession
    ds.SeriesNumber = 1
    ds.InstanceNumber = instance_number

    # 读侧最小字段集（spec.md 列出的 15 个字段）
    ds.Modality = "DX"
    ds.BodyPartExamined = "CHEST"
    ds.ViewPosition = view_position
    ds.ImagePositionPatient = list(image_position)
    ds.PixelSpacing = list(pixel_spacing)
    ds.Rows = ROWS
    ds.Columns = COLS
    ds.WindowCenter = window_center
    ds.WindowWidth = window_width
    ds.RescaleSlope = "1"
    ds.RescaleIntercept = "0"

    # 像素属性
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0

    arr = np.clip(pixels, 0, 65535).astype(np.uint16)
    ds.PixelData = arr.tobytes()

    ds.save_as(str(path), enforce_file_format=True)


def build_samples(samples_dir: Path = SAMPLES_DIR) -> list[Path]:
    """生成 3 个样例实例：历史 PA、本次 PA、本次 AP（刻意不可比）。"""
    samples_dir.mkdir(parents=True, exist_ok=True)
    base = _base_pixels()

    study_prior = generate_uid(prefix="1.2.826.0.1.3680043.10.999.1.")
    study_now = generate_uid(prefix="1.2.826.0.1.3680043.10.999.1.")
    series_prior = generate_uid(prefix="1.2.826.0.1.3680043.10.999.2.")
    series_now_pa = generate_uid(prefix="1.2.826.0.1.3680043.10.999.2.")
    series_now_ap = generate_uid(prefix="1.2.826.0.1.3680043.10.999.2.")

    written: list[Path] = []

    # 历史片（PA）：无高密度影
    p = samples_dir / "sample_prior_pa.dcm"
    _write(
        p,
        study_uid=study_prior,
        series_uid=series_prior,
        sop_uid=generate_uid(prefix="1.2.826.0.1.3680043.10.999.3."),
        study_date="20260120",
        view_position="PA",
        accession=ACCESSION_PRIOR,
        pixels=base,
    )
    written.append(p)

    # 本次片（PA）：右肺野加一处高密度影，制造可比差异
    p = samples_dir / "sample_now_pa.dcm"
    _write(
        p,
        study_uid=study_now,
        series_uid=series_now_pa,
        sop_uid=generate_uid(prefix="1.2.826.0.1.3680043.10.999.3."),
        study_date="20260920",
        view_position="PA",
        accession=ACCESSION_NOW,
        pixels=_with_lesion(base, row=34, col=18, radius=7, gain=520.0),
    )
    written.append(p)

    # 本次片（AP）：体位交叉，主路径不得选它配对
    p = samples_dir / "sample_now_ap.dcm"
    _write(
        p,
        study_uid=study_now,
        series_uid=series_now_ap,
        sop_uid=generate_uid(prefix="1.2.826.0.1.3680043.10.999.3."),
        study_date="20260920",
        view_position="AP",
        accession=ACCESSION_NOW,
        pixels=_with_lesion(base, row=30, col=44, radius=6, gain=430.0),
        image_position=("-250.0", "250.0", "0.0"),
    )
    written.append(p)

    return written


if __name__ == "__main__":
    for f in build_samples():
        print("generated:", f.relative_to(SAMPLES_DIR.parents[1]))