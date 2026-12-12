"""pytest 公共夹具：把 src/ 加入导入路径，并提供全量环境变量基线。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


#: 一份齐全的环境变量基线（测试内可复制后局部删改，模拟缺变量场景）
FULL_ENV: dict[str, str] = {
    "PACS_DICOMWEB_BASE_URL": "https://pacs.example.internal/dicomweb",
    "PACS_DICOMWEB_AUTH_TOKEN": "dicomweb-read-token-abcdef",
    "PACS_STOW_BASE_URL": "https://pacs.example.internal/dicomweb",
    "PACS_STOW_AUTH_TOKEN": "stow-write-token-abcdef",
    "EMR_FOLLOWUP_DOC_BASE_URL": "https://emr.example.internal/api",
    "EMR_FOLLOWUP_DOC_TOKEN": "emr-followup-token-abcdef",
    "MODEL_BASE_URL": "https://llm.intranet.example/v1",
    "MODEL_API_KEY": "model-key-abcdef",
    "MODEL_NAME": "hospital-vlm",
}


@pytest.fixture()
def full_env() -> dict[str, str]:
    """返回环境变量基线的副本。"""
    return dict(FULL_ENV)


@pytest.fixture()
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """清空全部 CXRC 相关环境变量，避免宿主机残留干扰。"""
    for key in list(FULL_ENV) + [
        "MODEL_TIMEOUT_SECONDS",
        "MODEL_MAX_RETRIES",
        "DB_PATH",
        "COMPARE_GEOMETRY_TOLERANCE",
        "COMPARE_MAX_INTERVAL_DAYS",
        "COMPARE_DETECTION_THRESHOLD",
        "COMPARE_NEAR_THRESHOLD",
        "COMPARE_GREY_BAND",
        "COMPARE_GREY_BAND_RATIO",
        "THUMBNAIL_CACHE_DIR",
        "THUMBNAIL_CACHE_MAX_ITEMS",
        "TOOL_CALL_LOG_DIR",
    ]:
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


@pytest.fixture()
def tmp_db(tmp_path) -> str:
    """临时 SQLite 路径。"""
    return str(tmp_path / "cxrc_test.db")
