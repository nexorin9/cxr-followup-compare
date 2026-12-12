"""配置加载与启动校验。

原则：
- 全部凭据与端点一律从环境变量读取，**不硬编码**、不从 CLI 参数收凭据。
- 缺任一必需变量时**启动即失败**，且一次性列出全部缺失项（而非逐个报错）。
- 阈值类变量有默认值，取值非法时报错而不是静默兜底。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping

# ---------------------------------------------------------------------------
# 变量清单（真源）
# ---------------------------------------------------------------------------

# 必需变量：缺失即启动失败，值为空串视同缺失
REQUIRED_ENV_VARS: tuple[str, ...] = (
    "PACS_DICOMWEB_BASE_URL",
    "PACS_DICOMWEB_AUTH_TOKEN",
    "PACS_STOW_BASE_URL",
    "PACS_STOW_AUTH_TOKEN",
    "EMR_FOLLOWUP_DOC_BASE_URL",
    "EMR_FOLLOWUP_DOC_TOKEN",
    "MODEL_BASE_URL",
    "MODEL_API_KEY",
    "MODEL_NAME",
)

# 可选变量：key -> (默认值, 解析器)
OPTIONAL_ENV_VARS: dict[str, tuple[object, str]] = {
    "MODEL_TIMEOUT_SECONDS": (30.0, "float"),
    "MODEL_MAX_RETRIES": (3, "int"),
    "DB_PATH": ("cxrc.db", "str"),
    "COMPARE_GEOMETRY_TOLERANCE": (0.10, "float"),
    "COMPARE_MAX_INTERVAL_DAYS": (365, "int"),
    "COMPARE_DETECTION_THRESHOLD": (0.20, "float"),
    "COMPARE_NEAR_THRESHOLD": (0.05, "float"),
    # 灰区半宽：留空即按「检测阈值 × COMPARE_GREY_BAND_RATIO」推导
    "COMPARE_GREY_BAND": (None, "optfloat"),
    "COMPARE_GREY_BAND_RATIO": (0.10, "float"),
    "THUMBNAIL_CACHE_DIR": (".cache/thumbnails", "str"),
    "THUMBNAIL_CACHE_MAX_ITEMS": (200, "int"),
    "TOOL_CALL_LOG_DIR": ("logs", "str"),
}

# 默认值（便于 README / 健康检查回显）
DEFAULTS: dict[str, object] = {k: v[0] for k, v in OPTIONAL_ENV_VARS.items()}


class ConfigError(RuntimeError):
    """配置不合法。`missing` 列出全部缺失变量名，`invalid` 列出取值非法项。"""

    def __init__(self, missing: list[str] | None = None, invalid: list[str] | None = None):
        self.missing = missing or []
        self.invalid = invalid or []
        parts: list[str] = []
        if self.missing:
            parts.append("缺少必需环境变量: " + ", ".join(self.missing))
        if self.invalid:
            parts.append("环境变量取值非法: " + ", ".join(self.invalid))
        super().__init__("；".join(parts) if parts else "配置无效")

    def __str__(self) -> str:  # pragma: no cover - 仅美化输出
        base = super().__str__()
        return base + "（凭据只从环境变量读取，不接受命令行传入）"


@dataclass(frozen=True)
class Config:
    """一次性校验通过后的不可变配置。"""

    # PACS DICOMweb（QIDO-RS / WADO-RS 读）
    pacs_dicomweb_base_url: str
    pacs_dicomweb_auth_token: str
    # PACS STOW-RS（SR 写回）
    pacs_stow_base_url: str
    pacs_stow_auth_token: str
    # EMR 随访文档（第二真实写回面）
    emr_followup_doc_base_url: str
    emr_followup_doc_token: str
    # 唯一 OpenAI-compatible 模型网关
    model_base_url: str
    model_api_key: str
    model_name: str
    model_timeout_seconds: float
    model_max_retries: int
    # 本地状态与阈值
    db_path: str
    compare_geometry_tolerance: float
    compare_max_interval_days: int
    compare_detection_threshold: float
    compare_near_threshold: float
    compare_grey_band: float | None
    compare_grey_band_ratio: float
    thumbnail_cache_dir: str
    thumbnail_cache_max_items: int
    tool_call_log_dir: str

    def masked(self) -> dict[str, object]:
        """脱敏回显：仅供 /healthz 与运维日志使用，绝不返回凭据明文。"""
        return {
            "pacs_dicomweb_base_url": self.pacs_dicomweb_base_url,
            "pacs_dicomweb_auth_token": _mask(self.pacs_dicomweb_auth_token),
            "pacs_stow_base_url": self.pacs_stow_base_url,
            "pacs_stow_auth_token": _mask(self.pacs_stow_auth_token),
            "emr_followup_doc_base_url": self.emr_followup_doc_base_url,
            "emr_followup_doc_token": _mask(self.emr_followup_doc_token),
            "model_base_url": self.model_base_url,
            "model_api_key": _mask(self.model_api_key),
            "model_name": self.model_name,
            "model_timeout_seconds": self.model_timeout_seconds,
            "model_max_retries": self.model_max_retries,
            "db_path": self.db_path,
            "compare_geometry_tolerance": self.compare_geometry_tolerance,
            "compare_max_interval_days": self.compare_max_interval_days,
            "compare_detection_threshold": self.compare_detection_threshold,
            "compare_near_threshold": self.compare_near_threshold,
            "compare_grey_band": self.compare_grey_band,
            "compare_grey_band_ratio": self.compare_grey_band_ratio,
            "thumbnail_cache_dir": self.thumbnail_cache_dir,
            "thumbnail_cache_max_items": self.thumbnail_cache_max_items,
            "tool_call_log_dir": self.tool_call_log_dir,
        }


def _mask(value: str) -> str:
    """仅保留前 4 位掩码；短值整体掩码。"""
    if not value:
        return "<未设置>"
    if len(value) <= 4:
        return "*" * len(value)
    return value[:4] + "*" * 8 + f"(len={len(value)})"


def _parse(name: str, raw: str, kind: str) -> object:
    try:
        if kind == "int":
            return int(raw)
        if kind == "float":
            return float(raw)
        if kind == "optfloat":
            # 允许显式留空的阈值项：留空返回 None，由调用方按推导规则取值
            return float(raw) if raw.strip() else None
    except ValueError as exc:
        raise ValueError(f"{name} 需为{kind}，实际为 {raw!r}") from exc
    return raw


def missing_env_vars(env: Mapping[str, str] | None = None) -> list[str]:
    """返回全部缺失必需变量名（顺序与 REQUIRED_ENV_VARS 一致）。"""
    src = os.environ if env is None else env
    return [name for name in REQUIRED_ENV_VARS if not (src.get(name) or "").strip()]


def load_config(env: Mapping[str, str] | None = None) -> Config:
    """读取并校验全部配置；缺失或非法一次性抛 ConfigError（列出全部问题项）。"""
    src = os.environ if env is None else env

    missing = missing_env_vars(src)

    invalid: list[str] = []
    parsed: dict[str, object] = {}
    for name, (default, kind) in OPTIONAL_ENV_VARS.items():
        raw = (src.get(name) or "").strip()
        if not raw:
            parsed[name] = default
            continue
        try:
            parsed[name] = _parse(name, raw, kind)
        except ValueError:
            invalid.append(name)
            parsed[name] = default

    # 阈值合理性：不得为负，几何容差须落在 (0, 1]
    if "COMPARE_GEOMETRY_TOLERANCE" not in invalid:
        tol = float(parsed["COMPARE_GEOMETRY_TOLERANCE"])
        if not (0.0 < tol <= 1.0):
            invalid.append("COMPARE_GEOMETRY_TOLERANCE")
    if "COMPARE_MAX_INTERVAL_DAYS" not in invalid:
        if int(parsed["COMPARE_MAX_INTERVAL_DAYS"]) <= 0:
            invalid.append("COMPARE_MAX_INTERVAL_DAYS")
    if "MODEL_TIMEOUT_SECONDS" not in invalid:
        if float(parsed["MODEL_TIMEOUT_SECONDS"]) <= 0:
            invalid.append("MODEL_TIMEOUT_SECONDS")
    if "MODEL_MAX_RETRIES" not in invalid:
        if int(parsed["MODEL_MAX_RETRIES"]) < 0:
            invalid.append("MODEL_MAX_RETRIES")

    # 五值判定阈值：0 ≤ near < detection；灰区半宽非负且须小于检测阈值。
    # 阈值配错会直接把「安全等级」的灰区判反，必须在启动时报错而不是等到出结论。
    near = float(parsed["COMPARE_NEAR_THRESHOLD"])
    detection = float(parsed["COMPARE_DETECTION_THRESHOLD"])
    if not (0.0 <= near < detection):
        invalid.append("COMPARE_NEAR_THRESHOLD")
        invalid.append("COMPARE_DETECTION_THRESHOLD")
    ratio = float(parsed["COMPARE_GREY_BAND_RATIO"])
    if not (0.0 <= ratio < 1.0):
        invalid.append("COMPARE_GREY_BAND_RATIO")
    grey_band = parsed["COMPARE_GREY_BAND"]
    if "COMPARE_GREY_BAND" not in invalid and grey_band is not None:
        if not (0.0 <= float(grey_band) < detection):
            invalid.append("COMPARE_GREY_BAND")

    # 缺失与非法一次性报出全部问题项，不逐个打断
    if missing or invalid:
        raise ConfigError(missing=missing, invalid=sorted(set(invalid)))

    return Config(
        pacs_dicomweb_base_url=src["PACS_DICOMWEB_BASE_URL"].strip(),
        pacs_dicomweb_auth_token=src["PACS_DICOMWEB_AUTH_TOKEN"].strip(),
        pacs_stow_base_url=src["PACS_STOW_BASE_URL"].strip(),
        pacs_stow_auth_token=src["PACS_STOW_AUTH_TOKEN"].strip(),
        emr_followup_doc_base_url=src["EMR_FOLLOWUP_DOC_BASE_URL"].strip(),
        emr_followup_doc_token=src["EMR_FOLLOWUP_DOC_TOKEN"].strip(),
        model_base_url=src["MODEL_BASE_URL"].strip(),
        model_api_key=src["MODEL_API_KEY"].strip(),
        model_name=src["MODEL_NAME"].strip(),
        model_timeout_seconds=float(parsed["MODEL_TIMEOUT_SECONDS"]),
        model_max_retries=int(parsed["MODEL_MAX_RETRIES"]),
        db_path=str(parsed["DB_PATH"]),
        compare_geometry_tolerance=float(parsed["COMPARE_GEOMETRY_TOLERANCE"]),
        compare_max_interval_days=int(parsed["COMPARE_MAX_INTERVAL_DAYS"]),
        compare_detection_threshold=float(parsed["COMPARE_DETECTION_THRESHOLD"]),
        compare_near_threshold=float(parsed["COMPARE_NEAR_THRESHOLD"]),
        compare_grey_band=(
            None if parsed["COMPARE_GREY_BAND"] is None else float(parsed["COMPARE_GREY_BAND"])
        ),
        compare_grey_band_ratio=float(parsed["COMPARE_GREY_BAND_RATIO"]),
        thumbnail_cache_dir=str(parsed["THUMBNAIL_CACHE_DIR"]),
        thumbnail_cache_max_items=int(parsed["THUMBNAIL_CACHE_MAX_ITEMS"]),
        tool_call_log_dir=str(parsed["TOOL_CALL_LOG_DIR"]),
    )


__all__ = [
    "Config",
    "ConfigError",
    "REQUIRED_ENV_VARS",
    "OPTIONAL_ENV_VARS",
    "DEFAULTS",
    "load_config",
    "missing_env_vars",
]
