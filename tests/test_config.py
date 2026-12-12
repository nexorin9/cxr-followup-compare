"""config.py 启动校验测试：全量齐备可加载、缺失项一次性列出、阈值默认值正确。"""

from __future__ import annotations

import pytest

from cxrc.config import (
    DEFAULTS,
    OPTIONAL_ENV_VARS,
    REQUIRED_ENV_VARS,
    ConfigError,
    load_config,
    missing_env_vars,
)


def test_all_required_vars_present_loads(full_env):
    """全量必需变量齐备时可加载，凭据按原值取用。"""
    cfg = load_config(full_env)
    assert cfg.pacs_dicomweb_base_url == full_env["PACS_DICOMWEB_BASE_URL"]
    assert cfg.pacs_dicomweb_auth_token == full_env["PACS_DICOMWEB_AUTH_TOKEN"]
    assert cfg.pacs_stow_base_url == full_env["PACS_STOW_BASE_URL"]
    assert cfg.pacs_stow_auth_token == full_env["PACS_STOW_AUTH_TOKEN"]
    assert cfg.emr_followup_doc_base_url == full_env["EMR_FOLLOWUP_DOC_BASE_URL"]
    assert cfg.emr_followup_doc_token == full_env["EMR_FOLLOWUP_DOC_TOKEN"]
    assert cfg.model_base_url == full_env["MODEL_BASE_URL"]
    assert cfg.model_api_key == full_env["MODEL_API_KEY"]
    assert cfg.model_name == full_env["MODEL_NAME"]


def test_missing_one_var_names_that_var(full_env):
    """缺 1 项时错误信息含该项变量名。"""
    env = dict(full_env)
    del env["PACS_STOW_AUTH_TOKEN"]
    with pytest.raises(ConfigError) as exc:
        load_config(env)
    assert exc.value.missing == ["PACS_STOW_AUTH_TOKEN"]
    assert "PACS_STOW_AUTH_TOKEN" in str(exc.value)


def test_missing_three_vars_lists_all_three_at_once(full_env):
    """缺 3 项时一次性列出全部 3 个变量名，而非逐个报错。"""
    env = dict(full_env)
    for name in ("PACS_STOW_AUTH_TOKEN", "MODEL_API_KEY", "EMR_FOLLOWUP_DOC_TOKEN"):
        del env[name]
    with pytest.raises(ConfigError) as exc:
        load_config(env)
    assert exc.value.missing == [
        "PACS_STOW_AUTH_TOKEN",
        "EMR_FOLLOWUP_DOC_TOKEN",
        "MODEL_API_KEY",
    ]
    message = str(exc.value)
    for name in exc.value.missing:
        assert name in message


def test_blank_value_counts_as_missing(full_env):
    """空串视同缺失。"""
    env = dict(full_env)
    env["MODEL_BASE_URL"] = "   "
    assert missing_env_vars(env) == ["MODEL_BASE_URL"]


def test_threshold_defaults(full_env):
    """COMPARE_GEOMETRY_TOLERANCE=0.10、COMPARE_MAX_INTERVAL_DAYS=365 为默认值。"""
    cfg = load_config(full_env)
    assert cfg.compare_geometry_tolerance == pytest.approx(0.10)
    assert cfg.compare_max_interval_days == 365
    assert DEFAULTS["COMPARE_GEOMETRY_TOLERANCE"] == 0.10
    assert DEFAULTS["COMPARE_MAX_INTERVAL_DAYS"] == 365
    assert cfg.model_timeout_seconds == pytest.approx(30.0)
    assert cfg.model_max_retries == 3


def test_thresholds_overridable_by_env(full_env):
    """阈值可由环境变量覆盖。"""
    env = dict(full_env)
    env["COMPARE_GEOMETRY_TOLERANCE"] = "0.25"
    env["COMPARE_MAX_INTERVAL_DAYS"] = "180"
    cfg = load_config(env)
    assert cfg.compare_geometry_tolerance == pytest.approx(0.25)
    assert cfg.compare_max_interval_days == 180


def test_geometry_tolerance_boundary_accepted(full_env):
    """容差恰为 1.0 合法（上限），大于 1.0 非法。"""
    ok = dict(full_env)
    ok["COMPARE_GEOMETRY_TOLERANCE"] = "1.0"
    assert load_config(ok).compare_geometry_tolerance == pytest.approx(1.0)

    bad = dict(full_env)
    bad["COMPARE_GEOMETRY_TOLERANCE"] = "1.5"
    with pytest.raises(ConfigError) as exc:
        load_config(bad)
    assert "COMPARE_GEOMETRY_TOLERANCE" in exc.value.invalid


def test_non_numeric_threshold_rejected(full_env):
    """非数值阈值报错而不是静默兜底。"""
    env = dict(full_env)
    env["COMPARE_MAX_INTERVAL_DAYS"] = "一年"
    with pytest.raises(ConfigError) as exc:
        load_config(env)
    assert "COMPARE_MAX_INTERVAL_DAYS" in exc.value.invalid


def test_missing_and_invalid_reported_together(full_env):
    """缺失与非法在同一错误里一并列出。"""
    env = dict(full_env)
    del env["MODEL_NAME"]
    env["MODEL_TIMEOUT_SECONDS"] = "0"
    with pytest.raises(ConfigError) as exc:
        load_config(env)
    assert exc.value.missing == ["MODEL_NAME"]
    assert "MODEL_TIMEOUT_SECONDS" in exc.value.invalid


def test_masked_never_leaks_secret(full_env):
    """脱敏回显不含凭据明文。"""
    cfg = load_config(full_env)
    masked = cfg.masked()
    assert full_env["PACS_STOW_AUTH_TOKEN"] not in str(masked)
    assert full_env["MODEL_API_KEY"] not in str(masked)
    assert masked["pacs_stow_auth_token"].startswith("stow")
    assert masked["model_api_key"].startswith("mode")


def test_required_var_list_covers_nine_endpoints_and_keys():
    """必需变量共 9 项，覆盖三处出站端点与模型端点。"""
    assert len(REQUIRED_ENV_VARS) == 9
    assert set(REQUIRED_ENV_VARS).isdisjoint(OPTIONAL_ENV_VARS)
    for name in (
        "PACS_DICOMWEB_BASE_URL",
        "PACS_STOW_BASE_URL",
        "EMR_FOLLOWUP_DOC_BASE_URL",
        "MODEL_BASE_URL",
        "MODEL_NAME",
    ):
        assert name in REQUIRED_ENV_VARS


def test_load_from_process_environment(clean_env, full_env):
    """不传 env 时从进程环境读取（monkeypatch.setenv 路径）。"""
    for name, value in full_env.items():
        clean_env.setenv(name, value)
    cfg = load_config()
    assert cfg.model_name == full_env["MODEL_NAME"]
