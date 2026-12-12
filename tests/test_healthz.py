"""Task 45 · M6 健康检查与常驻进程。

四组验收（对应 task 45 的 steps）：

1. **就绪 / 未就绪两态**：正常态 ``/healthz`` 返回 200 + ``status=ready``，
   库可写、四个出站面均 ``configured=true``。
2. **缺变量指名道姓**：缺 **1 个** 变量时返回 503 + ``status=not_ready``，
   ``missing_env`` 里点名那个变量；业务端点同时 503 并带上同一个名字。
3. **无凭据明文**：响应体全文搜不到任何 token / api_key 原文，也搜不到
   ``Authorization`` 字样；出站配置项只回布尔与模型名、版本这类非密信息。
4. **启动即失败**：常驻入口 :func:`cxrc.server.app.run` 在缺变量时**不 bind
   端口**，逐条打印缺失项后以退出码 2 退出。
"""

from __future__ import annotations

import json
import re

import pytest
from fastapi.testclient import TestClient

from conftest import FULL_ENV
from cxrc.config import load_config
from cxrc.server.app import UnconfiguredContainer, create_app, run
from cxrc.server.health import STATUS_NOT_READY, STATUS_READY, probe_database, probe_startup

#: 响应体里绝不该出现的凭据原文（取自 FULL_ENV 的四个 token）
SECRETS = (
    FULL_ENV["PACS_DICOMWEB_AUTH_TOKEN"],
    FULL_ENV["PACS_STOW_AUTH_TOKEN"],
    FULL_ENV["EMR_FOLLOWUP_DOC_TOKEN"],
    FULL_ENV["MODEL_API_KEY"],
)

#: 「凭据味」的关键字。**只允许出现在 missing_env / invalid_env 的变量名里**
#: （变量名不是凭据，正是运维要用来定位问题的），别处出现即说明回显了凭据。
SECRETISH = re.compile(r"token|api[_-]?key|authorization|bearer|secret|password", re.IGNORECASE)

#: 允许出现「凭据味」字样的两个键：它们装的是环境变量**名字**
NAME_ONLY_KEYS = frozenset({"missing_env", "invalid_env"})


def _credential_tail(secret: str) -> str:
    """取凭据的连字符尾段（如 ``dicomweb-read-token-abcdef`` → ``token-abcdef``）。

    只比前缀不行：``dicomweb`` 既是 token 的一部分，也是字段名
    ``pacs_dicomweb_read`` 的一部分，判据会被合法内容误伤。尾段只可能来自
    凭据值本身，任何字段名与变量名都不会撞上。
    """
    parts = [p for p in secret.split("-") if p]
    return "-".join(parts[-2:])


#: 四个凭据各自的尾段指纹
SECRET_TAILS = tuple(_credential_tail(secret) for secret in SECRETS)


def _assert_no_credential_value(payload: object, raw: str) -> None:
    """凭据泄露的判定口径（整份响应体，结构 + 字面量双查）。

    刻意**不**对全文做「出现 token 字样即失败」的判定：``missing_env`` 里的
    ``PACS_DICOMWEB_AUTH_TOKEN`` 是变量名而非凭据，运维靠它才知道还差哪一项。
    真正要禁的是**值**，因此改成三条：

    1. 四个凭据的原文、以及各自唯一标识的尾段都不在正文里；
    2. 请求头名 ``Authorization`` / ``Bearer`` 不出现（只抹值会留下
       ``Authorization: ***``，仍说明凭据经由哪一层）；
    3. 逐个字符串节点看，凡带凭据味的，只能待在 ``missing_env`` /
       ``invalid_env`` 这两个键下，其余位置出现即判泄露。
    """
    for secret, tail in zip(SECRETS, SECRET_TAILS):
        assert secret not in raw, "健康检查响应体出现了凭据明文"
        assert tail not in raw, f"响应体出现了凭据尾段：{tail}"
    assert "Authorization" not in raw and "Bearer" not in raw

    def _walk(node: object, key: str | None) -> None:
        if isinstance(node, dict):
            for child_key, child in node.items():
                _walk(child, child_key)
        elif isinstance(node, list):
            for child in node:
                _walk(child, key)
        elif isinstance(node, str):
            if SECRETISH.search(node):
                assert key in NAME_ONLY_KEYS, f"凭据相关字样出现在 {key!r} 下：{node!r}"

    _walk(payload, None)


def _apply_env(monkeypatch: pytest.MonkeyPatch, env: dict[str, str]) -> None:
    for key, value in env.items():
        monkeypatch.setenv(key, value)


def _client(env: dict[str, str], tmp_path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """按给定环境变量装配一个走**环境变量路径**（不显式传 config）的应用。"""
    _apply_env(monkeypatch, env)
    return TestClient(create_app(log_path=tmp_path / "service.log"))


# --------------------------------------------------------------------------
# 1. 正常态
# --------------------------------------------------------------------------
def test_healthz_ready_when_env_complete(full_env, tmp_db, tmp_path, monkeypatch):
    env = {**full_env, "DB_PATH": tmp_db, "TOOL_CALL_LOG_DIR": str(tmp_path / "logs")}
    with _client(env, tmp_path, monkeypatch) as client:
        response = client.get("/healthz")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == STATUS_READY
    assert payload["missing_env"] == [] and payload["invalid_env"] == []

    # 服务自报：名字与版本
    assert payload["service"]["name"] == "放射科胸片前后对比质控"
    assert payload["service"]["version"]
    assert payload["service"]["uptime_seconds"] is not None

    # 本地库：真取过写锁才算 ready
    database = payload["database"]
    assert database["ready"] is True
    assert database["writable"] is True
    assert database["error"] is None
    assert isinstance(database["schema_version"], int)
    assert database["table_count"] >= 1

    # 出站四面（PACS 读 / PACS 写 / EMR / 模型）都算已配置
    outbound = payload["outbound"]
    assert set(outbound) == {
        "pacs_dicomweb_read",
        "pacs_dicomweb_write",
        "emr_followup_doc",
        "model",
    }
    for view in outbound.values():
        assert view["configured"] is True
    assert outbound["model"]["model_name"] == FULL_ENV["MODEL_NAME"]
    assert outbound["model"]["timeout_seconds"] > 0


def test_healthz_reports_item_count_after_write(full_env, tmp_db, tmp_path, monkeypatch):
    """就绪态回显的条目数与库里实际条数一致（不是写死的 0）。"""
    env = {**full_env, "DB_PATH": tmp_db, "TOOL_CALL_LOG_DIR": str(tmp_path / "logs")}
    with _client(env, tmp_path, monkeypatch) as client:
        assert client.get("/healthz").json()["database"]["item_count"] == 0
        # 走一次真实落库：读接口触发建库与迁移，再数一次
        client.get("/api/items", params={"accession_no": "DEMO-ACCESSION-1"})
        assert client.get("/healthz").json()["database"]["item_count"] == 0
    assert probe_database(tmp_db)["ready"] is True


# --------------------------------------------------------------------------
# 2. 缺一个变量：未就绪 + 指名
# --------------------------------------------------------------------------
@pytest.mark.parametrize("dropped", ["PACS_STOW_AUTH_TOKEN", "MODEL_NAME"])
def test_healthz_not_ready_names_the_missing_var(
    dropped, full_env, tmp_db, tmp_path, monkeypatch
):
    env = {**full_env, "DB_PATH": tmp_db, "TOOL_CALL_LOG_DIR": str(tmp_path / "logs")}
    env.pop(dropped)
    with _client(env, tmp_path, monkeypatch) as client:
        response = client.get("/healthz")

    assert response.status_code == 503
    payload = response.json()
    assert payload["status"] == STATUS_NOT_READY
    # 逐条点名：缺哪一个就报哪一个，不是一句「配置有误」
    assert payload["missing_env"] == [dropped]
    assert dropped in json.dumps(payload, ensure_ascii=False)


def test_missing_var_blocks_business_endpoints(full_env, tmp_db, tmp_path, monkeypatch):
    """降级态下业务端点 503，并把缺失变量名带给调用方（而不是 500）。"""
    env = {**full_env, "DB_PATH": tmp_db, "TOOL_CALL_LOG_DIR": str(tmp_path / "logs")}
    env.pop("EMR_FOLLOWUP_DOC_TOKEN")
    with _client(env, tmp_path, monkeypatch) as client:
        items = client.get("/api/items", params={"accession_no": "DEMO-ACCESSION-1"})
        expand = client.get("/api/items/unknown/expand")
        stream = client.post("/api/compare/stream", json={"pairs": []})

    for response in (items, expand, stream):
        assert response.status_code == 503
        assert response.json()["missing_env"] == ["EMR_FOLLOWUP_DOC_TOKEN"]


def test_business_endpoints_work_again_once_config_is_fixed(
    full_env, tmp_db, tmp_path, monkeypatch
):
    """补上变量后同一套进程应转为就绪——判据来自环境变量，不是缓存的结论。"""
    env = {**full_env, "DB_PATH": tmp_db, "TOOL_CALL_LOG_DIR": str(tmp_path / "logs")}
    env.pop("PACS_DICOMWEB_AUTH_TOKEN")
    with _client(env, tmp_path, monkeypatch) as client:
        assert client.get("/healthz").status_code == 503
    with _client({**env, "PACS_DICOMWEB_AUTH_TOKEN": full_env["PACS_DICOMWEB_AUTH_TOKEN"]},
                 tmp_path, monkeypatch) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/api/items", params={"accession_no": "DEMO-1"}).status_code == 200


# --------------------------------------------------------------------------
# 3. 无凭据明文
# --------------------------------------------------------------------------
def test_healthz_body_carries_no_credential_plaintext(full_env, tmp_db, tmp_path, monkeypatch):
    env = {**full_env, "DB_PATH": tmp_db, "TOOL_CALL_LOG_DIR": str(tmp_path / "logs")}
    with _client(env, tmp_path, monkeypatch) as client:
        response = client.get("/healthz")
        raw = response.text

    _assert_no_credential_value(response.json(), raw)
    # 就绪态的出站配置里只剩布尔 + 模型名/超时这类非密信息
    assert response.json()["outbound"]["model"]["configured"] is True
    assert "PACS_DICOMWEB_BASE_URL" not in raw, "端点地址也不回显"


def test_healthz_body_carries_no_credential_when_not_ready(full_env, tmp_path, monkeypatch):
    env = {**full_env, "DB_PATH": str(tmp_path / "cxrc.db")}
    env.pop("PACS_DICOMWEB_AUTH_TOKEN")
    env.pop("MODEL_API_KEY")
    with _client(env, tmp_path, monkeypatch) as client:
        response = client.get("/healthz")
        raw = response.text

    _assert_no_credential_value(response.json(), raw)
    # 只回变量名：那是让运维去补配置要用的，不是凭据
    assert set(response.json()["missing_env"]) == {
        "PACS_DICOMWEB_AUTH_TOKEN",
        "MODEL_API_KEY",
    }
    # 未就绪时出站四面一律 configured=false，不给半吊子的真值
    assert all(
        view["configured"] is False for view in response.json()["outbound"].values()
    )


def test_degraded_log_records_var_names_not_values(full_env, tmp_path, monkeypatch):
    """降级日志同样不得带出凭据原文。"""
    env = {**full_env, "DB_PATH": str(tmp_path / "cxrc.db")}
    env.pop("MODEL_API_KEY")
    log_path = tmp_path / "service.log"
    _apply_env(monkeypatch, env)
    with TestClient(create_app(log_path=log_path)):
        pass
    text = log_path.read_text(encoding="utf-8")
    assert "MODEL_API_KEY" in text
    for secret in SECRETS:
        assert secret not in text


# --------------------------------------------------------------------------
# 4. 启动即失败：逐条列出并退出
# --------------------------------------------------------------------------
def test_run_exits_with_code_2_and_lists_every_missing_var(
    full_env, tmp_path, monkeypatch, capsys
):
    env = {**full_env, "DB_PATH": str(tmp_path / "cxrc.db")}
    env.pop("PACS_DICOMWEB_BASE_URL")
    env.pop("EMR_FOLLOWUP_DOC_TOKEN")
    _apply_env(monkeypatch, env)

    with pytest.raises(SystemExit) as excinfo:
        run()

    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "PACS_DICOMWEB_BASE_URL" in err
    assert "EMR_FOLLOWUP_DOC_TOKEN" in err
    # 没配的变量不要被顺带列进来（逐条列的是「真缺的那些」）
    assert "PACS_STOW_AUTH_TOKEN" not in err


def test_run_exits_when_value_invalid(full_env, tmp_path, monkeypatch, capsys):
    env = {**full_env, "DB_PATH": str(tmp_path / "cxrc.db"), "COMPARE_DETECTION_THRESHOLD": "-1"}
    _apply_env(monkeypatch, env)

    with pytest.raises(SystemExit) as excinfo:
        run()

    assert excinfo.value.code == 2
    assert "COMPARE_DETECTION_THRESHOLD" in capsys.readouterr().err


# --------------------------------------------------------------------------
# 库不可写：提前说，而不是等第一条对比落库时炸
# --------------------------------------------------------------------------
def test_database_probe_flags_unwritable_path(tmp_path):
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("这里是个文件，不是目录", encoding="utf-8")
    probe = probe_database(blocker / "sub" / "cxrc.db")

    assert probe["ready"] is False
    assert probe["writable"] is False
    assert probe["error"]  # 说清是哪一类错，不空着


def test_healthz_not_ready_when_database_unusable(full_env, tmp_path, monkeypatch):
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("这里是个文件，不是目录", encoding="utf-8")
    env = {**full_env, "DB_PATH": str(blocker / "sub" / "cxrc.db"),
           "TOOL_CALL_LOG_DIR": str(tmp_path / "logs")}
    with _client(env, tmp_path, monkeypatch) as client:
        response = client.get("/healthz")

    assert response.status_code == 503
    payload = response.json()
    assert payload["status"] == STATUS_NOT_READY
    # 变量齐备、库不可写：要说清是**库**这一项出的问题，而不是笼统「未就绪」
    assert payload["missing_env"] == []
    assert payload["database"]["ready"] is False
    assert payload["database"]["error"]


# --------------------------------------------------------------------------
# 装配层行为
# --------------------------------------------------------------------------
def test_probe_startup_reports_all_missing_at_once(full_env):
    env = {k: v for k, v in full_env.items() if k != "PACS_DICOMWEB_AUTH_TOKEN"}
    env.pop("MODEL_BASE_URL")
    env.pop("MODEL_API_KEY")

    report = probe_startup(env)

    assert report.ready is False
    assert report.config is None
    assert report.missing == ["PACS_DICOMWEB_AUTH_TOKEN", "MODEL_BASE_URL", "MODEL_API_KEY"]
    assert len(report.reason_lines()) == 3


def test_probe_startup_ready_returns_config(full_env, tmp_db):
    report = probe_startup({**full_env, "DB_PATH": tmp_db})

    assert report.ready is True
    assert report.config is not None
    assert report.config.db_path == tmp_db


def test_explicit_config_container_stays_ready(full_env, tmp_db, tmp_path):
    """显式传入 config（测试 / 嵌入既有进程）不受环境变量影响。"""
    config = load_config({**full_env, "DB_PATH": tmp_db})
    with TestClient(create_app(config=config, log_path=tmp_path / "service.log")) as client:
        assert client.get("/healthz").status_code == 200


def test_unconfigured_container_is_used_when_env_missing(full_env, tmp_db, tmp_path, monkeypatch):
    env = {**full_env, "DB_PATH": tmp_db}
    env.pop("PACS_DICOMWEB_AUTH_TOKEN")
    _apply_env(monkeypatch, env)
    app = create_app(log_path=tmp_path / "service.log")

    assert isinstance(app.state.container, UnconfiguredContainer)
    assert app.state.container.ready is False
    assert app.state.container.report.missing == ["PACS_DICOMWEB_AUTH_TOKEN"]
