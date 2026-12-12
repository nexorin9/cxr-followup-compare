"""Task 43 · M6 一屏三栏单页（原生 JS，无构建链）。

四条验收线（对应 task.json 的 proof）：

1. **页面可访问**：``GET /`` 返回 200 且确实是 HTML；``/static/app.css`` 与
   ``/static/app.js`` 都能取到——页面不能只在一张「设计稿」里成立。
2. **关键元素存在**：三栏容器（``pane-left`` / ``pane-mid`` / ``pane-right``）、
   条目列表容器（``item-list``）、调用链容器（``tool-chain``）、依据帧容器
   （``frame-now`` / ``frame-prior``）与复算信息容器都在页面里，JS 里也确有
   对这些 id 的取用与渲染分支（五值判定标签、无法判定标灰、依据帧可点开）。
3. **无外部 CDN**：页面、CSS、JS 三个文件里搜不到 ``http(s)://`` 外链，也搜不到
   常见 CDN 主机名。科室侧在无外网的内网机器上直接开浏览器，外链只会白屏。
4. **无患者身份**：页面源码与静态资源里搜不到 EMPI / PatientID 一类标识键。

另加一条「页面调的接口确实存在」：JS 里出现的 ``/api/...`` 地址逐个在应用
路由表里能对上，防止页面指着一个没实现的端点（页面能打开但点不动）。
"""

from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from cxrc.config import load_config
from cxrc.server.app import create_app

#: 页面与静态资源里搜不到的东西：外部 CDN 主机名
CDN_HOSTS = ("cdn.", "unpkg.com", "jsdelivr.net", "cdnjs.", "googleapis.com", "bootcdn")

#: 页面与静态资源里搜不到的东西：患者身份键
IDENTITY_TOKENS = ("PatientID", "PatientID", "patient_id", "EMPI", "empi")


@pytest.fixture()
def ui_client(tmp_path, full_env):
    env = dict(full_env)
    env.update(
        DB_PATH=str(tmp_path / "ui.db"),
        TOOL_CALL_LOG_DIR=str(tmp_path / "logs"),
    )
    with TestClient(create_app(load_config(env), log_path=tmp_path / "service.log")) as client:
        yield client


def _assets(client: TestClient) -> dict[str, str]:
    """把页面与两个静态资源一次性取回，供同一批断言复用。"""
    return {
        "index.html": client.get("/").text,
        "app.css": client.get("/static/app.css").text,
        "app.js": client.get("/static/app.js").text,
    }


# --------------------------------------------------------------------------
# 1. 页面可访问
# --------------------------------------------------------------------------
def test_index_page_is_served(ui_client):
    resp = ui_client.get("/")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    assert "<title>" in resp.text


def test_static_assets_are_served(ui_client):
    for path in ("/static/app.css", "/static/app.js"):
        resp = ui_client.get(path)
        assert resp.status_code == 200, path
        assert resp.text.strip(), path


def test_unknown_ui_asset_is_404(ui_client):
    """静态资源按白名单取：目录外的文件名不给。"""
    assert ui_client.get("/ui/../app.py").status_code == 404
    assert ui_client.get("/ui/secret.env").status_code == 404


# --------------------------------------------------------------------------
# 2. 关键元素存在
# --------------------------------------------------------------------------
def test_three_pane_containers_exist(ui_client):
    html = _assets(ui_client)["index.html"]
    for element_id in ("workbench", "pane-left", "pane-mid", "pane-right"):
        assert f'id="{element_id}"' in html, f"缺少元素 id：{element_id}"


def test_item_list_and_evidence_frames_exist(ui_client):
    html = _assets(ui_client)["index.html"]
    for element_id in (
        "item-list",
        "frame-now",
        "frame-prior",
        "frame-detail",
        "frame-refs",
        "delta-note",
        "batch-form",
        "batch-start",
        "stream-status",
    ):
        assert f'id="{element_id}"' in html, f"缺少元素 id：{element_id}"


def test_tool_chain_and_recompute_blocks_exist(ui_client):
    html = _assets(ui_client)["index.html"]
    for element_id in (
        "tool-chain",
        "recompute-info",
        "recompute-item",
        "recompute-call-count",
        "recompute-chain",
        "recompute-latency",
        "recompute-fingerprint",
    ):
        assert f'id="{element_id}"' in html, f"缺少元素 id：{element_id}"


def test_js_renders_five_value_verdict_and_greys_indeterminate(ui_client):
    """五值判定标签与「无法判定」标灰在 JS/CSS 里都要有对应分支。"""
    assets = _assets(ui_client)
    script, style = assets["app.js"], assets["app.css"]
    for verdict in ("明确变化", "明确回退", "轻微变化", "轻微回退", "无明显变化", "无法判定"):
        assert f'"{verdict}"' in script, f"判定标签缺 {verdict}"
    assert "is-indeterminate" in script and "is-indeterminate" in style
    assert "verdict-indeterminate" in script and "verdict-indeterminate" in style


def test_js_opens_evidence_frames_and_renders_call_chain(ui_client):
    script = _assets(ui_client)["app.js"]
    # 依据帧可点开：展开详情 + 取本次/历史帧标识
    assert "frame_instance_uids" in script
    assert 'className = "call-detail"' in script
    assert "detail.hidden = !detail.hidden" in script
    assert "now_sop_uid" in script and "prior_sop_uid" in script
    # 右栏复算信息取的是绑定上的字段
    for field in ("inference_ms", "chain_fingerprint", "call_count", "resolved_call_count"):
        assert field in script, f"复算信息缺字段 {field}"


# --------------------------------------------------------------------------
# 3. 无外部 CDN / 4. 无患者身份
# --------------------------------------------------------------------------
def test_no_external_cdn_dependency(ui_client):
    for name, body in _assets(ui_client).items():
        assert "http://" not in body and "https://" not in body, f"{name} 含外链"
        for host in CDN_HOSTS:
            assert host not in body, f"{name} 引了外部 CDN：{host}"


def test_no_patient_identity_in_static_assets(ui_client):
    for name, body in _assets(ui_client).items():
        for token in IDENTITY_TOKENS:
            assert token not in body, f"{name} 出现患者身份键：{token}"


# --------------------------------------------------------------------------
# 页面调用的接口必须真的存在
# --------------------------------------------------------------------------
def test_endpoints_called_by_page_are_registered(ui_client):
    script = _assets(ui_client)["app.js"]
    called = set(re.findall(r'"(/api/[^"]+)"', script))
    assert called, "页面里没找到任何接口地址"
    paths = {r.path for r in ui_client.app.routes if hasattr(r, "methods")}
    # JS 里的 {item_id} 是路径模板，服务端路由同样以 {item_id} 命名，直接比对即可
    for path in called:
        assert path in paths, f"页面调用了未注册的端点：{path}"