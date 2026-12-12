"""采集 docs/screenshots/ 下的**实测截图**（不是设计稿）。

脚本做的是一次真实的端到端运行：起真实的 DICOMweb 替身（HTTP）→ 起真实的
uvicorn 服务 → 真实浏览器打开那一屏 → 填批次、点「开始逐条对比」→ 等 SSE 逐条
到达 → 截图；再展开条目、截图调用链；最后把**真实 CLI 子进程输出**渲染成终端
样式的图。

三张图分别对应 task.json 第 52 号任务的验收线：

* ``01-one-screen.png``  一屏三栏：并排依据帧 + 逐条到达的差异条目 + 复算信息
* ``02-item-expand.png``  展开某一条：复算信息（绑定指纹、留痕可查与否、调用条数）
* ``03-cli-ops.png``     CLI 运维输出（healthcheck / dry-run 的真实 stdout 原文）

依赖：``playwright``（浏览器驱动用，**不进入产品运行路径**，产品不需要它）。
本机没装或没浏览器时直接报错退出，不产出任何图——宁可没有实测证据，也不许
拿设计稿冒充。

用法（在项目根目录）::

    python tools/capture_screenshots.py
"""

from __future__ import annotations

import html
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SHOTS_DIR = PROJECT_ROOT / "docs" / "screenshots"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
#: DICOMweb 替身放在 tests/ 下（它只喂 data/samples 里的真实 DICOM 文件）
if str(PROJECT_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "tests"))

#: 截图用的一组检查（沿用样例数据的脱敏标识，不含患者身份）
ACCESSION = "DEMO-ACC-0001"
EMPI = "DEMO-EMPI-0001"
VIEWPORT = {"width": 1600, "height": 1000}


def _log(message: str) -> None:
    print(f"[capture] {message}", flush=True)


# --------------------------------------------------------------------------
# 1. 造一批可配对的前后片（从样例复制、各带全新 UID，幂等键互不相同）
# --------------------------------------------------------------------------
def build_pairs(samples_dir: Path, count: int = 3) -> list[dict[str, str]]:
    from pydicom import dcmread
    from pydicom.uid import generate_uid

    studies: dict[str, list[Path]] = {}
    dates: dict[str, str] = {}
    for path in sorted((PROJECT_ROOT / "data" / "samples").glob("*.dcm")):
        ds = dcmread(str(path), stop_before_pixels=True)
        studies.setdefault(str(ds.StudyInstanceUID), []).append(path)
        dates[str(ds.StudyInstanceUID)] = str(ds.StudyDate)

    ordered = sorted(studies, key=lambda uid: dates[uid])
    if len(ordered) < 2:
        raise SystemExit("样例数据不足两个检查，无法凑出前后对比")

    def _pa(files: list[Path]) -> Path:
        for path in files:
            ds = dcmread(str(path), stop_before_pixels=True)
            if str(getattr(ds, "ViewPosition", "PA")).upper() == "PA":
                return path
        return files[0]

    prior_src, now_src = _pa(studies[ordered[0]]), _pa(studies[ordered[-1]])
    samples_dir.mkdir(parents=True, exist_ok=True)
    pairs: list[dict[str, str]] = []
    for index in range(count):
        uids: dict[str, str] = {}
        for side, src in (("prior", prior_src), ("now", now_src)):
            ds = dcmread(str(src))
            ds.StudyInstanceUID = generate_uid()
            ds.SeriesInstanceUID = generate_uid()
            ds.SOPInstanceUID = generate_uid()
            ds.StudyDate = "20260101" if side == "prior" else "20260102"
            path = samples_dir / f"{side}-{index}.dcm"
            ds.save_as(str(path))
            uids[side] = str(ds.StudyInstanceUID)
        pairs.append(
            {
                # 检查号必须逐条不同：服务侧按检查号去重，撞号会让第二条变成回放
                "accession_no": ACCESSION if index == 0 else f"DEMO-ACC-{index + 1:04d}",
                "now_study_uid": uids["now"],
                "prior_study_uid": uids["prior"],
            }
        )
    return pairs


# --------------------------------------------------------------------------
# 2. 真实终端样式的渲染（CLI 截图用）
# --------------------------------------------------------------------------
TERMINAL_HTML = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8" />
<style>
  html, body { margin: 0; background: #12161c; }
  .term { padding: 18px 22px 22px; background: #12161c; color: #d5dae1;
          font-family: "Cascadia Mono", Consolas, "Courier New", monospace;
          font-size: 15px; line-height: 1.55; white-space: pre; }
  .bar { margin: 0; padding: 9px 16px; background: #1b212b; color: #9aa6b4;
         font-family: "Segoe UI", sans-serif; font-size: 13px;
         border-bottom: 1px solid #2a323d; }
</style></head>
<body>
<div class="bar">__TITLE__</div>
<pre class="term">__BODY__</pre>
</body></html>
"""


def render_terminal(page, title: str, text: str) -> None:
    # 用占位符替换而不是 str.format：模板里全是 CSS 花括号，format 会把它们当字段名。
    markup = TERMINAL_HTML.replace("__TITLE__", html.escape(title)).replace(
        "__BODY__", html.escape(text)
    )
    page.set_content(markup, wait_until="load")
    page.wait_for_timeout(150)


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def main() -> int:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("需要 playwright 才能采集实测截图：pip install playwright", file=sys.stderr)
        return 2

    from uvicorn import Config as UvicornConfig
    from uvicorn import Server as UvicornServer

    from dicomweb_stub import DicomwebStub, STUB_TOKEN

    workdir = Path(tempfile.mkdtemp(prefix="cxrc-shots-"))
    service_log = workdir / "service.log"
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)

    pairs = build_pairs(workdir / "samples")
    _log(f"样例数据就绪：{len(pairs)} 组前后片 → {workdir / 'samples'}")

    with DicomwebStub(workdir / "samples") as stub:
        _log(f"DICOMweb 替身已监听 {stub.base_url}")
        env = {
            "PACS_DICOMWEB_BASE_URL": stub.base_url,
            "PACS_DICOMWEB_AUTH_TOKEN": STUB_TOKEN,
            "PACS_STOW_BASE_URL": stub.base_url,
            "PACS_STOW_BASE_TOKEN": STUB_TOKEN,
            "PACS_STOW_AUTH_TOKEN": STUB_TOKEN,
            "EMR_FOLLOWUP_DOC_BASE_URL": "https://emr.example.internal/api",
            "EMR_FOLLOWUP_DOC_TOKEN": "emr-followup-token-abcdef",
            "MODEL_BASE_URL": "https://llm.intranet.example/v1",
            "MODEL_API_KEY": "model-key-abcdef",
            "MODEL_NAME": "hospital-vlm",
            "DB_PATH": str(workdir / "shots.db"),
            "TOOL_CALL_LOG_DIR": str(workdir / "logs"),
            "THUMBNAIL_CACHE_DIR": str(workdir / "thumbs"),
        }
        from cxrc.config import load_config
        from cxrc.server.app import create_app

        app = create_app(load_config(env), log_path=service_log)
        port = _free_port()
        server = UvicornServer(UvicornConfig(app, host="127.0.0.1", port=port, log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        _wait_ready(f"http://127.0.0.1:{port}/healthz")
        _log(f"常驻服务已启动 http://127.0.0.1:{port}/ （日志 {service_log}）")

        batch = {"pairs": [
            {
                "accession_no": p["accession_no"],
                "now_study_uid": p["now_study_uid"],
                "prior_study_uid": p["prior_study_uid"],
                "empi": EMPI,
                "prior_empi": EMPI,
            }
            for p in pairs
        ]}

        with sync_playwright() as pw:
            browser = _launch(pw)
            context = browser.new_context(viewport=VIEWPORT, device_scale_factor=2,
                                          locale="zh-CN")
            page = context.new_page()
            page.goto(f"http://127.0.0.1:{port}/", wait_until="load")

            # ---- 图 1：一屏三栏，条目逐条到达 -----------------------------
            page.fill("#batch-input", json.dumps(batch, ensure_ascii=False, indent=2))
            page.click("#batch-start")
            page.wait_for_selector("#item-list .item-card", timeout=60_000)
            page.wait_for_function(
                "() => document.querySelectorAll('#item-list .item-card').length >= 3",
                timeout=60_000,
            )
            page.wait_for_timeout(600)
            page.screenshot(path=str(SHOTS_DIR / "01-one-screen.png"), full_page=True)
            _log("图 1 已采集：01-one-screen.png")

            # ---- 图 2：展开条目，看复算信息与工具调用链 ------------------------
            # 常驻服务默认走确定性主路径（registry 为空，见 progress.txt Task 40 取舍），
            # 因此这条的调用链本来就为空。这里截的是**真实展开态**：条目 ↔ 绑定指纹、
            # 留痕可查与否都按服务端返回原样呈现，不拿有工具的样例冒充。
            page.click("#item-list .item-card:first-child")
            page.wait_for_function(
                "() => (document.querySelector('#recompute-fingerprint')?.textContent || '').trim().length > 0",
                timeout=30_000,
            )
            page.wait_for_timeout(400)
            page.screenshot(path=str(SHOTS_DIR / "02-item-expand.png"), full_page=True)
            _log("图 2 已采集：02-item-expand.png")

            context.close()
            browser.close()

        # ---- 图 3：CLI 运维输出（真实子进程 stdout） -----------------------
        cli_env = {**os.environ, **env}
        health = _run_cli(cli_env, ["healthcheck", "--json"])
        dry = _run_cli(cli_env, [
            "dry-run",
            "--accession-no", ACCESSION,
            "--now-study-uid", pairs[0]["now_study_uid"],
            "--prior-study-uid", pairs[0]["prior_study_uid"],
            "--empi", EMPI,
            "--json",
        ])
        text = "\n".join([
            "$ cxrc healthcheck --json",
            health,
            "",
            "$ cxrc dry-run --accession-no " + ACCESSION + " --now-study-uid <本次检查 UID> \\",
            "      --prior-study-uid <历史检查 UID> --empi <实体标识> --json",
            dry,
        ])
        with sync_playwright() as pw:
            browser = _launch(pw)
            page = browser.new_context(viewport={"width": 1280, "height": 900},
                                       device_scale_factor=2).new_page()
            render_terminal(page, "cxrc — 运维与排障通道（真实 stdout 原文）", text)
            page.screenshot(path=str(SHOTS_DIR / "03-cli-ops.png"), full_page=True)
            browser.close()
        _log("图 3 已采集：03-cli-ops.png")

        server.should_exit = True
        thread.join(timeout=10)

    shots = sorted(p.name for p in SHOTS_DIR.glob("*.png"))
    _log(f"docs/screenshots/ 现有：{shots}")
    shutil.rmtree(workdir, ignore_errors=True)
    return 0 if len(shots) >= 3 else 1


def _free_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_ready(url: str, timeout: float = 30.0) -> None:
    import urllib.request

    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:  # 服务还没起来，继续等
            time.sleep(0.2)
    raise SystemExit(f"服务未在 {timeout}s 内就绪：{url}")


def _launch(pw):
    """优先用系统 Chrome；没有就退回 playwright 自带 Chromium。"""
    for kwargs in ({"channel": "chrome"}, {}):
        try:
            return pw.chromium.launch(**kwargs)
        except Exception as exc:  # noqa: PERF203
            _log(f"浏览器启动方式 {kwargs or 'chromium'} 不可用：{str(exc)[:120]}")
    raise SystemExit("没有可用浏览器（系统 Chrome 与 playwright Chromium 均启动失败）")


def _run_cli(env: dict[str, str], argv: list[str]) -> str:
    proc = subprocess.run(
        [sys.executable, "-m", "cxrc.cli", *argv],
        env={**env, "PYTHONPATH": str(SRC_DIR), "PYTHONIOENCODING": "utf-8"},
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    out = proc.stdout.strip() or proc.stderr.strip()
    return f"{out}\n[exit={proc.returncode}]"


if __name__ == "__main__":
    raise SystemExit(main())