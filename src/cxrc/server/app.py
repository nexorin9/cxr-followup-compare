"""常驻服务装配：单进程 FastAPI + 逐条 SSE 推送。

装配出来的依赖（:class:`ServiceContainer`）在进程内**单实例常驻**：

======================  ====================================================
依赖                     职责
======================  ====================================================
``config``              :class:`cxrc.config.Config`；凭据只从环境变量读入
``log``                 本机文件日志；端点与凭据经 ``masked()``，自由文本过 ``redact``
``registry``            :class:`cxrc.agent.tools.ToolRegistry`（工具登记处）
``graph``               :class:`cxrc.agent.graph.CompareGraph`；批次里每条对比的主路径
``store()``             :class:`cxrc.state.db.ItemStore`；按操作开合，避免跨线程复用连接
======================  ====================================================

**为什么 state 是「按操作开合」而不是一个长连接**：SQLite 连接绑定创建它的线程，
FastAPI 的同步工作跑在线程池里，长连接必然跨线程复用。本任务是单进程常驻服务，
开合成本是一次 ``executescript``；用一个方法把这件事收口，比在每个端点里各写一遍
``with ItemStore(...)`` 更难写错。

**为什么 SSE 走 POST 而不是 GET**：患者标识（EMPI）只允许出现在请求体里，
一旦进 URL 就会落进 uvicorn 访问日志与科室侧反向代理日志。代价是浏览器不能用
``EventSource``，前端改用 ``fetch`` + ``ReadableStream`` 逐块解析 SSE（id 43 的单页
即如此实现）。

安全边界（模块级强制，与 :mod:`cxrc.server` 的说明一致）：

- 响应体、SSE 事件、日志都**不含患者身份**：条目对外只走 :func:`public_item`
  的白名单；EMPI 收进来即包成 :class:`EntityHandle`，不再以原值流转。
- 日志里的凭据明文两道防线：结构化字段走 ``config.masked()``，自由文本走
  :func:`redact`（既替换已知凭据原文，也抹掉 ``Authorization`` 这类请求头名）。
- 推理失败的条目不终止整批，但**状态不会被本服务自行推进**：本端点不写回 PACS，
  条目停在 ``待医师确认``。
"""

from __future__ import annotations

import json
import logging
import re
import sys
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

# 必须放在模块级：本文件启用了 ``from __future__ import annotations``，端点的
# ``request: Request`` 注解是字符串，FastAPI 要在**模块全局**里解析它——只在
# 函数体内 import 会让它把 ``request`` 当成必填查询参数（422）。
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from ..agent.binding import expand_from_store, persist_binding
from ..agent.graph import CompareGraph, make_mainpath_pair
from ..agent.toolcall_log import load_chain
from ..agent.tools import ToolRegistry
from ..config import Config
from ..matching.identity import EntityHandle
from ..queue import AccessionWorkQueue
from ..state.db import ItemStore
from .health import StartupReport, health_payload, probe_startup
from .journal import StreamJournal, batch_stream_id
from .sse import (
    EVENT_DONE,
    EVENT_ERROR,
    EVENT_ITEM,
    SSE_MEDIA_TYPE,
    ServiceNotReadyError,
    iter_resume,
    parse_last_event_id,
)

__all__ = [
    "ServiceContainer",
    "UnconfiguredContainer",
    "create_app",
    "public_item",
    "redact",
    "run",
]

#: 对外可见的条目字段白名单。白名单之外一律不出服务——这是「无患者身份」
#: 的**唯一**实现点，:func:`cxrc.server.sse.item_event` 不再二次过滤。
PUBLIC_ITEM_FIELDS = (
    "item_id",
    "accession_no",
    "now_study_uid",
    "now_series_uid",
    "now_sop_uid",
    "prior_study_uid",
    "prior_series_uid",
    "prior_sop_uid",
    "window_center",
    "window_width",
    "changed_pixel_ratio",
    "delta_score",
    "verdict",
    "summary",
    "status",
    "created_at",
    # 判「无法判定」的原因码与中文说明：界面卡片据此高亮卡在哪一层
    "reason_codes",
    "reason_text",
)

#: 请求体里允许出现的每一批对比项的字段
REQUEST_FIELDS = ("accession_no", "now_study_uid", "prior_study_uid", "empi", "prior_empi")

#: 一屏三栏的静态资源目录（原生 HTML/CSS/JS，无构建步骤）。
#: 页面与样式**全部**来自本目录，不引任何外部 CDN：科室侧多在无外网的
#: 内网机器上从浏览器直接打开，外链资源只会变成一片空白。
UI_DIR = Path(__file__).with_name("ui")

#: 页面里允许出现的静态文件名（白名单，避免把目录当下载站开放）
UI_FILES = ("index.html", "app.css", "app.js")

#: 两条事件之间允许的最大静默（秒）。一次对比要走 QIDO → 四键绑定 → WADO，
#: 出站慢是常态，所以这个值给得很宽；但它同时是**卡死的兜底**——跑批真的挂住
#: 时，界面不能永远停在「推流中」，要落一条终态 error 让医师知道这批没跑完。
STREAM_IDLE_TIMEOUT_SECONDS = 120.0

#: 对外自报的服务名与版本（健康检查、单页页脚、运维日志用同一份）。
SERVICE_NAME = "放射科胸片前后对比质控"
SERVICE_VERSION = "0.1.0"


# --------------------------------------------------------------------------
# 脱敏
# --------------------------------------------------------------------------
_AUTH_HEADER_RE = re.compile(r"(?i)\b(authorization|proxy-authorization)\b\s*[:=]?\s*\S+")
_BEARER_RE = re.compile(r"(?i)\bbearer\s+\S+")


def redact(text: object, secrets: Iterable[str] = ()) -> str:
    """把一段自由文本里的凭据明文抹掉。

    两道防线叠加：先按已知凭据原文逐个替换（覆盖 DICOMweb / EMR / 模型的
    三类 token），再把 ``Authorization: ...`` 与 ``Bearer ...`` 这类请求头
    连名字一起抹掉——只抹值会留下 ``Authorization: ***``，仍足以暴露凭据
    出现在哪一层。
    """
    out = "" if text is None else str(text)
    for secret in secrets:
        if secret and len(str(secret)) >= 4:
            out = out.replace(str(secret), "***")
    out = _AUTH_HEADER_RE.sub("[已脱敏请求头]", out)
    out = _BEARER_RE.sub("[已脱敏令牌]", out)
    return out


def public_item(item: Any) -> dict[str, Any]:
    """差异条目 → 对外公开视图（白名单 + 数值定点）。

    白名单而非黑名单：将来 :class:`cxrc.compare.delta.DifferenceItem` 加字段时，
    新字段默认**不**出服务，需要有人显式把它写进 :data:`PUBLIC_ITEM_FIELDS`。
    """
    data = item.as_dict() if hasattr(item, "as_dict") else dict(item)
    view: dict[str, Any] = {}
    for name in PUBLIC_ITEM_FIELDS:
        if name not in data:
            continue
        value = data[name]
        view[name] = round(float(value), 6) if isinstance(value, float) else value
    return view


# --------------------------------------------------------------------------
# 日志
# --------------------------------------------------------------------------
LOGGER_NAME = "cxrc.server"


def build_logger(log_path: str | Path | None) -> logging.Logger:
    """常驻服务日志。始终写文件（便于科室侧事后 grep）。

    同一个进程里换日志文件（例：测试按例重配）会把旧 handler 关掉重挂——
    进程名是模块级的，若只按「已配置」短路，第二个服务实例的日志会静默
    写进第一个实例的文件，看起来就像没记日志。
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    target = Path(log_path) if log_path is not None else None
    if getattr(logger, "_cxrc_log_target", None) == target:
        return logger
    for stale in list(logger.handlers):
        stale.close()
        logger.removeHandler(stale)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        handler: logging.Handler = logging.FileHandler(target, encoding="utf-8")
    else:
        handler = logging.StreamHandler()
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger._cxrc_log_target = target  # type: ignore[attr-defined]
    return logger


# --------------------------------------------------------------------------
# 装配
# --------------------------------------------------------------------------
class ServiceContainer:
    """进程内单实例依赖集合。凭据只在这里经 ``load_config`` 从环境变量进入。"""

    def __init__(
        self,
        config: Config,
        *,
        log_path: str | Path | None = None,
        report: "StartupReport | None" = None,
    ) -> None:
        self.config = config
        self.log_path = Path(log_path) if log_path is not None else Path(config.tool_call_log_dir) / "service.log"
        self.log = build_logger(self.log_path)
        #: 需要在日志里抹掉的凭据原文；结构化字段已由 ``masked()`` 处理，
        #: 这份清单给 :func:`redact` 处理异常文本
        self.secrets = (
            config.pacs_dicomweb_auth_token,
            config.pacs_stow_auth_token,
            config.emr_followup_doc_token,
            config.model_api_key,
        )
        self.registry = ToolRegistry()
        self.graph = CompareGraph(pair=make_mainpath_pair(config))
        #: SSE 事件日志池（id 44 的断点续接）：按 stream_id 留住已发出的帧
        self.streams = StreamJournal()
        #: 按检查号去重的工作队列（id 47）。放在编排**之前**：重复点击在发起
        #: QIDO/WADO 之前就被挡掉，省下的是完整一次召回+取帧，而不只是重复写台账
        self.queue = AccessionWorkQueue()
        self._lock = threading.Lock()
        self.started_at = time.monotonic()
        #: 启动期体检结果。显式传入 config 的调用方（测试、嵌入既有进程）
        #: 默认按「已通过」处理——那份 config 本身就是校验产物。
        self.report = report or StartupReport(ready=True, config=config)

    @property
    def ready(self) -> bool:
        return self.report.ready

    @contextmanager
    def store(self) -> Iterator[ItemStore]:
        """开一个条目仓储（见模块 docstring：连接绑线程，故按操作开合）。"""
        with self._lock:  # 串行化 SQLite 写入，避免并发批次互相抢锁报错
            store = ItemStore(self.config.db_path)
            try:
                yield store
            finally:
                store.close()

    def safe(self, event: object, **fields: Any) -> None:
        """记一条日志：自由文本过 :func:`redact`，结构化字段只收脱敏值。

        位置参数叫 ``event`` 而不是 ``message``：``fields`` 里本来就有
        ``message=`` 这类业务字段，重名会把调用方的字段挤掉。
        """
        payload = " ".join(f"{k}={v}" for k, v in fields.items())
        self.log.info("%s %s", redact(event, self.secrets), redact(payload, self.secrets))


class UnconfiguredContainer:
    """配置未通过启动校验时的**降级装配**。

    只挂得起 ``/healthz``：业务端点一律 503 并带上缺失变量名。这与
    :func:`run` 的「缺变量即退出」不矛盾——常驻进程入口仍然拒绝启动，
    降级装配是为了让**已经跑起来**的实例（比如 systemd 重启后仍有人在
    curl）能说清自己差什么，而不是对着连接拒绝干瞪眼。
    """

    ready = False

    def __init__(self, report: StartupReport, *, log_path: str | Path | None = None) -> None:
        self.report = report
        self.config = None  # 类型上兼容 ServiceContainer；配置未通过时恒为 None
        self.secrets: tuple[str, ...] = ()
        self.log_path = Path(log_path) if log_path is not None else None
        self.log = build_logger(self.log_path)
        self.started_at = time.monotonic()
        self.log.error(
            "service.unconfigured missing=%s invalid=%s",
            ",".join(report.missing) or "-",
            ",".join(report.invalid) or "-",
        )

    def safe(self, event: object, **fields: Any) -> None:
        self.log.info("%s %s", redact(event), " ".join(f"{k}={v}" for k, v in fields.items()))


# --------------------------------------------------------------------------
# 一批对比 → 事件序列（同步可迭代，供 SSE 线程化取用）
# --------------------------------------------------------------------------
def _require_pair(raw: Any, index: int) -> dict[str, str]:
    if not isinstance(raw, dict):
        raise ValueError(f"pairs[{index}] 必须是对象")
    missing = [f for f in ("accession_no", "now_study_uid", "prior_study_uid") if not raw.get(f)]
    if missing:
        raise ValueError(f"pairs[{index}] 缺字段：{'、'.join(missing)}")
    return {f: str(raw.get(f) or "") for f in REQUEST_FIELDS}


def run_batch(container: ServiceContainer, pairs: list[dict[str, str]]) -> Iterator[tuple[str, Any]]:
    """把一批「本次 vs 历史」跑成 ``(事件名, data)`` 序列。

    这是 SSE 端点的**唯一**产出逻辑：产出即落库（主路径自带幂等写入），
    逐条 yield 出去，医师在界面上就能边收边看；某条失败折叠成 ``error``
    事件，批次继续；末尾补 ``done`` 带计数。
    """
    emitted = 0
    failed = 0
    for raw in pairs:
        try:
            spec = _require_pair(raw, 0)
        except ValueError as exc:
            raise ServiceNotReadyError(str(exc)) from exc
        try:
            # EMPI 收进来即包成句柄：EntityHandle 的 str/repr 恒为 ***，
            # 之后任何日志与异常文本都不可能带出原值
            request = {
                "accession_no": spec["accession_no"],
                "now_study_uid": spec["now_study_uid"],
                "prior_study_uid": spec["prior_study_uid"],
                "handle": EntityHandle(spec["empi"]),
                "prior_handle": EntityHandle(spec["prior_empi"] or spec["empi"]),
            }
            outcome = container.queue.submit(
                spec["accession_no"],
                lambda: container.graph.run(
                    request, container.registry, log_dir=container.config.tool_call_log_dir
                ),
            )
            graph_run = outcome.result
            if outcome.replayed or outcome.shared:
                # 复用/共享：本次没有再发 QIDO/WADO。日志要能让人一眼看出这条为什么
                # 这么快就出来了，否则「秒回」会被当成「没认真跑」
                container.safe(
                    "item.deduped",
                    accession_no=spec["accession_no"],
                    replayed=outcome.replayed,
                    shared=outcome.shared,
                    orchestrations=outcome.orchestrations,
                )
            item = graph_run.item
            if item is None:
                raise RuntimeError("主路径未产出差异条目")
            # 条目 ↔ 调用链绑定随条目一起落库：留痕已落盘，绑定不落库，界面
            # 展开时就没有「调了哪个工具」可显示——两者必须同一次运行产出。
            with container.store() as store:
                if graph_run.binding is not None:
                    persist_binding(store, graph_run.binding)
            emitted += 1
            container.safe(
                "item.emitted",
                accession_no=spec["accession_no"],
                item_id=item.item_id,
                verdict=item.verdict,
                delta_score=round(float(item.delta_score), 4),
                status=item.status,
            )
            yield EVENT_ITEM, public_item(item)
        except ServiceNotReadyError:
            raise
        except Exception as exc:  # 单条失败不掐断整批
            failed += 1
            message = redact(f"{type(exc).__name__}: {exc}", container.secrets)
            container.safe(
                "item.failed", accession_no=spec["accession_no"], stage="mainpath", message=message
            )
            yield EVENT_ERROR, {"accession_no": spec["accession_no"], "stage": "mainpath", "message": message}
    yield EVENT_DONE, {"emitted": emitted, "failed": failed}


# --------------------------------------------------------------------------
# 应用工厂
# --------------------------------------------------------------------------
def create_app(config: Config | None = None, *, log_path: str | Path | None = None,
                container: ServiceContainer | None = None):
    """装配 FastAPI 应用。``config`` 为 None 时从环境变量读（常驻进程的启动路径）。

    **环境变量不合格时降级而不抛异常**：只挂 ``/healthz``，业务端点一律 503
    并指名缺失的变量。常驻进程入口 :func:`run` 仍然拒绝启动——降级是为了让
    「已经跑起来但配置被改坏」的实例还能被人问出原因。
    """
    if container is None:
        report = probe_startup() if config is None else StartupReport(ready=True, config=config)
        container = (
            ServiceContainer(report.config, log_path=log_path, report=report)
            if report.ready
            else UnconfiguredContainer(report, log_path=log_path)
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        """常驻进程的启动钩子：把装配好的脱敏配置记一行，便于事后确认谁在跑。"""
        if container.ready:
            container.safe(
                "service.started",
                config=json.dumps(container.config.masked(), ensure_ascii=False),
                log_path=str(container.log_path),
            )
        else:
            container.safe("service.started.unconfigured", missing=",".join(container.report.missing))
        yield

    app = FastAPI(title=SERVICE_NAME, version=SERVICE_VERSION, lifespan=lifespan)
    app.state.container = container

    def health_report() -> tuple[dict[str, object], int]:
        return health_payload(
            container.report,
            service_name=SERVICE_NAME,
            service_version=SERVICE_VERSION,
            uptime_seconds=time.monotonic() - container.started_at,
        )

    def not_ready_guard() -> JSONResponse | None:
        """配置未通过时的统一挡板：503 + 缺失变量名。"""
        if container.ready:
            return None
        return JSONResponse(
            {
                "error": "服务未就绪，业务接口暂不可用",
                "missing_env": list(container.report.missing),
                "invalid_env": list(container.report.invalid),
                "see": "GET /healthz",
            },
            status_code=503,
        )

    @app.get("/healthz")
    def healthz() -> JSONResponse:
        """就绪状态。就绪 200、未就绪 503。

        **响应体只有布尔与版本**（外加缺失变量的**名字**）：端点地址、token、
        api_key 一律不出现，连掩码值也不给——``abcd********(len=52)`` 虽不是
        明文，仍足以让人认出是哪把钥匙。健康检查常挂在公网侧的监控页上，
        这里回显什么，就等于往外送什么。
        """
        payload, status = health_report()
        return JSONResponse(payload, status_code=status)

    if not UI_DIR.is_dir():  # 静态资源随包分发，缺失即装配失败，不静默降级
        raise RuntimeError(f"一屏三栏静态资源缺失：{UI_DIR}")
    app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index_page() -> HTMLResponse:
        """一屏三栏单页。左栏并排依据帧、中栏逐条结论、右栏调用链与复算信息。"""
        html = (UI_DIR / "index.html").read_text(encoding="utf-8")
        return HTMLResponse(html)

    @app.get("/ui/{name}", include_in_schema=False)
    def ui_asset(name: str) -> HTMLResponse:
        """按白名单取单个页面资源（供排障时单独打开 css/js 核对）。"""
        if name not in UI_FILES:
            return HTMLResponse("<h1>404</h1>", status_code=404)
        return HTMLResponse((UI_DIR / name).read_text(encoding="utf-8"))

    @app.get("/api/items")
    def list_items(accession_no: str, status: str | None = None) -> JSONResponse:
        """按检查号取条目与状态。响应体只含 :func:`public_item` 白名单字段。"""
        blocked = not_ready_guard()
        if blocked is not None:
            return blocked
        if not accession_no.strip():
            return JSONResponse({"error": "缺少检查号 accession_no"}, status_code=400)
        with container.store() as store:
            rows = [r for r in store.list_items() if str(r["accession_no"]) == accession_no]
            if status:
                rows = [r for r in rows if str(r["status"]) == status]
        container.safe("items.queried", accession_no=accession_no, count=len(rows), status=status or "")
        return JSONResponse({"accession_no": accession_no, "items": [public_item(r) for r in rows]})

    @app.get("/api/items/{item_id}/expand")
    def expand_item_route(item_id: str) -> JSONResponse:
        """条目展开：返回这条结论背后那串工具调用（工具名/入参摘要/依据帧/概率）。

        留痕按绑定上的幂等键回读；留痕文件缺失时**照常返回**并把对应调用标成
        「留痕缺失」，而不是 500——质控要看到的是「哪一段没查到」，而不是一个
        打不开的页面。
        """
        blocked = not_ready_guard()
        if blocked is not None:
            return blocked
        with container.store() as store:
            row = store.get_binding(item_id)
            if row is None:
                return JSONResponse(
                    {"error": f"条目 {item_id} 没有工具调用绑定", "item_id": item_id},
                    status_code=404,
                )
            # 展开要在**同一个** store 会话里做完：连接按操作开合，出上下文后
            # 再查条目会撞上已关闭的连接。
            chain = load_chain(container.config.tool_call_log_dir, str(row.get("idempotency_key", "")))
            payload = expand_from_store(store, item_id, chain=chain)
        container.safe(
            "item.expanded",
            item_id=item_id,
            calls=payload["call_count"],
            resolved=payload["resolved_call_count"],
            chain_available=payload["chain_available"],
        )
        return JSONResponse(payload)

    @app.post("/api/compare/stream")
    async def compare_stream(request: Request) -> Any:
        """跑一批对比并逐条推 SSE；全部完成后发 ``done``。

        **断线续接**：请求头 ``Last-Event-ID``（或请求体 ``last_event_id``）带上一轮
        收到的最后一个 ``id``，重连时只补发它之后的帧——既不重发也不丢帧。
        ``stream_id`` 默认按批次内容算（同一批重发即同一 id），客户端也可自带。
        """
        blocked = not_ready_guard()
        if blocked is not None:
            return blocked
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "请求体必须是 JSON"}, status_code=400)
        pairs = body.get("pairs") if isinstance(body, dict) else None
        if not isinstance(pairs, list) or not pairs:
            return JSONResponse({"error": "pairs 至少要一条"}, status_code=400)
        try:
            specs = [_require_pair(raw, i) for i, raw in enumerate(pairs)]
        except ValueError as exc:
            return JSONResponse({"error": redact(str(exc), container.secrets)}, status_code=400)

        last_event_id = parse_last_event_id(
            request.headers.get("last-event-id")
            if request.headers.get("last-event-id")
            else (body.get("last_event_id") if isinstance(body, dict) else None)
        )
        stream_id = ""
        if isinstance(body, dict):
            stream_id = str(body.get("stream_id") or "").strip()
        stream_id = stream_id or request.headers.get("x-stream-id", "") or batch_stream_id(specs)

        record, created = container.streams.open(
            stream_id,
            lambda: run_batch(container, specs),
            start_cursor=last_event_id,
        )
        container.safe(
            "stream.started" if created else "stream.resumed",
            batch=len(specs),
            stream_id=stream_id,
            last_event_id=last_event_id,
        )
        return StreamingResponse(
            iter_resume(
                record,
                start_cursor=last_event_id,
                idle_timeout=STREAM_IDLE_TIMEOUT_SECONDS,
                redact=lambda value: redact(value, container.secrets),
            ),
            media_type=SSE_MEDIA_TYPE,
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                # 端点按 X-Stream-Id / Last-Event-ID 认续接点
                "X-Stream-Id": stream_id,
                # 关掉 nginx 的响应缓冲，否则事件会被攒住，界面看不到「逐条」
                "X-Accel-Buffering": "no",
            },
        )

    return app


def run(*, host: str = "127.0.0.1", port: int = 8077, log_path: str | Path | None = None) -> None:
    """常驻服务入口。凭据经环境变量进入 :func:`cxrc.config.load_config`，不接受命令行传入。

    **启动即失败**：必需环境变量缺一个或取值非法，就在拉起 uvicorn **之前**
    逐条打印原因并以退出码 2 退出。不带着半套配置去 bind 端口——那样进程起来
    了、端口也占了，但每个请求都 503，看起来像「服务坏了」，其实是一行
    ``export`` 没写。
    """
    report = probe_startup()
    if not report.ready:
        sys.stderr.write(f"[cxrc] 启动校验未通过，共 {len(report.reason_lines())} 项：\n")
        for line in report.reason_lines():
            sys.stderr.write(f"[cxrc]   - {line}\n")
        sys.stderr.write("[cxrc] 凭据只从环境变量读取，不接受命令行传入。\n")
        raise SystemExit(2)

    import uvicorn

    uvicorn.run(
        create_app(config=report.config, log_path=log_path), host=host, port=port, log_level="info"
    )


if __name__ == "__main__":  # pragma: no cover
    run()