"""常驻服务的就绪判定与健康检查（task 45）。

三件事，各自独立可测：

1. **启动期配置校验**：必需环境变量缺一个就**启动失败**，并且**一次性把缺失
   项逐条列出来**（见 :func:`probe_startup`，由 :func:`cxrc.server.app.run`
   在拉起 uvicorn 之前调用）。逐条列而不是只报「配置有误」，是因为科室侧
   通常是一个 ``.env`` 管一串变量，运维改完得知道**还差哪几个**才能起服务。
2. **就绪判定**：``/healthz`` 同时看三样——本地库能不能写、必需变量齐不齐、
   三个出站面（PACS 读 / PACS 写 / EMR 随访文档）配没配。任一不满足即
   ``not_ready``，HTTP 503。
3. **不回显凭据**：响应体只有**布尔与版本**。端点地址、token、api_key 一律
   不出现——连掩码值也不给：``abcd********(len=52)`` 虽不是明文，仍足以让人
   认出是哪把钥匙，再去别处找剩下的部分。运维要核对配置对不对，看
   ``missing_env`` / ``invalid_env`` 的**变量名**就够了。

**为什么「库可写」要真去写一次**：SQLite 文件存在不等于能写——盘满、目录
只读、文件被锁都会让服务在**第一条对比落库时**才炸，而那时界面已经推了半屏
结论。健康检查提前 30 秒说「库不可写」，比事后翻日志有用。
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from ..config import Config, ConfigError, load_config
from ..state.concurrency import connect_sqlite
from ..state.db import ItemStore

__all__ = [
    "STATUS_NOT_READY",
    "STATUS_READY",
    "StartupReport",
    "health_payload",
    "probe_database",
    "probe_startup",
]

#: 响应体里的两态。取值即字面量：运维脚本 grep 得到，不靠猜。
STATUS_READY = "ready"
STATUS_NOT_READY = "not_ready"

#: 数据库探测结果的缓存秒数。健康检查常被 kubelet / 巡检脚本按秒级轮询，
#: 而探测会开连接并跑一次迁移——每次轮询都做一遍只会和跑批的写事务抢锁。
DB_PROBE_TTL_SECONDS = 5.0

#: 出站面清单：(响应键, 中文名, 从配置取端点与凭据的函数名)
#: 三个面各自独立：只配了读没配写，服务能跑但**不能写回**，这在质控场景里
#: 等于「结论出得来、落不回去」，必须在就绪状态里说清楚是哪一面缺。
OUTBOUND_TARGETS: tuple[tuple[str, str], ...] = (
    ("pacs_dicomweb_read", "PACS 影像读取"),
    ("pacs_dicomweb_write", "PACS 结构化报告写回"),
    ("emr_followup_doc", "EMR 随访文档"),
    ("model", "模型网关"),
)


# --------------------------------------------------------------------------
# 启动期配置校验
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class StartupReport:
    """启动期配置体检结果。

    ``config`` 为 None 表示**未通过**：此时 ``missing`` / ``invalid`` 至少有
    一项非空，装配层据此降级（只挂 ``/healthz``），而不是让整个进程起不来。
    """

    ready: bool
    missing: list[str] = field(default_factory=list)
    invalid: list[str] = field(default_factory=list)
    config: Config | None = None

    def reason_lines(self) -> list[str]:
        """逐条列出启动失败的原因（给 stderr / 运维工单用）。"""
        lines = [f"缺少必需环境变量 {name}" for name in self.missing]
        lines += [f"环境变量取值非法 {name}" for name in self.invalid]
        return lines


def probe_startup(env: Mapping[str, str] | None = None) -> StartupReport:
    """校验全部配置，返回启动期体检结果。

    与 :func:`cxrc.config.load_config` 同源（同一个 ``REQUIRED_ENV_VARS`` 真源），
    区别只在**不抛异常**：这里把「缺哪些」当成返回值，让 ``/healthz`` 能报。
    真要拉起常驻进程时，:func:`cxrc.server.app.run` 拿到 ``ready=False`` 会
    逐条打印并退出——启动期失败与健康检查降级共用这一份判定，不写两遍。
    """
    try:
        return StartupReport(ready=True, config=load_config(env))
    except ConfigError as exc:
        return StartupReport(ready=False, missing=list(exc.missing), invalid=list(exc.invalid))


# --------------------------------------------------------------------------
# 数据库就绪
# --------------------------------------------------------------------------
_DB_CACHE: dict[str, tuple[float, dict[str, object]]] = {}


def probe_database(
    db_path: str | Path, *, now: float | None = None, ttl: float = DB_PROBE_TTL_SECONDS
) -> dict[str, object]:
    """探测本地库：能不能开、开到什么版本、已存多少条目。

    「可写」是真的取一次写锁（``BEGIN IMMEDIATE``）再回滚——**不落任何数据**，
    但盘满 / 目录只读 / 库被独占锁住都会在这里抛出来。开库本身已经是一次真实
    写入：:class:`ItemStore` 会把库结构推到最新版本，所以「文件存在」与
    「服务能写」在这里是同一次判断，不靠推断。
    """
    key = str(db_path)
    stamp = time.monotonic() if now is None else now
    cached = _DB_CACHE.get(key)
    if cached is not None and stamp - cached[0] < ttl:
        return dict(cached[1])

    result: dict[str, object] = {
        "ready": False,
        "schema_version": None,
        "item_count": None,
        "table_count": None,
        "writable": False,
        "error": None,
    }
    try:
        with ItemStore(db_path) as store:
            versions = store.schema_versions()
            result["schema_version"] = int(versions[-1][0]) if versions else None
            result["item_count"] = int(store.count())
            result["table_count"] = len(store.table_names())
        conn: sqlite3.Connection = connect_sqlite(key)
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.rollback()
        finally:
            conn.close()
        result["writable"] = True
        result["ready"] = True
    except Exception as exc:  # 库坏了就是坏了，不该让健康检查自己 500
        result["error"] = f"{type(exc).__name__}: {exc}"
    _DB_CACHE[key] = (stamp, dict(result))
    return result


# --------------------------------------------------------------------------
# 出站配置（只回布尔）
# --------------------------------------------------------------------------
def _outbound_views(config: Config | None) -> dict[str, object]:
    """三个出站面 + 模型网关的配置态。**只给布尔与版本号**，不给地址与凭据。"""
    if config is None:
        return {
            key: {"label": label, "configured": False}
            for key, label in OUTBOUND_TARGETS
        }
    return {
        "pacs_dicomweb_read": {
            "label": OUTBOUND_TARGETS[0][1],
            "configured": bool(config.pacs_dicomweb_base_url and config.pacs_dicomweb_auth_token),
        },
        "pacs_dicomweb_write": {
            "label": OUTBOUND_TARGETS[1][1],
            "configured": bool(config.pacs_stow_base_url and config.pacs_stow_auth_token),
        },
        "emr_followup_doc": {
            "label": OUTBOUND_TARGETS[2][1],
            "configured": bool(
                config.emr_followup_doc_base_url and config.emr_followup_doc_token
            ),
        },
        "model": {
            "label": OUTBOUND_TARGETS[3][1],
            "configured": bool(
                config.model_base_url and config.model_api_key and config.model_name
            ),
            # 模型名与超时不是凭据：运维要靠它确认「跑的是哪把模型」，
            # 没有这两项就只能回机房问人。
            "model_name": config.model_name,
            "timeout_seconds": config.model_timeout_seconds,
            "max_retries": config.model_max_retries,
        },
    }


# --------------------------------------------------------------------------
# 响应体
# --------------------------------------------------------------------------
def health_payload(
    report: StartupReport,
    *,
    service_name: str = "放射科胸片前后对比质控",
    service_version: str = "0.1.0",
    uptime_seconds: float | None = None,
) -> tuple[dict[str, object], int]:
    """组装健康检查响应体，返回 ``(payload, http_status)``。

    未通过启动校验时**不探测数据库**：没配好环境变量的进程多半连库路径都没
    落定，去探它只会把真正的失败原因（缺哪个变量）淹没在一堆 IO 报错里。
    """
    database: dict[str, object]
    if report.ready and report.config is not None:
        database = probe_database(report.config.db_path)
    else:
        database = {
            "ready": False,
            "schema_version": None,
            "item_count": None,
            "table_count": None,
            "writable": False,
            "error": "配置未通过启动校验，未探测数据库",
        }

    payload: dict[str, object] = {
        "status": STATUS_READY,
        "service": {
            "name": service_name,
            "version": service_version,
            "uptime_seconds": round(float(uptime_seconds), 3) if uptime_seconds is not None else None,
        },
        "database": database,
        "outbound": _outbound_views(report.config),
        # 变量名不是凭据：指名道姓地告诉运维「还差 PACS_STOW_AUTH_TOKEN」，
        # 比只回一句「配置有误」有用得多。
        "missing_env": list(report.missing),
        "invalid_env": list(report.invalid),
    }

    outbound_ready = all(bool(view.get("configured")) for view in payload["outbound"].values())
    ready = report.ready and bool(database["ready"]) and outbound_ready
    payload["status"] = STATUS_READY if ready else STATUS_NOT_READY
    return payload, (200 if ready else 503)
