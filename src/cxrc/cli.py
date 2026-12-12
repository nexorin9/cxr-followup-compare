"""运维与排障命令行通道（task 46）。

**定位**：这条命令线**不是**日常入口。医师日常用浏览器那一屏（``cxrc.server``），
这里的三个子命令只解决三件运维侧的事——起服务前先看配置齐不齐、线上某条结论
能不能离线复算出同一个指纹、上线前想把一条对比整个跑一遍但**不许碰对端**。
把它们放在一起是因为三者共用同一条纪律：

1. **凭据只从环境变量读**。命令行参数里**没有** ``--token`` / ``--api-key`` 这类
   位置——历史上每次加了这种参数，都会有人在 shell history 和进程列表里留下真
   钥匙。本模块的所有子命令都不接受凭据参数，读不到就是 :data:`EXIT_NOT_READY`。
2. **输出摘要不含凭据、不含患者身份**。自由文本统一过
   :func:`~cxrc.agent.faults.mask_text`（抹凭据原文）与
   :func:`~cxrc.server.app.redact` 口径一致的 ``Authorization`` 头；条目只打印
   :class:`~cxrc.compare.delta.DifferenceItem` 上的业务字段，EMPI 原值在
   :class:`~cxrc.matching.identity.EntityHandle` 里就已经不可 repr 了。
3. **退出码与 stdout 是给脚本看的**，不给人看。取值集中在 :data:`EXIT_CODES`
   一处，巡检脚本 ``grep`` 退出码即可，不必解析中文输出。同理，带 ``--json``
   时**日志行走 stderr、stdout 只留一个 JSON 对象**——否则运维脚本
   ``cxrc healthcheck --json | jq`` 会在第一行就报错。

三个子命令
----------

``healthcheck``
    配置体检 + 本地库可写性探测 + 四个出站面的配置态，输出与 ``/healthz`` **同一个**
    :func:`~cxrc.server.health.health_payload`（不另写一份口径，免得两边说法不一）。
    库探测会真取一次写锁（``BEGIN IMMEDIATE`` 后回滚），所以盘满、目录只读会在这里
    报出来，而不是等第一条对比落库时才炸。

``recompute``
    按幂等键回读 ``logs/tool_calls_<摘要>.json``，由留痕**重算**调用链指纹，
    并与文件里记录的指纹、与 ``--fingerprint`` 传入的在线指纹三方比对。
    这是事后审计「这次算的和上次是不是同一串」的办法，**不重新跑对比**——
    重新跑会受 PACS 侧数据变动影响，指纹就不再可比了。

``dry-run``
    跑完整编排（QIDO 取序列 → 四键绑定 → WADO 取帧 → 窗归一 → 差异条目），
    接着把结论编成 SR 与随访文档报文，然后**停在出站之前**。
    「停在出站之前」不是靠自觉：这条分支只调用
    :func:`~cxrc.dicomweb.stow.build_stow_request` 与
    :func:`~cxrc.writeback.payload.build_request` 这两个**纯函数**（构造出站请求与
    报文，不发一个字节），全程不构造 :class:`~cxrc.dicomweb.stow.StowClient` 与
    :class:`~cxrc.writeback.followup.FollowupDocClient`——没有客户端就没有连接，
    也就没有「演练顺手把 SR 真推回 PACS」这种事。
    跑批落库写在**临时库**（默认 ``<DB_PATH>.dryrun``）里，不碰生产台账。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence, TextIO

from .agent.faults import mask_text
from .agent.graph import CompareGraph, make_mainpath_pair
from .agent.toolcall_log import replay_check
from .agent.tools import ToolRegistry
from .config import Config
from .dicomweb.stow import build_stow_request
from .matching.identity import EntityHandle
from .sr.tid1500 import encode_measurement_report
from .state.db import ItemStore
from .writeback.payload import build_request

__all__ = ["EXIT_CODES", "EXIT_FAILED", "EXIT_MISMATCH", "EXIT_MISSING", "EXIT_NOT_READY", "EXIT_OK", "main"]

# ---- 退出码（全模块唯一真源，脚本按值判断，不解析输出文本）------------------
#: 正常完成。healthcheck 的「就绪」、dry-run 的「跑通并确认零出站」都是它。
EXIT_OK = 0
#: 参数用法错（argparse 自己也用 2，口径一致）。
EXIT_USAGE = 2
#: 配置不齐或非法——与常驻服务 :func:`cxrc.server.app.run` 的退出码同值，
#: 这样 systemd 与巡检脚本两边的判断写法是同一个。
EXIT_NOT_READY = 3
#: recompute：留痕自身自洽，但与传入的在线指纹不一致（结论链变了）。
EXIT_MISMATCH = 4
#: recompute：留痕文件不存在（键算错、目录指错、或这次跑根本没落留痕）。
EXIT_MISSING = 5
#: dry-run：编排本体失败（配对不上、影像取不到、对比抛错）。
EXIT_FAILED = 6

#: 全部退出码 → 中文含义，供 ``--help`` 与交班说明引用。
EXIT_CODES: dict[int, str] = {
    EXIT_OK: "正常完成",
    EXIT_USAGE: "参数用法错",
    EXIT_NOT_READY: "配置不齐或非法，未执行",
    EXIT_MISMATCH: "调用链指纹与传入值不一致",
    EXIT_MISSING: "留痕文件不存在",
    EXIT_FAILED: "编排本体失败",
}


def _log_stream(args: argparse.Namespace, out: TextIO, err: TextIO) -> TextIO:
    """日志去哪儿：``--json`` 时走 stderr，否则走 stdout。

    带 ``--json`` 的调用方多半是脚本（``| jq``、``grep 退出码``），stdout 上多
    一行时间戳就足以让它解析失败。日志一行都不少，只是换个流——人眼排查时
    ``2>&1`` 仍然看得到全部。
    """
    return err if getattr(args, "json", False) else out


#: 后缀：dry-run 默认的临时库名后缀。生产台账一个字节都不动。
DRYRUN_DB_SUFFIX = ".dryrun"


# --------------------------------------------------------------------------
# 统一日志口径
# --------------------------------------------------------------------------
def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def emit(stream: TextIO, command: str, event: str, **fields: Any) -> None:
    """一行一条记录：``时间 | 命令 | 事件 | k=v ...``。

    **所有自由文本都过 :func:`mask_text`**——运维最常做的事就是把这段输出贴进
    工单，贴之前不该再手工删一遍 token。
    """
    parts = [f"{k}={mask_text(str(v), _ACTIVE_SECRETS)}" for k, v in fields.items()]
    tail = " ".join(parts)
    stream.write(f"{_now()} | {command} | {event}" + (f" | {tail}" if tail else "") + "\n")


#: 本次运行的凭据原文清单。由 :func:`_load_config_or_exit` 从环境变量读出后登记，
#: 供 :func:`emit` 与摘要打印统一脱敏。**不作为命令行参数**（见模块 docstring）。
_ACTIVE_SECRETS: tuple[str, ...] = ()


def _secrets_of(config: Config) -> tuple[str, ...]:
    return tuple(
        s
        for s in (
            config.pacs_dicomweb_auth_token,
            config.pacs_stow_auth_token,
            config.emr_followup_doc_token,
            config.model_api_key,
        )
        if s
    )


# --------------------------------------------------------------------------
# healthcheck
# --------------------------------------------------------------------------
def _cmd_healthcheck(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    """配置体检 + 库可写性 + 出站面配置态。输出与 ``/healthz`` 同源。"""
    from .server.health import health_payload, probe_startup

    log = _log_stream(args, out, err)
    report = probe_startup()
    if report.config is not None:
        globals()["_ACTIVE_SECRETS"] = _secrets_of(report.config)

    payload, http_status = health_payload(report)
    if args.json:
        out.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    else:
        for line in report.reason_lines():
            emit(log, "healthcheck", "原因", 说明=line)
        database = payload["database"]  # type: ignore[index]
        emit(
            log,
            "healthcheck",
            "本地库",
            可写=database["writable"],
            库结构版本=database["schema_version"],
            表数=database["table_count"],
            条目数=database["item_count"],
            错误=database["error"] or "-",
        )
        for key, view in payload["outbound"].items():  # type: ignore[union-attr]
            emit(log, "healthcheck", "出站面", 面=view["label"], 已配置=view["configured"])
        emit(log, "healthcheck", "结论", 状态=payload["status"], http_status=http_status)

    return EXIT_OK if payload["status"] == "ready" else EXIT_NOT_READY


# --------------------------------------------------------------------------
# recompute
# --------------------------------------------------------------------------
def _cmd_recompute(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    """按幂等键回读留痕并重算指纹；可选与在线指纹比对。"""
    log = _log_stream(args, out, err)
    directory = Path(args.log_dir) if args.log_dir else None
    if directory is None:
        from .config import load_config
        from .config import ConfigError

        try:
            directory = Path(load_config().tool_call_log_dir)
        except ConfigError as exc:
            emit(log, "recompute", "未执行", 原因=str(exc))
            return EXIT_NOT_READY

    check = replay_check(directory, args.idempotency_key, args.fingerprint or None)
    summary = check.summary()
    if args.json:
        out.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    else:
        emit(
            log,
            "recompute",
            "复算",
            目录=str(directory),
            找到留痕=check.found,
            留痕条数=check.entry_count,
            记录指纹=check.recorded_fingerprint or "-",
            重算指纹=check.recomputed_fingerprint or "-",
            自洽=check.self_consistent,
        )
        if args.fingerprint:
            emit(log, "recompute", "比对", 在线指纹=args.fingerprint, 一致=check.compare(args.fingerprint))

    if not check.found:
        emit(log, "recompute", "结论", 状态="未找到留痕", 退出码=EXIT_MISSING)
        return EXIT_MISSING
    if not check.self_consistent:
        emit(log, "recompute", "结论", 状态="留痕被改过（自洽性失败）", 退出码=EXIT_MISMATCH)
        return EXIT_MISMATCH
    if args.fingerprint and not check.compare(args.fingerprint):
        emit(log, "recompute", "结论", 状态="与在线指纹不一致", 退出码=EXIT_MISMATCH)
        return EXIT_MISMATCH
    emit(log, "recompute", "结论", 状态="一致", 退出码=EXIT_OK)
    return EXIT_OK


# --------------------------------------------------------------------------
# dry-run
# --------------------------------------------------------------------------
def _cmd_dry_run(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    """跑完整编排与编码，停在出站之前；出站写调用恒为 0。"""
    from .server.health import probe_startup

    log = _log_stream(args, out, err)
    report = probe_startup()
    if not report.ready or report.config is None:
        for line in report.reason_lines():
            emit(log, "dry-run", "未执行", 原因=line)
        return EXIT_NOT_READY
    config = report.config
    globals()["_ACTIVE_SECRETS"] = _secrets_of(config)

    db_path = args.db_path or f"{config.db_path}{DRYRUN_DB_SUFFIX}"
    log_dir = args.log_dir or config.tool_call_log_dir

    # EMPI 原值只活在本函数这一层的 EntityHandle 里，不进日志、不进报文。
    request = {
        "accession_no": args.accession_no,
        "now_study_uid": args.now_study_uid,
        "prior_study_uid": args.prior_study_uid,
        "handle": EntityHandle(args.empi),
        "prior_handle": EntityHandle(args.prior_empi or args.empi),
    }

    emit(log, "dry-run", "开始", 检查号=args.accession_no, 临时库=db_path, 留痕目录=str(log_dir))

    store = ItemStore(db_path)
    try:
        graph = CompareGraph(pair=make_mainpath_pair(config, store=store))
        run = graph.run(
            request,
            ToolRegistry(),
            log_dir=log_dir,
            secrets=_ACTIVE_SECRETS,
        )
        item = run.item
        if item is None:
            emit(log, "dry-run", "结论", 状态="主路径未产出差异条目", 退出码=EXIT_FAILED)
            return EXIT_FAILED

        # ---- 编码：两份出站报文都在这里成形，但**只成形、不发送** ----
        sr = encode_measurement_report(
            item,
            description=item.summary,
            verdict=item.verdict,
            trigger_text=f"{args.now_study_uid} vs {args.prior_study_uid}",
        )
        # build_stow_request 是纯函数：构造 multipart/related 与请求头，不开连接。
        stow_request = build_stow_request(item.now_study_uid, sr)
        # build_request 同样纯：过护栏 + 扫身份，返回待发报文对象。
        followup = build_request(
            idempotency_key=item.idempotency_key,
            study_instance_uid=item.now_study_uid,
            entries=[item],
            accession_no=item.accession_no,
            confirmed_by="dry-run",
            confirmed_at=_now(),
        )
    except Exception as exc:  # 演练失败也要说清是哪一步
        emit(log, "dry-run", "失败", 阶段="编排或编码", 错误=f"{type(exc).__name__}: {exc}", 退出码=EXIT_FAILED)
        return EXIT_FAILED
    finally:
        store.close()

    fingerprint = run.ledger.fingerprint()
    summary = {
        "条目": item.item_id,
        "幂等键": item.idempotency_key,
        "结论": item.verdict,
        "结论说明": item.summary,
        "条目状态": item.status,
        "变化像素占比": round(float(item.changed_pixel_ratio), 6),
        "差异强度": round(float(item.delta_score), 6),
        "调用链指纹": fingerprint,
        "留痕文件": str(run.log_path) if run.log_path else "",
        "SR实例UID": str(sr.SOPInstanceUID),
        "STOW路径": stow_request.url,
        "STOW报文字节": len(stow_request.body),
        "随访文档幂等键": followup.idempotency_key,
        "随访条目数": len(followup.entries),
        "出站写调用": 0,
        "临时库": db_path,
    }
    if args.json:
        out.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    else:
        for key, value in summary.items():
            emit(log, "dry-run", "结果", 项=key, 值=value)

    emit(
        log,
        "dry-run",
        "结论",
        状态="跑通且未写回",
        说明="未构造任何写回 HTTP 客户端，PACS 与 EMR 出站写调用为 0",
        退出码=EXIT_OK,
    )
    return EXIT_OK


# --------------------------------------------------------------------------
# 参数解析与分派
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cxrc",
        description="放射科胸片前后对比质控 · 运维与排障通道（日常用浏览器那一屏）",
        epilog="退出码：" + "；".join(f"{code}={text}" for code, text in EXIT_CODES.items()),
    )
    subs = parser.add_subparsers(dest="command", required=True)

    health = subs.add_parser("healthcheck", help="配置体检与本地库可写性探测")
    health.add_argument("--json", action="store_true", help="输出与 /healthz 同构的 JSON")
    health.set_defaults(func=_cmd_healthcheck)

    recompute = subs.add_parser("recompute", help="按幂等键离线复算调用链指纹")
    recompute.add_argument("--idempotency-key", required=True, help="留痕对应的幂等键")
    recompute.add_argument("--log-dir", default="", help="留痕目录，默认取 TOOL_CALL_LOG_DIR")
    recompute.add_argument(
        "--fingerprint", default="", help="在线指纹；给了就三方比对（留痕自洽 + 与之相符）"
    )
    recompute.add_argument("--json", action="store_true")
    recompute.set_defaults(func=_cmd_recompute)

    dry = subs.add_parser("dry-run", help="跑完整编排与编码，停在出站之前（零写调用）")
    dry.add_argument("--accession-no", required=True, help="本次检查号")
    dry.add_argument("--now-study-uid", required=True, help="本次检查 Study Instance UID")
    dry.add_argument("--prior-study-uid", required=True, help="历史检查 Study Instance UID")
    dry.add_argument("--empi", required=True, help="本次实体标识（只在本进程内绑定用，不落盘）")
    dry.add_argument("--prior-empi", default="", help="历史实体标识，默认同本次")
    dry.add_argument("--db-path", default="", help=f"临时库路径，默认 DB_PATH{DRYRUN_DB_SUFFIX}")
    dry.add_argument("--log-dir", default="", help="留痕目录，默认取 TOOL_CALL_LOG_DIR")
    dry.add_argument("--json", action="store_true")
    dry.set_defaults(func=_cmd_dry_run)

    return parser


def main(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None,
         stderr: TextIO | None = None) -> int:
    """命令入口。返回退出码而不是 ``sys.exit``——测试直接调它即可。"""
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args, out, err))
    except SystemExit:  # argparse 的用法错自带退出码，语义一致，直接放行
        raise
    except Exception as exc:  # 运维命令不该把 traceback 甩到人脸上，但要留住类型名
        emit(err, args.command, "未捕获异常", 错误=f"{type(exc).__name__}: {exc}", 退出码=EXIT_FAILED)
        return EXIT_FAILED


if __name__ == "__main__":  # pragma: no cover - 进程入口
    raise SystemExit(main())