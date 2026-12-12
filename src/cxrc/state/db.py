"""最小 SQLite 状态存储。

落库的只有「对比结论本身」：谁能复核、复核前是什么状态、幂等键是什么。

**没有 PatientID 列，也不允许有**——患者身份只以内存句柄参与配对，
落库一律用 StudyInstanceUID / SeriesInstanceUID / 检查号。
真实建表语句在本文件内是唯一出处；后续任务新增表时同样不得引入
患者身份列（测试会以 `PRAGMA table_info` 逐列核对）。
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

from ..compare.delta import DifferenceItem
from ..dicomweb.stow import STOW_ACCEPTED, STOW_DUPLICATE, STOW_STORED
from .concurrency import connect_sqlite, retry_on_busy

#: 台账里代表「这份 SR 确实写进 PACS」的结果码（200 已入账 / 202 已受理 /
#: 409 对端判重）。台账出现它们就等于结论已落定，同幂等键的第二次请求必须
#: 出站 0 次——所以这张表既是对端事实，也是幂等拦截的判据。
#:
#: 凭据位不足（401）、无写权限（403）、报文被拒（400）、对端故障（5xx）**不算**：
#: 它们记的是「这一次没写成」。这一行不能把结论钉死成终局——凭据补齐后还得
#: 能写成功，否则一次 401 就让这条结论再也拿不到「重试」入口。
SETTLED_RESULT_CODES: frozenset[str] = frozenset(
    {STOW_STORED, STOW_ACCEPTED, STOW_DUPLICATE}
)

#: 同一幂等键上对端消息的累计长度上限。前一次失败的对端原文必须留着，
#: 但台账不是日志归档，不允许被反复重试撑成无上限的长文本。
PEER_MESSAGE_LIMIT = 400

#: 本任务最窄主路径只需要一张表；后续任务按状态机需要再加列/加表
#: 基础建表语句（迁移版本 1 的内容本体）。写回失败表拆成独立常量
#: `WRITEBACK_FAILURE_DDL` 再拼回 `SCHEMA`，好让迁移版本 4 能单独补建它。
_BASE_SCHEMA = """
CREATE TABLE IF NOT EXISTS difference_item (
    item_id             TEXT PRIMARY KEY,
    idempotency_key     TEXT NOT NULL UNIQUE,
    accession_no        TEXT NOT NULL,
    now_study_uid       TEXT NOT NULL,
    now_series_uid      TEXT NOT NULL,
    now_sop_uid         TEXT NOT NULL,
    prior_study_uid     TEXT NOT NULL,
    prior_series_uid    TEXT NOT NULL,
    prior_sop_uid       TEXT NOT NULL,
    window_center       REAL NOT NULL,
    window_width        REAL NOT NULL,
    changed_pixel_ratio REAL NOT NULL,
    delta_score         REAL NOT NULL,
    verdict             TEXT NOT NULL,
    summary             TEXT NOT NULL,
    status              TEXT NOT NULL,
    created_at          TEXT NOT NULL DEFAULT '',
    reason_codes        TEXT NOT NULL DEFAULT '',
    reason_text         TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_item_status ON difference_item(status);
CREATE INDEX IF NOT EXISTS idx_item_accession ON difference_item(accession_no);

CREATE TABLE IF NOT EXISTS guardrail_audit (
    audit_id           TEXT PRIMARY KEY,
    item_id            TEXT NOT NULL DEFAULT '',
    rule_ids           TEXT NOT NULL,
    rule_labels        TEXT NOT NULL,
    matched_terms      TEXT NOT NULL,
    original_verdict   TEXT NOT NULL,
    fallback_verdict   TEXT NOT NULL,
    original_excerpt   TEXT NOT NULL DEFAULT '',
    final_description  TEXT NOT NULL DEFAULT '',
    created_at         TEXT NOT NULL DEFAULT '',
    matched_spans      TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_guardrail_item ON guardrail_audit(item_id);

CREATE TABLE IF NOT EXISTS state_transition_log (
    log_id        TEXT PRIMARY KEY,
    item_id       TEXT NOT NULL,
    from_status   TEXT NOT NULL,
    to_status     TEXT NOT NULL,
    reason        TEXT NOT NULL DEFAULT '',
    actor         TEXT NOT NULL DEFAULT '',
    created_at    TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_transition_item ON state_transition_log(item_id, created_at);

-- 医师确认留痕：确认 / 改写 / 否掉三个动作逐条落一行。
-- 改写同时保存 `original_summary`（模型原文）与 `final_summary`（医师改写后），
-- 复核时能一眼看出「机器说的」和「医师最终签的字」差在哪。
-- 同样**不含任何患者身份列**：只有条目 id、动作、文本与署名人。
CREATE TABLE IF NOT EXISTS confirmation_record (
    confirm_id       TEXT PRIMARY KEY,
    item_id          TEXT NOT NULL,
    action           TEXT NOT NULL,
    original_summary TEXT NOT NULL DEFAULT '',
    final_summary    TEXT NOT NULL DEFAULT '',
    actor            TEXT NOT NULL DEFAULT '',
    reason           TEXT NOT NULL DEFAULT '',
    created_at       TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_confirmation_item ON confirmation_record(item_id, created_at);

-- 写回台账：幂等唯一约束落在这里。同一个 idempotency_key 只允许有一行，
-- 第二次写回请求在 INSERT 之前就被 find_writeback() 拦下，绝不二次出站。
CREATE TABLE IF NOT EXISTS writeback_ledger (
    write_id          TEXT PRIMARY KEY,
    idempotency_key   TEXT NOT NULL UNIQUE,
    item_id           TEXT NOT NULL,
    study_instance_uid TEXT NOT NULL,
    sop_instance_uid  TEXT NOT NULL,
    result_code       TEXT NOT NULL,
    http_status       INTEGER,
    outbound_attempts INTEGER NOT NULL DEFAULT 0,
    -- 回执两列：对端应答原文（截断后）与回执落库时间。PACS 报「已存在」与报
    -- 「不允许写入」是两回事，信息科排障时只能看到 result_code 是看不出差别的。
    peer_message      TEXT NOT NULL DEFAULT '',
    receipted_at      TEXT NOT NULL DEFAULT '',
    confirmed_by      TEXT NOT NULL DEFAULT '',
    confirmed_at      TEXT NOT NULL DEFAULT '',
    written_at        TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_writeback_item ON writeback_ledger(item_id);

-- 模型调用审计：每次出站推理调用一行，成功与失败都记。
-- 只有 api_key_masked（掩码前缀），**没有 api_key 明文列**；端点只存主机名，
-- 不存路径、不存查询串。逐列核对见 tests/test_model_gateway.py。
CREATE TABLE IF NOT EXISTS model_call_audit (
    call_id           TEXT PRIMARY KEY,
    item_id           TEXT NOT NULL DEFAULT '',
    idempotency_key   TEXT NOT NULL DEFAULT '',
    protocol          TEXT NOT NULL DEFAULT '',
    endpoint_host     TEXT NOT NULL DEFAULT '',
    model_name        TEXT NOT NULL DEFAULT '',
    api_key_masked    TEXT NOT NULL DEFAULT '',
    status            TEXT NOT NULL,
    error_kind        TEXT NOT NULL DEFAULT '',
    attempts          INTEGER NOT NULL DEFAULT 0,
    duration_ms       REAL NOT NULL DEFAULT 0,
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens      INTEGER NOT NULL DEFAULT 0,
    created_at        TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_model_call_item ON model_call_audit(item_id, created_at);

-- 条目 ↔ 工具调用链绑定：一条差异条目对应一串工具调用记录 id。
-- tool_call_ids 存 JSON 数组文本（按声明顺序，不按到达顺序）；inference_ms 是
-- 本条目那串调用的耗时合计（毫秒），供界面显示推理耗时。
-- **没有患者身份列**：绑定只认 item_id / idempotency_key / 调用 id。
CREATE TABLE IF NOT EXISTS item_tool_binding (
    item_id           TEXT PRIMARY KEY,
    idempotency_key   TEXT NOT NULL DEFAULT '',
    tool_call_ids     TEXT NOT NULL DEFAULT '[]',
    tool_names        TEXT NOT NULL DEFAULT '[]',
    inference_ms      REAL NOT NULL DEFAULT 0,
    call_count        INTEGER NOT NULL DEFAULT 0,
    chain_fingerprint TEXT NOT NULL DEFAULT '',
    created_at        TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_binding_key ON item_tool_binding(idempotency_key);
"""

#: 写回失败留痕表（迁移版本 4）。一次写回**没有**成功时，把失败原因、HTTP 响应码
#: 与回退后的条目状态逐次留一行。它与 writeback_ledger 的分工是：
#:   · writeback_ledger 记「这次出站的结果码是什么」（成功也记一行）；
#:   · writeback_failure 只记失败，专供「失败原因 + 响应码」这一组口径查询。
#: 不把它塞进 state_transition_log —— 回退到「待医师确认」在多数失败分支里
#: **没有发生状态变化**（条目本来就在待确认），写成自跃迁会污染状态轨迹，
#: 并让按轨迹重建历史的 validate_chain 直接抛错。
WRITEBACK_FAILURE_DDL = """
CREATE TABLE IF NOT EXISTS writeback_failure (
    failure_id        TEXT PRIMARY KEY,
    item_id           TEXT NOT NULL,
    idempotency_key   TEXT NOT NULL DEFAULT '',
    study_instance_uid TEXT NOT NULL DEFAULT '',
    result_code       TEXT NOT NULL,
    http_status       INTEGER,
    peer_message      TEXT NOT NULL DEFAULT '',
    outbound_attempts INTEGER NOT NULL DEFAULT 0,
    retryable         INTEGER NOT NULL DEFAULT 0,
    item_status_before TEXT NOT NULL DEFAULT '',
    item_status_after  TEXT NOT NULL DEFAULT '',
    rolled_back       INTEGER NOT NULL DEFAULT 0,
    created_at        TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_writeback_failure_item ON writeback_failure(item_id, created_at);
"""

#: 完整建库语句：基础表 + 写回失败表。新库建库即带上全部结构。
SCHEMA = _BASE_SCHEMA + WRITEBACK_FAILURE_DDL

#: 迁移版本表。向前迁移的唯一台账：每个版本一行，落库即代表「这批 DDL 已在库里」。
#: 只有这张版本表**允许**带 version / applied_at 这类工程列，因为它描述的是
#: 库结构本身的演进，而不是任何一条业务结论——患者身份自检扫描时它同样过关。
MIGRATION_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS schema_version (
    version    INTEGER PRIMARY KEY,
    name       TEXT NOT NULL,
    applied_at TEXT NOT NULL DEFAULT ''
);
"""

#: 迁移版本表名（自检与测试按名取用，不写散字面量）。
MIGRATION_TABLE = "schema_version"

#: 严禁出现的列名（小写比对）
FORBIDDEN_COLUMNS = frozenset(
    {"patientid", "patient_id", "patientname", "patient_name", "empi", "patientbirthdate"}
)

#: 调用元数据里同样禁止出现的键名（凭据明文与端点全路径）。
#: ``api_key_masked`` / ``endpoint_host`` 是**允许**的掩码形态，不在其列。
_FORBIDDEN_META_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "access_token",
        "authorization",
        "auth_token",
        "token",
        "base_url",
        "endpoint_url",
        "completions_url",
    }
)


def _exec(conn: sqlite3.Connection, sql: str) -> None:
    conn.executescript(sql)


def _add_column(
    conn: sqlite3.Connection, table: str, column: str, decl: str
) -> bool:
    """缺列才补列。返回 True 表示本次真的补了，False 表示已在库里。"""
    existing = {str(r["name"]) for r in conn.execute(f"PRAGMA table_info({table})")}
    if column in existing:
        return False
    conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
    return True


#: 建表语句带不上、只能 ALTER 的列（老库补列）。与 `SCHEMA` 的列声明保持一致：
#: 迁移版本 2 负责补一次，`_self_heal` 每次开库再兜一次——库被人手改过之后
#: 仍然启动即补齐，不因为「版本号已记过」就漏列。
_ADDED_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("guardrail_audit", "matched_spans", "TEXT NOT NULL DEFAULT ''"),
    ("writeback_ledger", "peer_message", "TEXT NOT NULL DEFAULT ''"),
    ("writeback_ledger", "receipted_at", "TEXT NOT NULL DEFAULT ''"),
    # 条目上的「无法判定」原因码与其中文说明：界面高亮与台账导出共用，
    # 列名与 DifferenceItem 字段一致（confirmation.py 按列名整体还原对象）。
    ("difference_item", "reason_codes", "TEXT NOT NULL DEFAULT ''"),
    ("difference_item", "reason_text", "TEXT NOT NULL DEFAULT ''"),
)


def _ensure_columns(conn: sqlite3.Connection) -> None:
    """逐列核对 `PRAGMA table_info` 后补列，缺哪个补哪个。"""
    for table, column, decl in _ADDED_COLUMNS:
        _add_column(conn, table, column, decl)


#: 三条查询主路径的显式索引：按检查号捞条目、按状态捞待办、按幂等键查重。
#: `idempotency_key` 虽有 UNIQUE 约束自带隐式索引，仍显式建一条命名索引，
#: 排障时 `sqlite3 .indexes` 能一眼看到幂等键这条。
LOOKUP_INDEX_DDL = """
CREATE INDEX IF NOT EXISTS idx_item_accession ON difference_item(accession_no);
CREATE INDEX IF NOT EXISTS idx_item_status ON difference_item(status);
CREATE INDEX IF NOT EXISTS idx_item_idempotency ON difference_item(idempotency_key);
CREATE INDEX IF NOT EXISTS idx_transition_to ON state_transition_log(to_status, created_at);
CREATE INDEX IF NOT EXISTS idx_writeback_key ON writeback_ledger(idempotency_key);
CREATE INDEX IF NOT EXISTS idx_writeback_failure_key ON writeback_failure(idempotency_key);
CREATE INDEX IF NOT EXISTS idx_model_call_key ON model_call_audit(idempotency_key, created_at);
"""


def _self_heal(conn: sqlite3.Connection) -> None:
    """开库兜底：把库结构重新对齐到本文件声明的样子。

    三段动作全是幂等的（`IF NOT EXISTS` / 逐列核对），所以每次开库跑一遍
    不会留下痕迹；它兜的是「版本表说升过了、但结构其实没跟上」的情况——
    比如运维手工删过表、换了更老的库文件来启动。
    """
    _exec(conn, SCHEMA)
    _ensure_columns(conn)
    _exec(conn, LOOKUP_INDEX_DDL)


class Migration:
    """一步向前迁移：版本号 + 名字 + 一组可重复执行的 DDL 动作。

    动作本身必须是幂等的（`CREATE ... IF NOT EXISTS` 或逐列核对后补列），
    这样即便版本表被外部改动过导致同一步骤重放，结构也不会被二次改写。
    """

    __slots__ = ("version", "name", "steps")

    def __init__(
        self, version: int, name: str, steps: tuple[Callable[[sqlite3.Connection], None], ...]
    ) -> None:
        self.version = version
        self.name = name
        self.steps = steps

    def apply(self, conn: sqlite3.Connection) -> None:
        for step in self.steps:
            step(conn)


#: 向前迁移序列，只增不改：已经发出去的版本号与步骤一律不再改动，
#: 新增能力从末尾追加新版本。这样老库升级路径可复现、可对账。
MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        1,
        "base_schema",
        (
            # 基础六类表：条目 / 状态迁移 / 调用链索引 / 确认 / 回执 / 审计。
            lambda conn: _exec(conn, SCHEMA),
        ),
    ),
    Migration(
        2,
        "audit_payload_columns",
        (
            # 审计与回执的原文补充列（老库补列，新库由建表语句直接带上）。
            lambda conn: _ensure_columns(conn),
        ),
    ),
    Migration(
        3,
        "lookup_indexes",
        (
            # 检查号 / 状态 / 幂等键三条查询主路径的显式索引。
            lambda conn: _exec(conn, LOOKUP_INDEX_DDL),
        ),
    ),
    Migration(
        4,
        "writeback_failure_table",
        (
            # 写回失败留痕表（失败原因 + HTTP 响应码 + 回退后状态）。老库由这一步
            # 补建，新库在建表语句里直接带上；两者都用 IF NOT EXISTS，重放安全。
            lambda conn: _exec(conn, WRITEBACK_FAILURE_DDL),
        ),
    ),
    Migration(
        5,
        "item_reason_codes",
        (
            # 条目表补「无法判定」原因码两列（老库补列，新库建表语句直接带上）。
            # 过去判不了的条目只留一句中文摘要，医师看不出卡在哪一层；原因码落库
            # 后界面高亮、台账导出、回写载荷三处共用同一份口径。
            lambda conn: _ensure_columns(conn),
        ),
    ),
)

#: 目标版本号（= 最后一步迁移的版本）。
SCHEMA_VERSION: int = MIGRATIONS[-1].version


def current_version(conn: sqlite3.Connection) -> int:
    """库里已落地的最高版本号；空库为 0。"""
    conn.executescript(MIGRATION_TABLE_DDL)
    row = conn.execute(f"SELECT MAX(version) FROM {MIGRATION_TABLE}").fetchone()
    return int(row[0] or 0)


def apply_migrations(conn: sqlite3.Connection) -> list[int]:
    """把库升到 `SCHEMA_VERSION`。返回本次真正执行的版本号列表。

    幂等：已记录的版本整步跳过；未记录的版本按序执行后写一行版本记录；
    最后再跑一遍 `_self_heal` 兜底（同样幂等）。同一连接连跑两次，第二次
    返回空列表，库结构与版本表内容都不再变化。
    """
    conn.executescript(MIGRATION_TABLE_DDL)
    applied = {
        int(r["version"])
        for r in conn.execute(f"SELECT version FROM {MIGRATION_TABLE}")
    }
    done: list[int] = []
    for migration in MIGRATIONS:
        if migration.version in applied:
            continue
        migration.apply(conn)
        conn.execute(
            f"INSERT OR REPLACE INTO {MIGRATION_TABLE} (version, name, applied_at)"
            " VALUES (?, ?, ?)",
            (migration.version, migration.name, _now()),
        )
        done.append(migration.version)
    _self_heal(conn)
    return done


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ItemStore:
    """差异条目仓储。写库只在本类内发生，调用方不直接拼 SQL。

    **连接按线程分配**：每个线程第一次访问 `_conn` 时就地开一条自己的连接，
    之后复用。理由是 SQLite 连接本身带游标与事务状态，多线程共用一条连接时
    一个线程的 ``commit`` 会把另一个线程没提交的事务一起落盘——比锁冲突更难
    查、更难复现。开 ``check_same_thread=False`` 治不了这个病，它只是把
    「报错」换成「静默串写」。这里选前者：连接私有，代价是多开几条句柄，
    收益是并发写回的账目可对账。

    跨线程仍可能撞上 ``database is locked``（SQLite 单写者模型），
    由 :func:`cxrc.state.concurrency.retry_on_busy` 在**每个写方法**上做
    退避重试——锁冲突是并发下的正常现象，不该冒泡成业务失败。
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if self.db_path.parent and str(self.db_path.parent) not in ("", "."):
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._conns: list[sqlite3.Connection] = []
        self._conns_lock = threading.Lock()
        # 建库线程这条连接负责把库结构推到最新版本；工作线程后续开的连接
        # 只管读写，不再各自跑一遍 DDL——建表是幂等的，但在 8 个线程里各跑
        # 一次只会白白争锁。库结构因此只由 `__init__` 这一处负责。
        self.applied_migrations = apply_migrations(self._conn)
        self._conn.commit()

    @property
    def _conn(self) -> sqlite3.Connection:
        """当前线程的连接（首次访问时开一条）。"""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = connect_sqlite(str(self.db_path))
            self._local.conn = conn
            with self._conns_lock:
                self._conns.append(conn)
        return conn

    #: 新增列 → 旧库兜底迁移。与模块级 `_ADDED_COLUMNS` 同一份声明，
    #: 由迁移版本 2 与开库兜底 `_self_heal` 共用，不再各写一遍。
    _ADDED_COLUMNS = _ADDED_COLUMNS

    def _migrate(self) -> None:
        """向前迁移。已建库时是空操作，老库补列交给 `MIGRATIONS` 版本 2。"""
        self.applied_migrations = apply_migrations(self._conn)

    def close(self) -> None:
        """关掉本进程开过的**全部**连接（含工作线程的那些）。"""
        with self._conns_lock:
            conns, self._conns = self._conns, []
        for conn in conns:
            try:
                conn.close()
            except sqlite3.Error:  # 已关闭的连接再关一次无害
                pass
        self._local = threading.local()

    def open_connection_count(self) -> int:
        """当前开了几条连接。工作线程数 + 1 时即为「一线程一条」的证据。"""
        with self._conns_lock:
            return len(self._conns)

    def __enter__(self) -> "ItemStore":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- 写 ---------------------------------------------------------------
    @retry_on_busy
    def insert_item(self, item: DifferenceItem) -> bool:
        """幂等写入。同一 idempotency_key 重复插入返回 False，不覆盖原结论。"""
        try:
            self._conn.execute(
                """
                INSERT INTO difference_item (
                    item_id, idempotency_key, accession_no,
                    now_study_uid, now_series_uid, now_sop_uid,
                    prior_study_uid, prior_series_uid, prior_sop_uid,
                    window_center, window_width, changed_pixel_ratio,
                    delta_score, verdict, summary, status, created_at,
                    reason_codes, reason_text
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    item.item_id,
                    item.idempotency_key,
                    item.accession_no,
                    item.now_study_uid,
                    item.now_series_uid,
                    item.now_sop_uid,
                    item.prior_study_uid,
                    item.prior_series_uid,
                    item.prior_sop_uid,
                    item.window_center,
                    item.window_width,
                    item.changed_pixel_ratio,
                    item.delta_score,
                    item.verdict,
                    item.summary,
                    item.status,
                    item.created_at,
                    item.reason_codes,
                    item.reason_text,
                ),
            )
        except sqlite3.IntegrityError:
            self._conn.rollback()
            return False
        self._conn.commit()
        return True

    @retry_on_busy
    def update_item_reasons(
        self, item_id: str, reason_codes: str, reason_text: str = ""
    ) -> bool:
        """把「无法判定」原因码补写到已落库的条目上。

        判定先算、后写库，条目行往往先于原因码产生（像素路径先出条目，概率锚点
        与模型结果随后汇入统一判定入口）。这里**只**更新原因码两列，不碰
        ``verdict`` / ``status``——重新判定属于状态机的事，不属于补写。

        返回是否真的更新到了一行；条目不存在返回 ``False``（调用方据此知道
        原因码无处可落，而不是以为写成功了）。
        """
        cursor = self._conn.execute(
            "UPDATE difference_item SET reason_codes = ?, reason_text = ?"
            " WHERE item_id = ?",
            (reason_codes, reason_text, item_id),
        )
        self._conn.commit()
        return cursor.rowcount > 0

    # -- 读 ---------------------------------------------------------------
    def count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM difference_item").fetchone()[0])

    def get(self, item_id: str) -> dict[str, object] | None:
        row = self._conn.execute(
            "SELECT * FROM difference_item WHERE item_id = ?", (item_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def list_items(
        self, *, status: str | None = None, accession_no: str | None = None
    ) -> list[dict[str, object]]:
        """列条目，可按状态或**检查号**收窄。

        ``accession_no`` 走 `idx_item_accession` 显式索引：审计台账按检查号
        捞一次复查的全链条时先在这里定位条目，其余各段记录再按 item_id 展开。
        """
        clauses: list[str] = []
        params: list[object] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if accession_no is not None:
            clauses.append("accession_no = ?")
            params.append(accession_no)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows: Iterable[sqlite3.Row] = self._conn.execute(
            f"SELECT * FROM difference_item{where} ORDER BY created_at, item_id", params
        )
        return [dict(r) for r in rows]

    def get_by_idempotency_key(self, idempotency_key: str) -> dict[str, object] | None:
        """按幂等键取已有条目。写回前的幂等判定与测试都走这里。"""
        row = self._conn.execute(
            "SELECT * FROM difference_item WHERE idempotency_key = ?", (idempotency_key,)
        ).fetchone()
        return dict(row) if row is not None else None

    def find_inferred_item(
        self,
        *,
        accession_no: str,
        now_study_uid: str,
        prior_study_uid: str,
        tool_version: str,
    ) -> dict[str, object] | None:
        """按「同一对检查 + 同一工具版本」找已经推理出的条目。

        这是**重复推理**的判据：主路径跑完才知道幂等键（键由配对出的序列
        UID 拼成），而重复触发的人手里只有检查号与前后两次 Study UID。所以
        重放闸门必须在这两个已知量上落，否则「同一份检查被排两次」就会
        再跑一遍召回、取帧与差值计算——白烧一次 PACS 读流量，结论还可能因
        窗宽归一的重叠次序而漂移。

        命中多条（同一次检查配出多对序列）时取最新一条：差异条目按
        ``created_at, item_id`` 定序，最新即上一次真正完成的结论。
        """
        row = self._conn.execute(
            """
            SELECT * FROM difference_item
             WHERE accession_no = ?
               AND now_study_uid = ?
               AND prior_study_uid = ?
               AND idempotency_key LIKE '%|' || ? ESCAPE '\\'
             ORDER BY created_at DESC, item_id DESC
             LIMIT 1
            """,
            (accession_no, now_study_uid, prior_study_uid, tool_version),
        ).fetchone()
        return dict(row) if row is not None else None

    @retry_on_busy
    def update_status(self, item_id: str, status: str) -> bool:
        """改状态。合法性由 :mod:`cxrc.state.lifecycle` 判定，这里只落库。

        返回 False 表示条目不存在（调用方不应走到这里，属状态机与仓储脱节）。
        """
        cur = self._conn.execute(
            "UPDATE difference_item SET status = ? WHERE item_id = ?", (status, item_id)
        )
        self._conn.commit()
        return cur.rowcount > 0

    # -- 状态跃迁日志 -------------------------------------------------------
    @retry_on_busy
    def record_transition(self, transition) -> str:
        """落一条状态推进日志，返回 log_id。

        ``log_id`` 由「条目 + 原状态 + 新状态 + 时间」确定性派生：重放同一次
        跃迁（崩溃后重跑）不会产生重复日志行，审计轨迹因此可复算。
        """
        log_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"cxrc-transition:{transition.item_id}|{transition.from_status}|"
                f"{transition.to_status}|{transition.created_at}",
            )
        )
        self._conn.execute(
            """
            INSERT OR REPLACE INTO state_transition_log (
                log_id, item_id, from_status, to_status, reason, actor, created_at
            ) VALUES (?,?,?,?,?,?,?)
            """,
            (
                log_id,
                transition.item_id,
                transition.from_status,
                transition.to_status,
                transition.reason,
                transition.actor,
                transition.created_at,
            ),
        )
        self._conn.commit()
        return log_id

    def list_transitions(self, item_id: str) -> list[dict[str, object]]:
        """按**发生顺序**返回一条条目的跃迁轨迹。

        排序键是 ``rowid``（写入顺序）而不是 ``created_at``：连续几步推进常常
        落在同一秒内，按时间排会打乱因果，审计轨迹因此无法重放。``log_id``
        只用于去重，不承担排序。
        """
        rows: Iterable[sqlite3.Row] = self._conn.execute(
            "SELECT * FROM state_transition_log WHERE item_id = ? ORDER BY rowid",
            (item_id,),
        )
        return [dict(r) for r in rows]

    def count_transitions(self, item_id: str | None = None) -> int:
        if item_id is None:
            return int(
                self._conn.execute("SELECT COUNT(*) FROM state_transition_log").fetchone()[0]
            )
        return int(
            self._conn.execute(
                "SELECT COUNT(*) FROM state_transition_log WHERE item_id = ?", (item_id,)
            ).fetchone()[0]
        )

    # -- 写回台账（幂等唯一约束）-------------------------------------------
    def find_writeback(self, idempotency_key: str) -> dict[str, object] | None:
        """幂等键是否已经写过回。命中即**不得再发出站请求**。"""
        row = self._conn.execute(
            "SELECT * FROM writeback_ledger WHERE idempotency_key = ?", (idempotency_key,)
        ).fetchone()
        return dict(row) if row is not None else None

    @retry_on_busy
    def record_writeback(
        self,
        *,
        idempotency_key: str,
        item_id: str,
        study_instance_uid: str,
        sop_instance_uid: str,
        result_code: str,
        http_status: int | None = None,
        outbound_attempts: int = 1,
        peer_message: str = "",
        receipted_at: str = "",
        confirmed_by: str = "",
        confirmed_at: str = "",
        written_at: str = "",
    ) -> bool:
        """写入回台账行。

        返回 False 表示该幂等键**已落定**，原记录**绝不覆盖**（并发写回时以
        先落的那一份为准）。返回 True 表示台账里现在记的是这次的事实——
        包括「此前那一行是失败、这次真的写成了」的升级（见
        :meth:`_promote_unsettled_row`）。

        `peer_message` / `receipted_at` 是回执两列：前者存对端应答原文（截断后），
        后者存回执落库时刻；未传时留空串，不与 `written_at` 混用——后者记的是
        条目状态迁移时间，回执时间是**出站应答**的时刻，5xx 重试时会相差数秒。
        """
        write_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"cxrc-writeback:{idempotency_key}|{result_code}|{written_at}",
            )
        )
        try:
            self._conn.execute(
                """
                INSERT INTO writeback_ledger (
                    write_id, idempotency_key, item_id, study_instance_uid,
                    sop_instance_uid, result_code, http_status, outbound_attempts,
                    peer_message, receipted_at,
                    confirmed_by, confirmed_at, written_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    write_id,
                    idempotency_key,
                    item_id,
                    study_instance_uid,
                    sop_instance_uid,
                    result_code,
                    http_status,
                    int(outbound_attempts),
                    peer_message,
                    receipted_at or written_at,
                    confirmed_by,
                    confirmed_at,
                    written_at,
                ),
            )
        except sqlite3.IntegrityError:
            self._conn.rollback()
            return self._promote_unsettled_row(
                idempotency_key=idempotency_key,
                item_id=item_id,
                sop_instance_uid=sop_instance_uid,
                result_code=result_code,
                http_status=http_status,
                outbound_attempts=outbound_attempts,
                peer_message=peer_message,
                receipted_at=receipted_at,
                confirmed_by=confirmed_by,
                confirmed_at=confirmed_at,
                written_at=written_at,
            )
        self._conn.commit()
        return True

    @retry_on_busy
    def _promote_unsettled_row(
        self,
        *,
        idempotency_key: str,
        item_id: str,
        sop_instance_uid: str,
        result_code: str,
        http_status: int | None,
        outbound_attempts: int,
        peer_message: str,
        receipted_at: str,
        confirmed_by: str,
        confirmed_at: str,
        written_at: str,
    ) -> bool:
        """幂等键已占位时，把**未落定**的那一行升级为这次的事实。

        为什么需要这一步：台账按幂等键唯一，一次 401/503 失败也会占住这个键。
        若后来凭据补齐、对端接受了 SR，台账却仍记着「凭据位不足」，就会出现
        「结论其实已写进 PACS，台账却说没写成」——幂等拦截据此放行下一次出站，
        放射工作站上就会多出一份同实例的 SR，正是本模块要防的那件事。

        两条纪律：
        - **已落定的行绝不覆盖**：并发写回以先落的那份为准，返回 False。
        - **前一次的对端原文要留下**：新原文追加在后面并截断，累计出站次数相加。
          排障时既要看到现在的结果，也要看到之前失败时对端说了什么。
        """
        existing = self.find_writeback(idempotency_key)
        if existing is None:
            return False
        if str(existing["result_code"]) in SETTLED_RESULT_CODES:
            return False

        history = str(existing.get("peer_message") or "").strip()
        incoming = str(peer_message or "").strip()
        if history and incoming and incoming not in history:
            merged = f"{history}｜{incoming}"
        else:
            merged = incoming or history
        merged = merged[-PEER_MESSAGE_LIMIT:]

        self._conn.execute(
            """
            UPDATE writeback_ledger
               SET item_id = ?, sop_instance_uid = ?, result_code = ?, http_status = ?,
                   outbound_attempts = outbound_attempts + ?, peer_message = ?,
                   receipted_at = ?, confirmed_by = ?, confirmed_at = ?, written_at = ?
             WHERE idempotency_key = ?
            """,
            (
                item_id,
                sop_instance_uid,
                result_code,
                http_status,
                int(outbound_attempts),
                merged,
                receipted_at or written_at,
                confirmed_by,
                confirmed_at,
                written_at,
                idempotency_key,
            ),
        )
        self._conn.commit()
        return True

    def list_writebacks(self, *, item_id: str | None = None) -> list[dict[str, object]]:
        """同样按写入顺序返回台账（``written_at`` 秒级，同秒多次会打乱顺序）。"""
        if item_id is None:
            rows: Iterable[sqlite3.Row] = self._conn.execute(
                "SELECT * FROM writeback_ledger ORDER BY rowid"
            )
        else:
            rows = self._conn.execute(
                "SELECT * FROM writeback_ledger WHERE item_id = ? ORDER BY rowid",
                (item_id,),
            )
        return [dict(r) for r in rows]

    def count_writebacks(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM writeback_ledger").fetchone()[0])

    # -- 写回失败留痕 ---------------------------------------------------
    @retry_on_busy
    def record_writeback_failure(
        self,
        *,
        item_id: str,
        result_code: str,
        http_status: int | None,
        idempotency_key: str = "",
        study_instance_uid: str = "",
        peer_message: str = "",
        outbound_attempts: int = 0,
        retryable: bool = False,
        item_status_before: str = "",
        item_status_after: str = "",
        rolled_back: bool = False,
        created_at: str = "",
    ) -> str:
        """写一行写回失败留痕，返回 ``failure_id``。

        失败**不是**「什么都没发生」：条目这一轮没能把 SR 写进 PACS，对端回了
        哪个码、回了哪句话、条目最后被退回到哪儿，都必须留痕。否则界面上条目
        回到待确认，医师只看到「刚才那条怎么又要确认一次」，没人说得清原因。

        ``failure_id`` 按「条目 + 结果码 + 响应码 + 时间」确定性派生：同一次失败
        因前端重试而落两次只会留一行，审计轨迹不会被冲成两份。

        本方法**只写这张表**，不碰 `difference_item` 的任何字段，更不碰
        `confirmation_record`——回退状态由 :class:`~cxrc.state.lifecycle.ItemLifecycle`
        单独做，失败留痕与状态推进分开，便于日后核对「谁在什么时候改了什么」。
        """
        failure_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"cxrc-wb-failure:{item_id}|{result_code}|{http_status}|{created_at}",
            )
        )
        self._conn.execute(
            "INSERT OR REPLACE INTO writeback_failure ("
            " failure_id, item_id, idempotency_key, study_instance_uid, result_code,"
            " http_status, peer_message, outbound_attempts, retryable,"
            " item_status_before, item_status_after, rolled_back, created_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                failure_id,
                item_id,
                idempotency_key,
                study_instance_uid,
                result_code,
                http_status,
                str(peer_message)[:500],
                int(outbound_attempts),
                1 if retryable else 0,
                item_status_before,
                item_status_after,
                1 if rolled_back else 0,
                created_at or _now(),
            ),
        )
        # 必须**当场落盘**，不能蹭外层的事务。原因：同一幂等键稍后再写一次时，
        # record_writeback 会先 self._conn.rollback() 撤掉自己那条撞了 UNIQUE 的
        # INSERT——那次 rollback 撤的是**整个未提交事务**，会把这一行失败留痕
        # 一起带走。表现就是：400 失败有据可查，医生后来把 PACS 修好重试成功，
        # 台账升级成"已写回"的同一个瞬间，那次 400 的痕迹悄悄没了。
        # 审计要回答"这条结论先前被拒过吗"，所以失败留痕必须比任何回滚都早落。
        self._conn.commit()
        return failure_id

    def last_writeback_failure(self, item_id: str) -> dict[str, object] | None:
        """最近一次写回失败的留痕；没有失败过返回 None。"""
        row = self._conn.execute(
            "SELECT * FROM writeback_failure WHERE item_id = ? ORDER BY rowid DESC LIMIT 1",
            (item_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def list_writeback_failures(
        self, *, item_id: str | None = None, result_code: str | None = None
    ) -> list[dict[str, object]]:
        """按写入顺序列出写回失败留痕，可按条目或结果码收窄。"""
        clauses: list[str] = []
        params: list[object] = []
        if item_id is not None:
            clauses.append("item_id = ?")
            params.append(item_id)
        if result_code is not None:
            clauses.append("result_code = ?")
            params.append(result_code)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows: Iterable[sqlite3.Row] = self._conn.execute(
            f"SELECT * FROM writeback_failure{where} ORDER BY rowid", params
        )
        return [dict(r) for r in rows]

    def count_writeback_failures(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM writeback_failure").fetchone()[0])

    # -- 医师确认留痕 ---------------------------------------------------
    @retry_on_busy
    def record_confirmation(self, record) -> str:
        """写入一条医师确认 / 改写 / 否掉留痕。返回落库的 confirm_id。

        `confirm_id` 由「条目 + 动作 + 时间 + 署名人」确定性派生：同一次点击
        因前端重试而提交两次，只会留一行，不会把复核轨迹冲成两份。
        """
        confirm_id = record.confirm_id or str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"cxrc-confirm:{record.item_id}|{record.action}|"
                f"{record.created_at}|{record.actor}",
            )
        )
        self._conn.execute(
            "INSERT OR REPLACE INTO confirmation_record ("
            "confirm_id, item_id, action, original_summary, final_summary,"
            " actor, reason, created_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                confirm_id,
                record.item_id,
                record.action,
                record.original_summary,
                record.final_summary,
                record.actor,
                record.reason,
                record.created_at,
            ),
        )
        self._conn.commit()
        return confirm_id

    def list_confirmations(self, item_id: str | None = None) -> list[dict[str, object]]:
        """按写入顺序返回确认留痕（``created_at`` 秒级，同秒多次会打乱顺序）。"""
        if item_id is None:
            rows: Iterable[sqlite3.Row] = self._conn.execute(
                "SELECT * FROM confirmation_record ORDER BY rowid"
            )
        else:
            rows = self._conn.execute(
                "SELECT * FROM confirmation_record WHERE item_id = ? ORDER BY rowid",
                (item_id,),
            )
        return [dict(r) for r in rows]

    def last_confirmation(self, item_id: str) -> dict[str, object] | None:
        """取该条目的**最后一次**确认动作——门禁只看这一条。

        取最后一次而不是「是否存在确认行」：医师确认后又改主意否掉时，
        条目必须被挡在报文之外，而不是靠历史里那条确认记录蒙混过关。
        """
        rows = self._conn.execute(
            "SELECT * FROM confirmation_record WHERE item_id = ? ORDER BY rowid DESC LIMIT 1",
            (item_id,),
        ).fetchall()
        return dict(rows[0]) if rows else None

    def count_confirmations(self, item_id: str | None = None) -> int:
        if item_id is None:
            return int(
                self._conn.execute("SELECT COUNT(*) FROM confirmation_record").fetchone()[0]
            )
        return int(
            self._conn.execute(
                "SELECT COUNT(*) FROM confirmation_record WHERE item_id = ?", (item_id,)
            ).fetchone()[0]
        )

    # -- 护栏审计 -------------------------------------------------------
    @retry_on_busy
    def record_guardrail(self, record) -> str:
        """写入一条措辞护栏拦截审计。返回落库的 audit_id。

        `audit_id` 由「条目 + 时间 + 规则集合」确定性派生，重复写入同一次拦截
        不会产生重复行；只存模型原文的前 200 字，**不存患者身份**。
        """
        audit_id = record.audit_id or str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"cxrc-guardrail:{record.item_id}|{record.created_at}|"
                f"{','.join(record.rule_ids)}|{','.join(record.matched_terms)}",
            )
        )
        self._conn.execute(
            """
            INSERT OR REPLACE INTO guardrail_audit (
                audit_id, item_id, rule_ids, rule_labels, matched_terms,
                original_verdict, fallback_verdict, original_excerpt,
                final_description, created_at, matched_spans
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                audit_id,
                record.item_id,
                ",".join(record.rule_ids),
                ",".join(record.rule_labels),
                ",".join(record.matched_terms),
                record.original_verdict,
                record.fallback_verdict,
                record.original_excerpt,
                record.final_description,
                record.created_at,
                ",".join(getattr(record, "matched_spans", ()) or ()),
            ),
        )
        self._conn.commit()
        return audit_id

    def list_guardrail_hits(self, *, item_id: str | None = None) -> list[dict[str, object]]:
        if item_id is None:
            rows: Iterable[sqlite3.Row] = self._conn.execute(
                "SELECT * FROM guardrail_audit ORDER BY created_at, audit_id"
            )
        else:
            rows = self._conn.execute(
                "SELECT * FROM guardrail_audit WHERE item_id = ? ORDER BY created_at, audit_id",
                (item_id,),
            )
        return [dict(r) for r in rows]

    def count_guardrail_hits(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM guardrail_audit").fetchone()[0])

    # -- 模型调用审计 -----------------------------------------------------
    #: 审计行允许出现的列，与 model_call_audit 表头一一对应
    MODEL_CALL_FIELDS = (
        "call_id", "item_id", "idempotency_key", "protocol", "endpoint_host",
        "model_name", "api_key_masked", "status", "error_kind", "attempts",
        "duration_ms", "prompt_tokens", "completion_tokens", "total_tokens", "created_at",
    )

    @retry_on_busy
    def record_model_call(self, meta) -> str:
        """写入一次模型调用审计，返回落库的 call_id。

        入参接受 :class:`cxrc.gateway.model.CallMeta`（有 ``as_dict()``）或等价
        映射。``call_id`` 缺失时由「幂等键 + 时间」确定性派生：重放同一次调用
        不会产生第二行审计。

        **凭据只经 ``api_key_masked`` 入库**：本方法不读、明文不落盘，
        调用方传进来的明文 key 不在本表任何一列里。
        """
        data = meta.as_dict() if hasattr(meta, "as_dict") else dict(meta)
        # 落库前的最后一道闸：入参里出现凭据明文键或患者身份键，直接拒收，
        # 而不是「不在列里所以丢掉」——让越界调用在写库那一刻就炸出来。
        forbidden = sorted(
            key
            for key in data
            if str(key).lower() in FORBIDDEN_COLUMNS
            or str(key).lower() in _FORBIDDEN_META_KEYS
        )
        if forbidden:
            raise ValueError(f"调用元数据含禁止字段，拒绝落库：{forbidden}")
        created_at = str(data.get("created_at", ""))
        call_id = str(data.get("call_id") or "") or str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"cxrc-model-call:{data.get('idempotency_key', '')}|{created_at}",
            )
        )
        values = [
            call_id,
            str(data.get("item_id", "")),
            str(data.get("idempotency_key", "")),
            str(data.get("protocol", "")),
            str(data.get("endpoint_host", "")),
            str(data.get("model_name", "")),
            str(data.get("api_key_masked", "")),
            str(data.get("status", "")),
            str(data.get("error_kind", "")),
            int(data.get("attempts", 0)),
            float(data.get("duration_ms", 0.0)),
            int(data.get("prompt_tokens", 0)),
            int(data.get("completion_tokens", 0)),
            int(data.get("total_tokens", 0)),
            created_at,
        ]
        self._conn.execute(
            f"""
            INSERT OR REPLACE INTO model_call_audit ({','.join(self.MODEL_CALL_FIELDS)})
            VALUES ({','.join('?' * len(self.MODEL_CALL_FIELDS))})
            """,
            values,
        )
        self._conn.commit()
        return call_id

    def list_model_calls(self, *, item_id: str | None = None) -> list[dict[str, object]]:
        """按写入顺序返回调用审计（``created_at`` 秒级，同秒多次会打乱顺序）。"""
        if item_id is None:
            rows: Iterable[sqlite3.Row] = self._conn.execute(
                "SELECT * FROM model_call_audit ORDER BY rowid"
            )
        else:
            rows = self._conn.execute(
                "SELECT * FROM model_call_audit WHERE item_id = ? ORDER BY rowid", (item_id,)
            )
        return [dict(r) for r in rows]

    def count_model_calls(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM model_call_audit").fetchone()[0])

    # -- 条目 ↔ 调用链绑定 ------------------------------------------------
    @retry_on_busy
    def record_binding(
        self,
        *,
        item_id: str,
        tool_call_ids: Iterable[str],
        tool_names: Iterable[str] = (),
        inference_ms: float = 0.0,
        idempotency_key: str = "",
        chain_fingerprint: str = "",
        created_at: str = "",
    ) -> str:
        """把一条差异条目与它的工具调用记录 id 列表绑定落盘（幂等可重放）。

        同一 ``item_id`` 重复写入覆盖旧绑定——重算一次条目就应当得到一份新的
        调用链，界面展开的必须是**本次**跑出来的那串调用，不是第一次的。
        """
        ids = [str(cid) for cid in tool_call_ids]
        names = [str(name) for name in tool_names]
        self._conn.execute(
            """
            INSERT OR REPLACE INTO item_tool_binding (
                item_id, idempotency_key, tool_call_ids, tool_names,
                inference_ms, call_count, chain_fingerprint, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item_id,
                idempotency_key,
                json.dumps(ids, ensure_ascii=False),
                json.dumps(names, ensure_ascii=False),
                float(inference_ms),
                len(ids),
                chain_fingerprint,
                created_at,
            ),
        )
        self._conn.commit()
        return item_id

    def get_binding(self, item_id: str) -> dict[str, object] | None:
        """回读某条目的绑定；未绑定返回 ``None``（不抛异常）。"""
        row = self._conn.execute(
            "SELECT * FROM item_tool_binding WHERE item_id = ?", (item_id,)
        ).fetchone()
        return _binding_row_to_dict(row) if row is not None else None

    def get_binding_by_idempotency_key(self, idempotency_key: str) -> dict[str, object] | None:
        """按幂等键回读绑定（条目尚未落库时可先查）。"""
        row = self._conn.execute(
            "SELECT * FROM item_tool_binding WHERE idempotency_key = ? ORDER BY rowid LIMIT 1",
            (idempotency_key,),
        ).fetchone()
        return _binding_row_to_dict(row) if row is not None else None

    def list_bindings(self) -> list[dict[str, object]]:
        return [
            _binding_row_to_dict(row)
            for row in self._conn.execute("SELECT * FROM item_tool_binding ORDER BY rowid")
        ]

    def count_bindings(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM item_tool_binding").fetchone()[0])

    # -- 自检 -------------------------------------------------------------

    def schema_versions(self) -> list[tuple[int, str]]:
        """迁移版本台账 [(版本, 名字), ...]，升序。空库返回 []。"""
        return [
            (int(r["version"]), str(r["name"]))
            for r in self._conn.execute(
                f"SELECT version, name FROM {MIGRATION_TABLE} ORDER BY version"
            )
        ]

    def column_names(self, table: str = "difference_item") -> list[str]:
        return [str(r["name"]) for r in self._conn.execute(f"PRAGMA table_info({table})")]

    def table_names(self) -> list[str]:
        """全部业务表名（排除 SQLite 内部表）。患者身份自检按此逐表扫。"""
        return [
            str(r["name"])
            for r in self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        ]

    def assert_no_patient_identity(self) -> None:
        """库结构自检：任何表都不得出现患者身份列。"""
        for table in self.table_names():
            bad = {c.lower() for c in self.column_names(table)} & FORBIDDEN_COLUMNS
            if bad:
                raise AssertionError(f"表 {table} 出现患者身份列：{sorted(bad)}")


def _binding_row_to_dict(row: sqlite3.Row) -> dict[str, object]:
    """绑定行 → 字典，把两个 JSON 文本列还原成 list。"""
    payload = dict(row)
    payload["tool_call_ids"] = json.loads(payload.get("tool_call_ids") or "[]")
    payload["tool_names"] = json.loads(payload.get("tool_names") or "[]")
    return payload


def dump_item(item: DifferenceItem) -> str:
    """终端可读的一行摘要（不含任何患者身份字段）。"""
    return json.dumps(
        {
            "条目id": item.item_id,
            "检查号": item.accession_no,
            "本次序列": item.now_series_uid,
            "历史序列": item.prior_series_uid,
            "判定": item.verdict,
            "差异强度": item.delta_score,
            "状态": item.status,
            # 判不了定时给出原因码；正常判定为空串，不写「无」这类占位
            "无法判定原因码": item.reason_codes,
        },
        ensure_ascii=False,
    )


__all__ = [
    "ItemStore",
    "SCHEMA",
    "FORBIDDEN_COLUMNS",
    "dump_item",
    "Migration",
    "MIGRATIONS",
    "MIGRATION_TABLE",
    "MIGRATION_TABLE_DDL",
    "SCHEMA_VERSION",
    "WRITEBACK_FAILURE_DDL",
    "apply_migrations",
    "current_version",
]