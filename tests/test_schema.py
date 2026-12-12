"""M5 SQLite 结构自检与向前迁移。

锁定任务书的两条断言：

1. **全表无患者身份列**——逐表走 `PRAGMA table_info`，任何一列命中
   ``FORBIDDEN_COLUMNS``（PatientID / PatientName / EMPI …）即失败；
   连索引里也不许出现这些列名（索引名或索引列命中同样算）。
2. **迁移幂等**——同一个库文件连跑两遍 `apply_migrations`：第二次不执行任何
   版本、版本表内容不变、表结构与索引集合逐项不变。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from cxrc.state.db import (
    FORBIDDEN_COLUMNS,
    MIGRATION_TABLE,
    MIGRATIONS,
    SCHEMA,
    SCHEMA_VERSION,
    ItemStore,
    apply_migrations,
    current_version,
)

#: 任务书点名的六类落库表（条目 / 状态迁移 / 调用链索引 / 确认 / 回执 / 审计）。
REQUIRED_TABLES = (
    "difference_item",
    "state_transition_log",
    "item_tool_binding",
    "confirmation_record",
    "writeback_ledger",
    "guardrail_audit",
)


def _structure(conn: sqlite3.Connection) -> dict[str, list[tuple[str, str]]]:
    """整库结构快照：表 → [(列名, 列类型)]，供两次执行前后逐项比对。"""
    tables = [
        str(r["name"])
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )
    ]
    return {
        table: [
            (str(r["name"]), str(r["type"]))
            for r in conn.execute(f"PRAGMA table_info({table})")
        ]
        for table in sorted(tables)
    }


def _indexes(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    return sorted(
        (str(r["name"]), str(r["tbl_name"]))
        for r in conn.execute(
            "SELECT name, tbl_name FROM sqlite_master WHERE type='index'"
            " AND name NOT LIKE 'sqlite_%'"
        )
    )


def test_required_tables_exist(tmp_path: Path) -> None:
    with ItemStore(tmp_path / "state.db") as store:
        names = set(store.table_names())
    missing = [t for t in REQUIRED_TABLES if t not in names]
    assert not missing, f"缺少落库表：{missing}"
    assert MIGRATION_TABLE in names


def test_no_patient_identity_column_in_any_table(tmp_path: Path) -> None:
    """全表逐列 `PRAGMA table_info` 扫描：任何患者身份列即失败。"""
    with ItemStore(tmp_path / "state.db") as store:
        tables = store.table_names()
        assert tables, "库里一张表都没有，自检无从谈起"
        offenders: dict[str, list[str]] = {}
        for table in tables:
            bad = sorted({c.lower() for c in store.column_names(table)} & FORBIDDEN_COLUMNS)
            if bad:
                offenders[table] = bad
        store.assert_no_patient_identity()

    assert offenders == {}, f"出现患者身份列：{offenders}"


def test_no_patient_identity_in_index_definitions(tmp_path: Path) -> None:
    """索引名/索引列也不许夹带患者身份（列已保证，这里补的是索引侧）。"""
    db = tmp_path / "state.db"
    ItemStore(db).close()
    conn = sqlite3.connect(str(db))
    try:
        definitions = [
            str(r[0] or "").lower()
            for r in conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='index'"
                " AND name NOT LIKE 'sqlite_%'"
            )
        ]
    finally:
        conn.close()

    assert definitions, "一条索引都没建，检查号/状态/幂等键索引缺失"
    leaked = [d for d in definitions if any(bad in d for bad in FORBIDDEN_COLUMNS)]
    assert leaked == [], f"索引定义里出现患者身份：{leaked}"


def test_lookup_indexes_present(tmp_path: Path) -> None:
    """按检查号、状态、幂等键各建一索引（任务书第 3 步）。"""
    db = tmp_path / "state.db"
    ItemStore(db).close()
    conn = sqlite3.connect(str(db))
    try:
        names = {str(r[1]) for r in conn.execute("PRAGMA index_list(difference_item)")}
    finally:
        conn.close()

    for expected in ("idx_item_accession", "idx_item_status", "idx_item_idempotency"):
        assert expected in names, f"缺索引 {expected}，实际有 {sorted(names)}"


def test_migration_records_all_versions(tmp_path: Path) -> None:
    with ItemStore(tmp_path / "state.db") as store:
        versions = store.schema_versions()
        assert [v for v, _ in versions] == [m.version for m in MIGRATIONS]
        assert store.applied_migrations == [m.version for m in MIGRATIONS]
    assert SCHEMA_VERSION == MIGRATIONS[-1].version


def test_migration_is_idempotent(tmp_path: Path) -> None:
    """同一个库连跑两遍迁移：第二次空转，结构与版本台账逐项不变。"""
    db = tmp_path / "state.db"
    first = ItemStore(db)
    applied_first = first.applied_migrations
    conn = first._conn  # noqa: SLF001 —— 结构快照需要在同一连接上取
    before_tables = _structure(conn)
    before_indexes = _indexes(conn)
    before_versions = first.schema_versions()

    applied_second = apply_migrations(conn)
    after_tables = _structure(conn)
    after_indexes = _indexes(conn)
    after_versions = first.schema_versions()
    first._conn.commit()
    first.close()

    assert applied_first == [m.version for m in MIGRATIONS]
    assert applied_second == [], "第二次迁移不该再执行任何版本"
    assert after_tables == before_tables
    assert after_indexes == before_indexes
    assert after_versions == before_versions


def test_migration_idempotent_across_reopen(tmp_path: Path) -> None:
    """反复开关库（真实服务重启场景）不产生新版本、不重复建表。"""
    db = tmp_path / "state.db"
    ItemStore(db).close()
    for _ in range(3):
        with ItemStore(db) as store:
            assert store.applied_migrations == []
            assert current_version(store._conn) == SCHEMA_VERSION  # noqa: SLF001


def test_legacy_db_without_version_table_upgrades(tmp_path: Path) -> None:
    """老库（有业务表、没记版本）升到目标版本：补索引 + 写版本台账。"""
    db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db))
    try:
        # 老版本只跑过建表脚本，没有版本表。
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()

    with ItemStore(db) as store:
        store.assert_no_patient_identity()
        assert store.applied_migrations == [m.version for m in MIGRATIONS]
        assert [v for v, _ in store.schema_versions()] == [m.version for m in MIGRATIONS]
        assert set(REQUIRED_TABLES).issubset(store.table_names())

    with ItemStore(db) as reopened:
        assert reopened.applied_migrations == [], "升级过一次的老库不应再执行迁移"
