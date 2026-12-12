"""id 47 · M6：缩略缓存 LRU 上限 + 队列按检查号去重。

两半都要**打到真实外部行为**才算数：

- 缓存半：不只断言函数返回值，而是去数**目录里还剩几个文件**——「淘汰了」
  和「函数说它淘汰了」是两回事；再顺带核对台账/审计文件在配额收缩后毫发无损。
- 队列半：不只数「编排函数被调了几次」，还要数 **stub 端收到的 GET 读请求**
  （`stub.get_requests`）。计数只证明 Python 层短路了，出站计数才证明 PACS 侧
  真的没被重复读——那正是这一层去重要省下的东西。
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = PROJECT_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from make_sample_dicom import _base_pixels  # noqa: E402

from cxrc.dicomweb.thumbs import (  # noqa: E402
    DEFAULT_MAX_ITEMS,
    CacheEvictionSafetyError,
    ThumbnailRecord,
    cache_thumbnail,
    enforce_thumbnail_quota,
    mark_thumbnail_used,
)
from cxrc.dicomweb.wado import Frame, Window  # noqa: E402
from cxrc.mainpath import run_mainpath_once  # noqa: E402
from cxrc.matching.identity import EntityHandle  # noqa: E402
from cxrc.queue import AccessionWorkQueue  # noqa: E402

from dicomweb_stub import SAMPLES_DIR, STUB_TOKEN, DicomwebStub  # noqa: E402

EMPI = "DEMO-EMPI-0001"
ACCESSION = "DEMO-ACC-QUEUE"
LIMIT = 6


def _frame(tag: str) -> Frame:
    return Frame(
        study_instance_uid=f"1.2.3.4.{tag}",
        series_instance_uid=f"1.2.3.5.{tag}",
        sop_instance_uid=f"1.2.3.6.{tag}",
        view_position="PA",
        window=Window(center=1200.0, width=2000.0),
        pixels=_base_pixels(),
    )


def _thumb_files(cache_dir: Path) -> list[str]:
    return sorted(p.name for p in cache_dir.glob("*.png"))


# --------------------------------------------------------------------------
# 缓存半：条数上限 + LRU（按 mtime）
# --------------------------------------------------------------------------
def test_cache_dir_stays_within_limit_after_overflow(tmp_path, capsys):
    """写入 3 倍于上限的缩略图后，目录条数收敛到上限，且活下来的确实是最新的。"""
    cache_dir = tmp_path / "thumbs"
    window = Window(center=1200.0, width=2000.0)

    # 把每张缩略图的 mtime 钉成**写入次序**的单调递增序列：第 j 张写入的图拿
    # base + j*10。这样「谁最旧」没有歧义——既不受同批文件 mtime 相同时的
    # (mtime, 文件名) 二级排序干扰，也不受文件系统时间戳分辨率影响。
    # 配额在每次写入时就地生效，所以最终目录早就稳定在上限，末尾再调一次
    # enforce 只是幂等核对（此时应当淘汰 0 条）。
    records: list[ThumbnailRecord] = []
    written_order: dict[str, int] = {}
    base = time.time() - 1000.0
    for index in range(LIMIT * 3):
        record = cache_thumbnail(_frame(f"ovf{index:02d}"), window, cache_dir, max_items=LIMIT)
        records.append(record)
        written_order[Path(record.path).name] = index
        for path in cache_dir.glob("*.png"):
            stamp = base + written_order[path.name] * 10.0
            os.utime(path, (stamp, stamp))

    report = enforce_thumbnail_quota(cache_dir, LIMIT)
    remaining = _thumb_files(cache_dir)
    written = [Path(r.path).name for r in records]
    survived = [name for name in written if name in set(remaining)]

    print(f"上限 = {LIMIT}，共写入 {len(written)}，目录剩余 {len(remaining)}")
    print(f"最后一次幂等核对淘汰了 {len(report.evicted)} 条（配额已就地生效）")
    print(f"存活的是最后写入的 {len(survived)} 张：{survived}")

    assert len(remaining) == LIMIT, f"目录条数 {len(remaining)} 应等于上限 {LIMIT}"
    assert report.kept == LIMIT and report.limit == LIMIT
    assert report.evicted == (), "配额应在每次写入时就地生效，不该攒到最后才删"
    # 活下来的正是最新写入的 LIMIT 张，最旧的 LIMIT 张已被淘汰
    assert survived == written[-LIMIT:]
    capsys.readouterr()


def test_eviction_keeps_ledger_and_audit_files(tmp_path):
    """配额收缩不得误删台账与审计留痕——它们本就不该待在缓存目录里。"""
    cache_dir = tmp_path / "thumbs"
    window = Window(center=1200.0, width=2000.0)
    ledger_db = tmp_path / "ledger.sqlite3"
    audit_dir = tmp_path / "tool-calls"

    # 台账/审计在缓存目录**外**：缩略图超额淘汰不得波及它们
    ledger_db.write_bytes(b"SQLite format 3\x00-ledger-bytes")
    audit_dir.mkdir()
    call_log = audit_dir / "chain.jsonl"
    call_log.write_text('{"tool":"qido"}\n', encoding="utf-8")

    for index in range(LIMIT * 3):
        cache_thumbnail(_frame(f"keep{index:02d}"), window, cache_dir, max_items=LIMIT)

    report = enforce_thumbnail_quota(
        cache_dir, LIMIT, protect=[ledger_db, audit_dir, call_log]
    )

    assert ledger_db.read_bytes() == b"SQLite format 3\x00-ledger-bytes"
    assert call_log.read_text(encoding="utf-8") == '{"tool":"qido"}\n'
    assert set(report.protected) == {"ledger.sqlite3", "tool-calls", "chain.jsonl"}
    assert len(_thumb_files(cache_dir)) == LIMIT
    print(f"台账 {ledger_db.name} 与审计 {call_log.name} 淘汰后仍在；缩略图剩 {report.kept} 张")


def test_eviction_refuses_when_protected_file_sits_in_cache_dir(tmp_path):
    """台账被误配到缓存目录内时，**拒绝执行淘汰**而不是照删。"""
    cache_dir = tmp_path / "thumbs"
    window = Window(center=1200.0, width=2000.0)

    # 先把缩略图铺好（写入路径本身就会拦住非缩略图文件），再放台账进去
    for index in range(4):
        cache_thumbnail(_frame(f"mis{index:02d}"), window, cache_dir, max_items=2)
    misplaced = cache_dir / "ledger.sqlite3"
    misplaced.write_bytes(b"SQLite format 3\x00")
    before = _thumb_files(cache_dir)

    with pytest.raises(CacheEvictionSafetyError) as excinfo:
        enforce_thumbnail_quota(cache_dir, 2, protect=[misplaced])

    assert "ledger.sqlite3" in str(excinfo.value)
    assert excinfo.value.offenders == ["ledger.sqlite3"]
    assert misplaced.exists(), "被保护的文件必须还在"
    assert _thumb_files(cache_dir) == before, "拒绝淘汰时缩略图也不该被动"
    print(f"误配台账在缓存目录内 → 抛 CacheEvictionSafetyError，台账与 {len(before)} 张缩略图均未被删")


def test_eviction_only_touches_thumbnail_stem(tmp_path):
    """白名单淘汰：目录里的非缩略图文件只报出、绝不删。"""
    cache_dir = tmp_path / "thumbs"
    window = Window(center=1200.0, width=2000.0)
    for index in range(4):
        cache_thumbnail(_frame(f"wl{index:02d}"), window, cache_dir, max_items=2)
    sidecar = cache_dir / "notes.txt"
    sidecar.write_text("运维手工留的对照说明", encoding="utf-8")

    report = enforce_thumbnail_quota(cache_dir, 2)

    assert sidecar.exists() and sidecar.read_text(encoding="utf-8") == "运维手工留的对照说明"
    assert report.skipped_non_thumbnail == ("notes.txt",)
    assert len(_thumb_files(cache_dir)) == 2
    print(f"非缩略图 {report.skipped_non_thumbnail} 报出未删，缩略图剩 {report.kept} 张")


def test_mark_thumbnail_used_refreshes_lru_recency(tmp_path):
    """热点缩略图要被 mark 一下才活得久——对照组与处理组各写一遍。"""
    window = Window(center=1200.0, width=2000.0)
    stale_stamp = time.time() - 900

    def _seed(cache_dir: Path) -> str:
        """铺满上限 2 张，其中 lru-a 被人为压成最旧。"""
        first = cache_thumbnail(_frame("lru-a"), window, cache_dir, max_items=2)
        cache_thumbnail(_frame("lru-b"), window, cache_dir, max_items=2)
        os.utime(first.path, (stale_stamp, stale_stamp))
        return first.path

    control_dir = tmp_path / "control"
    control = _seed(control_dir)
    cache_thumbnail(_frame("lru-c"), window, control_dir, max_items=2)
    assert not Path(control).exists(), "对照组前提失效：最旧的竟然活下来了"

    treated_dir = tmp_path / "treated"
    treated = _seed(treated_dir)
    assert mark_thumbnail_used(treated) is True
    cache_thumbnail(_frame("lru-c"), window, treated_dir, max_items=2)

    assert Path(treated).exists(), "刚被 mark 过的缩略图不该是下一张被淘汰的"
    assert len(_thumb_files(treated_dir)) == 2
    assert mark_thumbnail_used(treated_dir / "thumb-does-not-exist.png") is False
    print(f"对照组淘汰了最旧的：{not Path(control).exists()}；处理组 mark 后存活：{Path(treated).exists()}")


# --------------------------------------------------------------------------
# 队列半：按检查号去重
# --------------------------------------------------------------------------
def test_same_accession_runs_orchestration_once(full_env, tmp_db, tmp_path):
    """同一检查号入队 3 次 → 只编排 1 次，且 stub 侧只收到首轮那一批读请求。"""
    from pydicom import dcmread

    studies: dict[str, set[str]] = {}
    for path in sorted(SAMPLES_DIR.glob("*.dcm")):
        ds = dcmread(str(path), stop_before_pixels=True)
        studies.setdefault(str(ds.StudyInstanceUID), set()).add(str(ds.StudyDate))
    ordered = sorted(studies, key=lambda uid: min(studies[uid]))
    now_study, prior_study = ordered[1], ordered[0]

    cache_dir = tmp_path / "thumbs"
    with DicomwebStub() as stub:
        from cxrc.config import load_config

        config = load_config(
            {
                **full_env,
                "PACS_DICOMWEB_BASE_URL": stub.base_url,
                "PACS_DICOMWEB_AUTH_TOKEN": STUB_TOKEN,
                "DB_PATH": tmp_db,
            }
        )

        def _orchestration() -> object:
            return run_mainpath_once(
                config=config,
                handle=EntityHandle(EMPI),
                prior_handle=EntityHandle(EMPI),
                accession_no=ACCESSION,
                now_study_uid=now_study,
                prior_study_uid=prior_study,
                created_at="2026-10-13T09:00:00+08:00",
                thumbnail_cache_dir=str(cache_dir),
            )

        queue = AccessionWorkQueue()
        # 分三次提交，**在第 1 次之后**就把 stub 侧计数快照下来：只有这样
        # 「第 2、3 次没有再发出站读请求」才是一条真断言，而不是自证。
        first = queue.submit(ACCESSION, _orchestration)
        after_first = len(stub.get_requests)
        assert after_first > 0, "前提失效：首轮根本没读到 PACS，后面的计数没意义"
        outcomes = [first, queue.submit(ACCESSION, _orchestration), queue.submit(ACCESSION, _orchestration)]
        after_third = len(stub.get_requests)

    print(f"重复入队 3 次 → 编排计数 = {queue.orchestrations(ACCESSION)}")
    print(f"stub 读请求：首轮后 {after_first}，第三次入队后 {after_third}")
    print(f"replayed 序列 = {[o.replayed for o in outcomes]}")

    assert queue.orchestrations(ACCESSION) == 1
    assert [o.replayed for o in outcomes] == [False, True, True]
    # 复用命中零出站：第 2、3 次入队后 stub 侧读请求数没有增长
    assert after_third == after_first, "重复入队又发了一轮出站读请求"
    assert all(o.result.item.item_id == outcomes[0].result.item.item_id for o in outcomes)
    assert queue.stats()["reused"] == 2


def test_concurrent_same_accession_orchestrates_once(full_env, tmp_db):
    """并发提交同一检查号：8 个线程仍只编排 1 次，后到的共享同一结果。"""
    from pydicom import dcmread

    studies: dict[str, set[str]] = {}
    for path in sorted(SAMPLES_DIR.glob("*.dcm")):
        ds = dcmread(str(path), stop_before_pixels=True)
        studies.setdefault(str(ds.StudyInstanceUID), set()).add(str(ds.StudyDate))
    ordered = sorted(studies, key=lambda uid: min(studies[uid]))
    now_study, prior_study = ordered[1], ordered[0]

    with DicomwebStub(get_delay=0.15) as stub:
        from cxrc.config import load_config

        config = load_config(
            {
                **full_env,
                "PACS_DICOMWEB_BASE_URL": stub.base_url,
                "PACS_DICOMWEB_AUTH_TOKEN": STUB_TOKEN,
                "DB_PATH": tmp_db,
            }
        )
        queue = AccessionWorkQueue()
        results: list[object] = []
        errors: list[BaseException] = []
        start = threading.Barrier(8)

        def _worker() -> None:
            try:
                start.wait(timeout=10)
                results.append(
                    queue.submit(
                        ACCESSION,
                        lambda: run_mainpath_once(
                            config=config,
                            handle=EntityHandle(EMPI),
                            prior_handle=EntityHandle(EMPI),
                            accession_no=ACCESSION,
                            now_study_uid=now_study,
                            prior_study_uid=prior_study,
                            created_at="2026-10-13T09:10:00+08:00",
                        ),
                    )
                )
            except BaseException as exc:  # noqa: BLE001 - 测试要看见所有失败
                errors.append(exc)

        threads = [threading.Thread(target=_worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)

    assert not errors, f"并发提交出现异常：{errors}"
    assert len(results) == 8
    assert queue.orchestrations(ACCESSION) == 1
    item_ids = {r.result.item.item_id for r in results}
    assert len(item_ids) == 1, f"8 个线程拿到了 {len(item_ids)} 条不同结论"
    assert sum(1 for r in results if r.replayed or r.shared) == 7
    print(f"8 线程并发同检查号 → 编排 {queue.orchestrations(ACCESSION)} 次，结论 {len(item_ids)} 条")


def test_failed_run_is_not_reused(tmp_path):
    """失败不入复用窗口：下一次提交要重新编排，而不是交回半截结论。"""
    queue = AccessionWorkQueue()
    calls: list[int] = []

    def _boom() -> str:
        calls.append(1)
        raise RuntimeError("召回失败")

    with pytest.raises(RuntimeError):
        queue.submit("ACC-FAIL", _boom)

    assert queue.cached("ACC-FAIL") is False
    assert queue.submit("ACC-FAIL", lambda: calls.append(1) or "ok").result == "ok"
    assert len(calls) == 2, "失败后第二次提交应真的重新编排一次"
    print(f"首次失败 → 复用窗口无残留；再次提交重新编排，共 {len(calls)} 次作业执行")


def test_result_window_is_bounded_by_lru():
    """复用窗口按 LRU 收敛到 max_results，旧的检查号被挤出后重新编排。"""
    queue = AccessionWorkQueue(max_results=3)
    for index in range(5):
        acc = f"ACC-{index}"
        queue.submit(acc, lambda index=index: f"result-{index}")
        time.sleep(0.01)  # 拉开 mtime 无关的入队顺序即可，LRU 认的是提交次序

    assert queue.stats()["cached"] == 3
    assert queue.cached("ACC-0") is False
    assert queue.cached("ACC-4") is True
    assert queue.orchestrations("ACC-0") == 1

    # 被挤出的检查号重新入队 → 重新编排，计数变 2
    queue.submit("ACC-0", lambda: "result-0-again")
    assert queue.orchestrations("ACC-0") == 2
    assert queue.stats()["cached"] == 3
    print(f"复用窗口上限 3 → 当前缓存 {queue.stats()['cached']} 个；ACC-0 重新编排后计数 2")


def test_empty_accession_is_rejected():
    """空检查号会把去重范围放大到全院，直接拒绝入队。"""
    queue = AccessionWorkQueue()
    with pytest.raises(ValueError):
        queue.submit("   ", lambda: "never")
    print("空检查号 → ValueError（拒绝入队）")


def test_default_max_items_matches_config_default(full_env):
    """模块缺省值与配置项缺省值必须一致，否则「没配」时两个口径会打架。"""
    from cxrc.config import load_config

    # 走环境变量加载而不是直接构造 Config：真实部署里 Config 是由
    # load_config 从环境变量装配的，缺省值就写在那条路径上。
    assert load_config(full_env).thumbnail_cache_max_items == DEFAULT_MAX_ITEMS
    # 配了大值时，配置项必须真的生效（而不是被模块缺省值盖回去）
    tuned = load_config({**full_env, "THUMBNAIL_CACHE_MAX_ITEMS": "17"}).thumbnail_cache_max_items
    assert tuned == 17
    print(f"DEFAULT_MAX_ITEMS = {DEFAULT_MAX_ITEMS}；THUMBNAIL_CACHE_MAX_ITEMS=17 → {tuned}")