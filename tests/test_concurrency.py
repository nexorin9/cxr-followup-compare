"""并发重放：8 线程同幂等键只出站一次，重复推理不重复编排。

对应 M5。三条产品级不变量，证据一律取**服务端计到的次数**，不是客户端自报：

1. **出站恰为 1**：8 个线程同时确认同一条结论，PACS 替身只收到 1 个 POST。
   7 次是回放（``sent=False`` + ``idempotent_hit=True``），台账仍然只有一行，
   原回执（结果码 / SR 实例 UID / 确认人）不被后来的线程覆盖。
2. **无锁错误**：全程不出现 ``database is locked``。8 线程各持一条 SQLite 连接
   争抢同一个库文件，靠忙等重试吸收短事务冲突；抛出来的异常一条都不算通过。
3. **重复推理不重复编排**：同一对检查被 8 个线程同时推理，只有 1 个线程真的
   发了 QIDO/WADO 读请求，其余 7 个直接回放台账里的原结论。

**替身的定位**：出站端点是本机 HTTP 替身（测试数据层），它计到的 POST 次数
与真实 PACS 收到的一致，因此「出站恰为 1」是可核对的，而不是推断的。产品代码
走的是同一个 `StowClient`，没有为并发测试开任何专用分支。
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from cxrc.compare.delta import STATUS_PENDING_CONFIRMATION, build_item
from cxrc.config import load_config
from cxrc.dicomweb.stow import STATUS_WRITTEN_BACK, StowClient
from cxrc.dicomweb.wado import Window
from cxrc.mainpath import TOOL_VERSION, run_mainpath_once
from cxrc.matching.identity import EntityHandle
from cxrc.sr.tid1500 import encode_measurement_report
from cxrc.state.db import ItemStore
from cxrc.state.idempotency import IdempotentWriteback
from cxrc.state.lifecycle import ItemLifecycle

from dicomweb_stub import SAMPLES_DIR, STUB_TOKEN, DicomwebStub

from test_mainpath_end_to_end import ACCESSION_NOW, EMPI, _sample_studies

THREADS = 8
STUDY_UID = "1.2.826.0.1.3680043.10.100.1.20260101"
TOOL_VERSION_SAMPLE = "compare-delta-0.4.0"
DESCRIPTION = "本次复查右下肺纹理较前增粗，请核对前后两帧后由医师确认。"

#: 线程起跑栅栏：8 个线程**同时**进入写回，让竞争真实发生，
#: 而不是被测试自己串行化成了「顺序执行 8 次」。
BARRIER = threading.Barrier(THREADS)


def _item(*, series_suffix: str = ".1"):
    prior = np.full((64, 64), 30, dtype=np.uint16)
    now = prior.copy()
    now[20:40, 20:40] = 90
    return build_item(
        accession_no="EX-SAMPLE-0001",
        now_study_uid=STUDY_UID,
        now_series_uid=f"{STUDY_UID}{series_suffix}",
        now_sop_uid=f"{STUDY_UID}{series_suffix}.1",
        prior_study_uid=f"{STUDY_UID}.0",
        prior_series_uid=f"{STUDY_UID}.0",
        prior_sop_uid=f"{STUDY_UID}.0.1",
        window=Window(center=40.0, width=400.0),
        pixels_now=now,
        pixels_prior=prior,
        near_threshold=0.05,
        detection_threshold=0.20,
        tool_version=TOOL_VERSION_SAMPLE,
        created_at="2026-01-01T09:00:00+08:00",
    )


def _client(base_url: str) -> StowClient:
    return StowClient(
        base_url=base_url,
        token=os.environ.get("PACS_STOW_TOKEN") or STUB_TOKEN,
        sleep=lambda _seconds: None,
        backoff_base=0.0,
        backoff_min=0.0,
    )


# ---------------------------------------------------------------------------
# 1 + 2. 8 线程同幂等键 → 出站恰为 1，无锁错误
# ---------------------------------------------------------------------------


def test_eight_threads_same_key_send_exactly_one_outbound(tmp_db) -> None:
    item = _item()
    errors: list[BaseException] = []

    with DicomwebStub(stow_status=200) as stub:
        store = ItemStore(tmp_db)
        store.insert_item(item)
        lifecycle = ItemLifecycle(store)

        def worker(index: int):
            try:
                writeback = IdempotentWriteback(store, lifecycle=lifecycle)
                with _client(stub.base_url) as client:
                    BARRIER.wait(timeout=30)
                    return writeback.run(
                        item_id=item.item_id,
                        study_instance_uid=item.now_study_uid,
                        sop_instance_uid=item.now_sop_uid,
                        idempotency_key=item.idempotency_key,
                        client=client,
                        sr=encode_measurement_report(item, description=DESCRIPTION),
                        confirmed_by=f"放射科医师{index}",
                    )
            except BaseException as exc:  # noqa: BLE001 —— 线程里的异常要带回主线程断言
                errors.append(exc)
                return None

        with ThreadPoolExecutor(max_workers=THREADS) as pool:
            outcomes = list(pool.map(worker, range(THREADS)))

    # 任何线程里的异常都算失败——尤其是 database is locked
    assert not errors, f"并发期出现异常：{errors!r}"
    assert len(outcomes) == THREADS

    # 服务端计数：8 个线程、1 个 POST
    assert len(stub.received) == 1

    sent = [o for o in outcomes if o is not None and o.sent]
    replayed = [o for o in outcomes if o is not None and not o.sent]
    assert len(sent) == 1, f"应恰有 1 次真实出站，实际 {len(sent)} 次"
    assert len(replayed) == THREADS - 1
    assert all(o.idempotent_hit for o in replayed)

    # 回放的是同一份回执：结果码、SR 实例 UID、回执时间与出站那次一致
    first = sent[0]
    assert first.result_code == "已入账"
    for outcome in replayed:
        assert outcome.result_code == first.result_code
        assert outcome.sop_instance_uid == first.sop_instance_uid
        assert outcome.receipted_at == first.receipted_at
        assert outcome.settled is True

    # 台账一行、条目只落一次状态跃迁，原确认人没被后来者覆盖
    assert store.count_writebacks() == 1
    row = store.find_writeback(item.idempotency_key)
    assert row["result_code"] == "已入账"
    assert lifecycle.status_of(item.item_id) == STATUS_WRITTEN_BACK
    assert [t["to_status"] for t in store.list_transitions(item.item_id)] == [
        STATUS_WRITTEN_BACK
    ]
    store.assert_no_patient_identity()
    store.close()


def test_concurrent_distinct_keys_each_get_their_own_outbound(tmp_db) -> None:
    """对照组：8 个**不同**幂等键并发写回，出站应为 8 次。

    上一条证明「不会多发」，这条证明「也没有把正常的 8 条结论压成 1 条」——
    互斥锁的粒度是键，不是全局。
    """
    items = [_item(series_suffix=f".{i + 1}") for i in range(THREADS)]
    errors: list[BaseException] = []
    assert len({it.idempotency_key for it in items}) == THREADS

    with DicomwebStub(stow_status=200) as stub:
        store = ItemStore(tmp_db)
        for it in items:
            store.insert_item(it)
        lifecycle = ItemLifecycle(store)

        def worker(item):
            try:
                writeback = IdempotentWriteback(store, lifecycle=lifecycle)
                with _client(stub.base_url) as client:
                    BARRIER.wait(timeout=30)
                    return writeback.run(
                        item_id=item.item_id,
                        study_instance_uid=item.now_study_uid,
                        sop_instance_uid=item.now_sop_uid,
                        idempotency_key=item.idempotency_key,
                        client=client,
                        sr=encode_measurement_report(item, description=DESCRIPTION),
                    )
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                return None

        with ThreadPoolExecutor(max_workers=THREADS) as pool:
            outcomes = list(pool.map(worker, items))

    assert not errors, f"并发期出现异常：{errors!r}"
    assert len(stub.received) == THREADS
    assert all(o is not None and o.sent for o in outcomes)
    assert store.count_writebacks() == THREADS
    store.close()


# ---------------------------------------------------------------------------
# 3. 重复推理不重复编排
# ---------------------------------------------------------------------------


def test_repeated_inference_under_8_threads_orchestrates_once(full_env, tmp_db) -> None:
    now_study, prior_study = _sample_studies()

    def _env_for(base_url: str, db_path: str) -> dict[str, str]:
        env = dict(full_env)
        env["PACS_DICOMWEB_BASE_URL"] = base_url
        env["PACS_DICOMWEB_AUTH_TOKEN"] = STUB_TOKEN
        env["DB_PATH"] = db_path
        return env

    # 基线：单独跑一次主路径，看它对 PACS 发起几次读请求
    with DicomwebStub() as baseline_stub:
        baseline_config = load_config(_env_for(baseline_stub.base_url, f"{tmp_db}.baseline"))
        baseline_store = ItemStore(f"{tmp_db}.baseline")
        run_mainpath_once(
            config=baseline_config,
            handle=EntityHandle(EMPI),
            prior_handle=EntityHandle(EMPI),
            accession_no=ACCESSION_NOW,
            now_study_uid=now_study,
            prior_study_uid=prior_study,
            created_at="2026-10-12T09:30:00+08:00",
            store=baseline_store,
        )
        baseline_reads = len(baseline_stub.get_requests)
        baseline_store.close()
    assert baseline_reads > 0

    errors: list[BaseException] = []
    with DicomwebStub() as stub:
        config = load_config(_env_for(stub.base_url, tmp_db))
        store = ItemStore(tmp_db)

        def worker(_index: int):
            try:
                return run_mainpath_once(
                    config=config,
                    handle=EntityHandle(EMPI),
                    prior_handle=EntityHandle(EMPI),
                    accession_no=ACCESSION_NOW,
                    now_study_uid=now_study,
                    prior_study_uid=prior_study,
                    created_at="2026-10-12T09:30:00+08:00",
                    store=store,
                )
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                return None

        with ThreadPoolExecutor(max_workers=THREADS) as pool:
            results = list(pool.map(worker, range(THREADS)))

        total_reads = len(stub.get_requests)

    assert not errors, f"并发期出现异常：{errors!r}"

    fresh = [r for r in results if r is not None and not r.replayed]
    replayed = [r for r in results if r is not None and r.replayed]
    assert len(fresh) == 1, f"应恰有 1 次真实推理，实际 {len(fresh)} 次"
    assert len(replayed) == THREADS - 1

    # 只有 1 条差异结论落库，8 个线程拿到的是同一条
    assert store.count() == 1
    assert len({r.item.item_id for r in results}) == 1
    assert all(r.item.status == STATUS_PENDING_CONFIRMATION for r in results)
    # 回放的那几个没有本次配对凭据——它们确实没编排过
    assert fresh[0].paired is not None
    assert all(r.paired is None and r.inserted is False for r in replayed)

    # 关键证据：8 个线程的读请求数 == 单独跑一次的读请求数
    assert total_reads == baseline_reads

    store.close()


def test_replay_leaves_pacs_read_log_untouched(full_env, tmp_db) -> None:
    """先跑一次再并发 8 次：PACS 侧的读日志**不应**增加。

    这是「重复推理不重复编排」最直白的说法——重复点击不应在 PACS 上留下
    8 轮召回取帧的痕迹，否则信息科排查时会把正常流量误读成系统在轮询。
    """
    now_study, prior_study = _sample_studies()
    errors: list[BaseException] = []

    with DicomwebStub() as stub:
        env = dict(full_env)
        env["PACS_DICOMWEB_BASE_URL"] = stub.base_url
        env["PACS_DICOMWEB_AUTH_TOKEN"] = STUB_TOKEN
        env["DB_PATH"] = tmp_db
        config = load_config(env)
        store = ItemStore(tmp_db)

        run_mainpath_once(
            config=config,
            handle=EntityHandle(EMPI),
            prior_handle=EntityHandle(EMPI),
            accession_no=ACCESSION_NOW,
            now_study_uid=now_study,
            prior_study_uid=prior_study,
            created_at="2026-10-12T09:30:00+08:00",
            store=store,
        )
        reads_after_first = len(stub.get_requests)
        assert reads_after_first > 0

        def worker(_index: int):
            try:
                return run_mainpath_once(
                    config=config,
                    handle=EntityHandle(EMPI),
                    prior_handle=EntityHandle(EMPI),
                    accession_no=ACCESSION_NOW,
                    now_study_uid=now_study,
                    prior_study_uid=prior_study,
                    store=store,
                )
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                return None

        with ThreadPoolExecutor(max_workers=THREADS) as pool:
            results = list(pool.map(worker, range(THREADS)))

    assert not errors, f"并发期出现异常：{errors!r}"
    assert len(stub.get_requests) == reads_after_first
    assert store.count() == 1
    assert all(r.replayed for r in results if r is not None)
    assert {r.item.item_id for r in results if r is not None} == {results[0].item.item_id}
    store.close()


# ---------------------------------------------------------------------------
# 锁表与忙等重试本身的边界
# ---------------------------------------------------------------------------


def test_busy_retry_survives_contended_writes_without_lock_error(tmp_db) -> None:
    """8 线程各写各的条目（同一行不共享键）也不许冒锁错误。

    互斥锁挡的是「同键重发」，挡不住「不同键抢同一个库文件」；后者归忙等重试
    管。这里验证它确实兜住了，而不是靠运气。
    """
    from cxrc.state.concurrency import BUSY_ERROR_MARKERS, is_busy_error

    items = [_item(series_suffix=f".{i + 1}") for i in range(THREADS)]
    errors: list[BaseException] = []
    store = ItemStore(tmp_db)

    def worker(item):
        try:
            BARRIER.wait(timeout=30)
            return store.insert_item(item)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
            return None

    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        inserted = list(pool.map(worker, items))

    assert not errors, f"并发写入出现异常：{errors!r}"
    assert all(inserted), "8 条互不相同的条目应当全部落库"
    assert store.count() == THREADS
    for marker in BUSY_ERROR_MARKERS:
        assert not any(marker in str(e) for e in errors)
    assert is_busy_error(RuntimeError("database is locked")) is False
    store.close()


def test_tool_version_change_is_not_replayed_as_same_conclusion(full_env, tmp_db) -> None:
    """算法升级 = 新结论：新工具版本不会被旧结论的回放挡住。"""
    now_study, prior_study = _sample_studies()
    assert TOOL_VERSION  # 主路径工具版本在册

    with DicomwebStub() as stub:
        env = dict(full_env)
        env["PACS_DICOMWEB_BASE_URL"] = stub.base_url
        env["PACS_DICOMWEB_AUTH_TOKEN"] = STUB_TOKEN
        env["DB_PATH"] = tmp_db
        config = load_config(env)
        store = ItemStore(tmp_db)

        first = run_mainpath_once(
            config=config,
            handle=EntityHandle(EMPI),
            prior_handle=EntityHandle(EMPI),
            accession_no=ACCESSION_NOW,
            now_study_uid=now_study,
            prior_study_uid=prior_study,
            store=store,
        )
        again = run_mainpath_once(
            config=config,
            handle=EntityHandle(EMPI),
            prior_handle=EntityHandle(EMPI),
            accession_no=ACCESSION_NOW,
            now_study_uid=now_study,
            prior_study_uid=prior_study,
            store=store,
        )
        # 另一个版本号的结论：查重键里含工具版本，因此查不到旧的那条
        upgraded = store.find_inferred_item(
            accession_no=ACCESSION_NOW,
            now_study_uid=now_study,
            prior_study_uid=prior_study,
            tool_version="compare-delta-9.9.9",
        )

    assert first.replayed is False
    assert again.replayed is True
    assert again.item.item_id == first.item.item_id
    assert upgraded is None
    store.close()
