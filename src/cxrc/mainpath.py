"""最窄端到端主路径：召回 → 四键配对 → 取帧 → 统一窗归一 → 差异条目 → 落库。

调用链沿用参考产品的「工具先召回、模型只做决策」结构：本模块是**确定性
主路径**，不含任何模型调用；模型网关与分类任务在后续任务接入，届时只在
`compare/delta.py` 的方向判定处替换为「方向由模型定、描述由代码模板兜底」。

一次调用产出**恰好一条**差异条目，状态停在 `待医师确认`。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime

from .compare.delta import DifferenceItem, build_item
from .config import Config
from .dicomweb.qido import QidoClient
from .dicomweb.thumbs import ThumbnailRecord, cache_thumbnail
from .dicomweb.wado import WadoClient, render_with_window, unify_window
from .matching.identity import EntityHandle, PairedSeries, bind_four_keys
from .state.concurrency import keyed_guard
from .state.db import ItemStore, dump_item

TOOL_VERSION = "compare-delta-0.1.0"


@dataclass(frozen=True)
class MainPathResult:
    """主路径产物：条目 + 配对过程的可核对凭据。"""

    item: DifferenceItem
    #: 配对凭据。命中重复推理直接回放时为 ``None``——本次**没有**重新配对，
    #: 也就没有一份属于本次的配对凭据可给；沿用旧值会让人误以为刚跑过一遍。
    paired: PairedSeries | None
    inserted: bool
    changed_pixel_ratio: float
    delta_score: float
    #: 缩略图落盘凭据（本次、历史各一）。未启用缩略图缓存时为空元组——
    #: **原始帧无论如何都不落盘**，缓存开关只决定要不要留缩略图。
    thumbnails: tuple[ThumbnailRecord, ...] = ()
    #: 本次结果来自台账回放（重复推理）而非本次新算。为 True 时 ``inserted``
    #: 必为 False、未发过一次 QIDO/WADO 读请求。
    replayed: bool = False

    def render_line(self) -> str:
        return dump_item(self.item)


def _utcnow() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def run_mainpath(
    *,
    config: Config,
    handle: EntityHandle,
    prior_handle: EntityHandle,
    accession_no: str,
    now_study_uid: str,
    prior_study_uid: str,
    created_at: str = "",
    store: ItemStore | None = None,
    thumbnail_cache_dir: str | None = None,
) -> MainPathResult:
    """跑通最窄主路径并把条目落 SQLite。

    失败一律抛出（`PairingRejected` / `DicomwebError` / `ValueError`），
    不静默吞掉、不在失败时留下半条记录。
    """
    own_store = store is None
    store = store or ItemStore(config.db_path)
    try:
        with QidoClient(config.pacs_dicomweb_base_url, config.pacs_dicomweb_auth_token) as qido:
            now_candidates = qido.recall_series(now_study_uid)
            prior_candidates = qido.recall_series(prior_study_uid)

            paired = bind_four_keys(
                handle,
                prior_handle=prior_handle,
                accession_no=accession_no,
                now_candidates=now_candidates,
                prior_candidates=prior_candidates,
                now_study_uid=now_study_uid,
                prior_study_uid=prior_study_uid,
            )

            now_sop = qido.recall_instances(
                now_study_uid, paired.now.series_instance_uid
            )[0]
            prior_sop = qido.recall_instances(
                prior_study_uid, paired.prior.series_instance_uid
            )[0]

        paired = replace(paired, now_sop_instance_uid=now_sop, prior_sop_instance_uid=prior_sop)

        with WadoClient(config.pacs_dicomweb_base_url, config.pacs_dicomweb_auth_token) as wado:
            frame_now = wado.retrieve_instance(
                now_study_uid, paired.now.series_instance_uid, now_sop
            )
            frame_prior = wado.retrieve_instance(
                prior_study_uid, paired.prior.series_instance_uid, prior_sop
            )

        window = unify_window(frame_now, frame_prior)
        pixels_now = render_with_window(frame_now, window)
        pixels_prior = render_with_window(frame_prior, window)

        # 缩略图是**唯一**允许落盘的图像产物；原始帧只存在于上面两个局部
        # 变量里，随本次调用结束即释放。不启用缓存时这里什么都不写。
        thumbnails: tuple[ThumbnailRecord, ...] = ()
        if thumbnail_cache_dir:
            thumbnails = (
                cache_thumbnail(
                    frame_now,
                    window,
                    thumbnail_cache_dir,
                    max_items=config.thumbnail_cache_max_items,
                ),
                cache_thumbnail(
                    frame_prior,
                    window,
                    thumbnail_cache_dir,
                    max_items=config.thumbnail_cache_max_items,
                ),
            )

        item = build_item(
            accession_no=paired.accession_no,
            now_study_uid=now_study_uid,
            now_series_uid=paired.now.series_instance_uid,
            now_sop_uid=now_sop,
            prior_study_uid=prior_study_uid,
            prior_series_uid=paired.prior.series_instance_uid,
            prior_sop_uid=prior_sop,
            window=window,
            pixels_now=pixels_now,
            pixels_prior=pixels_prior,
            near_threshold=config.compare_near_threshold,
            detection_threshold=config.compare_detection_threshold,
            tool_version=TOOL_VERSION,
            created_at=created_at or _utcnow(),
        )

        store.assert_no_patient_identity()
        inserted = store.insert_item(item)

        return MainPathResult(
            item=item,
            paired=paired,
            inserted=inserted,
            changed_pixel_ratio=item.changed_pixel_ratio,
            delta_score=item.delta_score,
            thumbnails=thumbnails,
        )
    finally:
        if own_store:
            store.close()


def _replay_guard_key(accession_no: str, now_study_uid: str, prior_study_uid: str) -> str:
    """重复推理的进程内互斥键。

    用「检查号 + 本次 StudyInstanceUID + 历史 StudyInstanceUID」而不是结论的
    幂等键：结论的幂等键含**序列** UID，而序列 UID 要召回之后才知道——按它加锁
    就等于没锁（两个线程会各自查到不同的空结果）。这里锁的是「同一次复查这一对
    检查」，粒度略粗，但正好覆盖重复推理的判定范围，代价是最多一次重跑。
    """
    return f"replay|{accession_no}|{now_study_uid}|{prior_study_uid}"


def _item_from_row(row: dict[str, object]) -> DifferenceItem:
    """把台账行还原成条目对象（回放时不重新计算差值，只还原已落定的结论）。"""
    return DifferenceItem(
        item_id=str(row["item_id"]),
        idempotency_key=str(row["idempotency_key"]),
        accession_no=str(row["accession_no"]),
        now_study_uid=str(row["now_study_uid"]),
        now_series_uid=str(row["now_series_uid"]),
        now_sop_uid=str(row["now_sop_uid"]),
        prior_study_uid=str(row["prior_study_uid"]),
        prior_series_uid=str(row["prior_series_uid"]),
        prior_sop_uid=str(row["prior_sop_uid"]),
        window_center=float(row["window_center"]),
        window_width=float(row["window_width"]),
        changed_pixel_ratio=float(row["changed_pixel_ratio"]),
        delta_score=float(row["delta_score"]),
        verdict=str(row["verdict"]),
        summary=str(row["summary"]),
        status=str(row["status"]),
        created_at=str(row["created_at"]),
        # 原因码两列由迁移 5 补齐；老库行取不到时按空串处理，不让回放断在这里
        reason_codes=str(row.get("reason_codes") or ""),
        reason_text=str(row.get("reason_text") or ""),
    )


def run_mainpath_once(
    *,
    config: Config,
    handle: EntityHandle,
    prior_handle: EntityHandle,
    accession_no: str,
    now_study_uid: str,
    prior_study_uid: str,
    created_at: str = "",
    store: ItemStore | None = None,
    thumbnail_cache_dir: str | None = None,
) -> MainPathResult:
    """跑主路径，但同一对检查的**重复推理直接回放台账里的原结论**。

    与 :func:`run_mainpath` 的唯一区别是编排前的查重：同一对检查已经被本工具
    版本推理过时，一次 QIDO/WADO 读请求都不发，直接把原条目交回去（``replayed``
    为 True）。理由很实在——同一对检查重算一遍必然得到同一条结论，那几秒的
    召回与取帧、几兆的像素往返纯属白做，还会在 PACS 侧留下一串无意义的读日志，
    让信息科排查时误以为系统在轮询。

    查重与落库放在同一把进程内互斥锁里：两个线程同时进来时，一个跑完整主
    路径并落库，另一个随后查到那一行并回放，两边都不会重复编排。跨进程的
    兜底仍是台账唯一约束：后落的一方拿 ``inserted=False``，此时返回值仍以
    台账行（``replayed=True``）为准，不会出现「两次都算出条目」的表象。
    """
    own_store = store is None
    store = store or ItemStore(config.db_path)
    try:
        with keyed_guard(_replay_guard_key(accession_no, now_study_uid, prior_study_uid)):
            existing = store.find_inferred_item(
                accession_no=accession_no,
                now_study_uid=now_study_uid,
                prior_study_uid=prior_study_uid,
                tool_version=TOOL_VERSION,
            )
            if existing is not None:
                return MainPathResult(
                    item=_item_from_row(existing),
                    paired=None,
                    inserted=False,
                    changed_pixel_ratio=float(existing["changed_pixel_ratio"]),
                    delta_score=float(existing["delta_score"]),
                    replayed=True,
                )

            result = run_mainpath(
                config=config,
                handle=handle,
                prior_handle=prior_handle,
                accession_no=accession_no,
                now_study_uid=now_study_uid,
                prior_study_uid=prior_study_uid,
                created_at=created_at,
                store=store,
                thumbnail_cache_dir=thumbnail_cache_dir,
            )
            if result.inserted:
                return result

            # 并发下另一个进程先落了同一条：以台账里的原结论为准
            settled = store.get(result.item.item_id)
            if settled is None:
                return result
            return MainPathResult(
                item=_item_from_row(settled),
                paired=None,
                inserted=False,
                changed_pixel_ratio=float(settled["changed_pixel_ratio"]),
                delta_score=float(settled["delta_score"]),
                replayed=True,
            )
    finally:
        if own_store:
            store.close()


__all__ = [
    "MainPathResult",
    "TOOL_VERSION",
    "run_mainpath",
    "run_mainpath_once",
]