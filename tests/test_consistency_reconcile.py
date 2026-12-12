"""条目级一致性对账测试（M2 · task 51）。

三类不符各一组用例，全部断言**降级为「无法判定」+ 条目状态未推进**，
外加一组正常条目对账通过，以及留痕与批次行为。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cxrc.agent.consistency import (  # noqa: E402
    RECONCILE_CODE_ORDER,
    RECONCILE_FALLBACK_TEXT,
    ReconcileAuditRecord,
    ReconcileCode,
    ReconcileInput,
    is_reconcile_code,
    reconcile_batch,
    reconcile_code_text,
    reconcile_item,
    text_direction,
)
from cxrc.compare.anchor import FINDING_KEYS  # noqa: E402
from cxrc.compare.delta import (  # noqa: E402
    STATUS_PENDING_CONFIRMATION,
    VERDICT_CLEAR,
    VERDICT_CLEAR_REGRESSION,
    VERDICT_INDETERMINATE,
    VERDICT_NO_CHANGE,
    DifferenceItem,
)
from cxrc.state.db import ItemStore  # noqa: E402


def full_deltas(**overrides: float) -> dict[str, float]:
    """构造一个完整的 18 类 Δ 向量（默认全 0，指定项覆盖）。"""
    deltas = dict.fromkeys(FINDING_KEYS, 0.0)
    deltas.update(overrides)
    return deltas


def make_item(item_id: str = "itm-051") -> DifferenceItem:
    return DifferenceItem(
        item_id=item_id,
        idempotency_key=f"idem-{item_id}",
        accession_no="ACC-SAMPLE-0001",
        now_study_uid="1.2.826.0.1.3680043.9.7001.1",
        now_series_uid="1.2.826.0.1.3680043.9.7001.1.1",
        now_sop_uid="1.2.826.0.1.3680043.9.7001.1.1.1",
        prior_study_uid="1.2.826.0.1.3680043.9.7002.1",
        prior_series_uid="1.2.826.0.1.3680043.9.7002.1.1",
        prior_sop_uid="1.2.826.0.1.3680043.9.7002.1.1.1",
        window_center=40.0,
        window_width=400.0,
        changed_pixel_ratio=0.031,
        delta_score=0.42,
        verdict=VERDICT_CLEAR,
        summary="条目待确认",
        status=STATUS_PENDING_CONFIRMATION,
        created_at="2026-10-13 09:00:00",
    )


# --------------------------------------------------------------------------
# 正常条目：对账通过，原样保留判定与文本
# --------------------------------------------------------------------------


def test_consistent_item_passes_and_keeps_verdict() -> None:
    payload = ReconcileInput(
        item_id="itm-ok",
        deltas=full_deltas(effusion=0.42),
        dominant_finding="effusion",
        delta=0.42,
        verdict=VERDICT_CLEAR,
        description="胸腔积液较前增多，右侧肋膈角变钝。",
        referenced_findings=("effusion",),
    )
    outcome = reconcile_item(payload)

    assert outcome.consistent is True
    assert outcome.findings == ()
    assert outcome.reason_codes == ()
    assert outcome.verdict == VERDICT_CLEAR
    assert outcome.description == "胸腔积液较前增多，右侧肋膈角变钝。"
    assert outcome.audited is False
    assert outcome.writeback_allowed is False


# --------------------------------------------------------------------------
# ① 维度不符
# --------------------------------------------------------------------------


def test_dimension_mismatch_downgrades_to_indeterminate() -> None:
    deltas = full_deltas(effusion=0.42)
    deltas.pop("nodule")
    deltas["unlisted_finding"] = 0.01
    payload = ReconcileInput(
        item_id="itm-dim",
        deltas=deltas,
        dominant_finding="effusion",
        delta=0.42,
        verdict=VERDICT_CLEAR,
        description="胸腔积液较前增多。",
        referenced_findings=("effusion",),
    )
    outcome = reconcile_item(payload)

    assert outcome.consistent is False
    assert "DIMENSION_MISMATCH" in outcome.reason_codes
    assert outcome.verdict == VERDICT_INDETERMINATE
    assert outcome.indeterminate is True
    assert outcome.description == RECONCILE_FALLBACK_TEXT
    assert outcome.status == STATUS_PENDING_CONFIRMATION
    assert outcome.writeback_allowed is False


def test_missing_vectors_downgrades_to_indeterminate() -> None:
    outcome = reconcile_item(
        ReconcileInput(
            item_id="itm-empty",
            deltas={},
            dominant_finding="effusion",
            delta=0.42,
            verdict=VERDICT_CLEAR,
            description="胸腔积液较前增多。",
        )
    )
    assert "MISSING_VECTORS" in outcome.reason_codes
    assert outcome.verdict == VERDICT_INDETERMINATE


def test_verdict_category_mismatch_when_delta_band_disagrees() -> None:
    """判定标成「明确变化」，但 |Δ| 只落在「轻微变化」档。"""
    payload = ReconcileInput(
        item_id="itm-band",
        deltas=full_deltas(effusion=0.08),
        dominant_finding="effusion",
        delta=0.08,
        verdict=VERDICT_CLEAR,
        description="胸腔积液较前增多。",
        referenced_findings=("effusion",),
    )
    outcome = reconcile_item(payload)

    assert "VERDICT_CATEGORY_MISMATCH" in outcome.reason_codes
    assert outcome.verdict == VERDICT_INDETERMINATE
    detail = next(f.detail for f in outcome.findings if f.code is ReconcileCode.VERDICT_CATEGORY_MISMATCH)
    assert "轻微变化" in detail


def test_indeterminate_verdict_is_not_category_checked() -> None:
    """已判「无法判定」的条目不再拿档位去比，避免把触发降级误判成不一致。"""
    outcome = reconcile_item(
        ReconcileInput(
            item_id="itm-gray",
            deltas=full_deltas(effusion=0.02),
            dominant_finding="effusion",
            delta=0.02,
            verdict=VERDICT_INDETERMINATE,
            description="概率落在检测阈值灰区，本条目不予给出结论。",
            referenced_findings=("effusion",),
        )
    )
    assert "VERDICT_CATEGORY_MISMATCH" not in outcome.reason_codes
    assert outcome.verdict == VERDICT_INDETERMINATE


# --------------------------------------------------------------------------
# ② finding 未知
# --------------------------------------------------------------------------


def test_unknown_finding_reference_downgrades_to_indeterminate() -> None:
    payload = ReconcileInput(
        item_id="itm-unknown",
        deltas=full_deltas(effusion=0.42),
        dominant_finding="effusion",
        delta=0.42,
        verdict=VERDICT_CLEAR,
        description="另见胸膜线样增厚表现。",
        referenced_findings=("effusion", "pleural_line_sign"),
    )
    outcome = reconcile_item(payload)

    assert "UNKNOWN_FINDING" in outcome.reason_codes
    assert outcome.verdict == VERDICT_INDETERMINATE
    assert outcome.description == RECONCILE_FALLBACK_TEXT
    assert outcome.status == STATUS_PENDING_CONFIRMATION
    detail = next(f.detail for f in outcome.findings if f.code is ReconcileCode.UNKNOWN_FINDING)
    assert "pleural_line_sign" in detail


def test_dominant_finding_not_referenced_is_flagged() -> None:
    payload = ReconcileInput(
        item_id="itm-dominant",
        deltas=full_deltas(effusion=0.42),
        dominant_finding="effusion",
        delta=0.42,
        verdict=VERDICT_CLEAR,
        description="另见胸膜增厚表现。",
        referenced_findings=("pleural_thickening",),
    )
    outcome = reconcile_item(payload)

    assert "DOMINANT_NOT_REFERENCED" in outcome.reason_codes
    assert outcome.verdict == VERDICT_INDETERMINATE


# --------------------------------------------------------------------------
# ③ 文本方向冲突
# --------------------------------------------------------------------------


def test_direction_conflict_downgrades_to_indeterminate() -> None:
    payload = ReconcileInput(
        item_id="itm-dir",
        deltas=full_deltas(effusion=0.42),
        dominant_finding="effusion",
        delta=0.42,
        verdict=VERDICT_CLEAR,
        description="胸腔积液较前减轻，右侧肋膈角较前变锐。",
        referenced_findings=("effusion",),
    )
    outcome = reconcile_item(payload)

    assert "DIRECTION_CONFLICT" in outcome.reason_codes
    assert outcome.verdict == VERDICT_INDETERMINATE
    assert outcome.description == RECONCILE_FALLBACK_TEXT
    assert outcome.status == STATUS_PENDING_CONFIRMATION
    assert outcome.writeback_allowed is False


def test_regression_verdict_accepts_regress_text() -> None:
    outcome = reconcile_item(
        ReconcileInput(
            item_id="itm-regress",
            deltas=full_deltas(effusion=-0.42),
            dominant_finding="effusion",
            delta=-0.42,
            verdict=VERDICT_CLEAR_REGRESSION,
            description="胸腔积液较前减少，右侧肋膈角较前变锐。",
            referenced_findings=("effusion",),
        )
    )
    assert outcome.consistent is True
    assert outcome.verdict == VERDICT_CLEAR_REGRESSION


def test_no_change_verdict_rejects_directional_text() -> None:
    outcome = reconcile_item(
        ReconcileInput(
            item_id="tm-none",
            deltas=full_deltas(effusion=0.01),
            dominant_finding="effusion",
            delta=0.01,
            verdict=VERDICT_NO_CHANGE,
            description="积液较前增多。",
            referenced_findings=("effusion",),
        )
    )
    assert "DIRECTION_CONFLICT" in outcome.reason_codes
    assert outcome.verdict == VERDICT_INDETERMINATE


def test_self_contradicting_text_is_direction_conflict() -> None:
    outcome = reconcile_item(
        ReconcileInput(
            item_id="itm-both",
            deltas=full_deltas(effusion=0.42),
            dominant_finding="effusion",
            delta=0.42,
            verdict=VERDICT_CLEAR,
            description="积液较前增多，同时较前减少。",
            referenced_findings=("effusion",),
        )
    )
    assert "DIRECTION_CONFLICT" in outcome.reason_codes
    assert text_direction("积液较前增多，同时较前减少。") == ("advance", "regress")


def test_indeterminate_verdict_must_not_assert_direction() -> None:
    outcome = reconcile_item(
        ReconcileInput(
            item_id="itm-ind-dir",
            deltas=full_deltas(effusion=0.02),
            dominant_finding="effusion",
            delta=0.02,
            verdict=VERDICT_INDETERMINATE,
            description="积液较前增多。",
            referenced_findings=("effusion",),
        )
    )
    assert "DIRECTION_CONFLICT" in outcome.reason_codes
    assert outcome.verdict == VERDICT_INDETERMINATE


# --------------------------------------------------------------------------
# 留痕与状态不变式
# --------------------------------------------------------------------------


def test_audit_record_keeps_original_text_and_codes() -> None:
    captured: list[ReconcileAuditRecord] = []
    payload = ReconcileInput(
        item_id="itm-audit",
        deltas=full_deltas(effusion=0.42),
        dominant_finding="effusion",
        delta=0.42,
        verdict=VERDICT_CLEAR,
        description="积液较前减轻。",
        referenced_findings=("effusion",),
    )
    outcome = reconcile_item(
        payload,
        audit_recorder=captured.append,
        created_at="2026-10-13 09:05:00",
        audit_id="audit-051-1",
    )

    assert outcome.audited is True
    assert len(captured) == 1
    record = captured[0]
    assert record.item_id == "itm-audit"
    assert record.audit_id == "audit-051-1"
    assert record.code_names == ("DIRECTION_CONFLICT",)
    assert record.code_labels == ("文本方向与代码判定方向冲突",)
    # 原文完整保留供内审回看；对外只给兜底文案
    assert record.original_description == "积液较前减轻。"
    assert record.final_description == RECONCILE_FALLBACK_TEXT
    assert record.original_verdict == VERDICT_CLEAR
    assert record.fallback_verdict == VERDICT_INDETERMINATE
    assert outcome.original_description == "积液较前减轻。"


def test_no_audit_record_when_consistent() -> None:
    captured: list[ReconcileAuditRecord] = []
    outcome = reconcile_item(
        ReconcileInput(
            item_id="itm-clean",
            deltas=full_deltas(effusion=0.42),
            dominant_finding="effusion",
            delta=0.42,
            verdict=VERDICT_CLEAR,
            description="积液较前增多。",
            referenced_findings=("effusion",),
        ),
        audit_recorder=captured.append,
    )
    assert captured == []
    assert outcome.audited is False


@pytest.mark.parametrize(
    "payload",
    [
        ReconcileInput(
            item_id="itm-s1",
            deltas=full_deltas(effusion=0.42) | {"stray": 0.1},
            dominant_finding="effusion",
            delta=0.42,
            verdict=VERDICT_CLEAR,
            description="积液较前增多。",
            referenced_findings=("effusion",),
        ),
        ReconcileInput(
            item_id="itm-s2",
            deltas=full_deltas(effusion=0.42),
            dominant_finding="effusion",
            delta=0.42,
            verdict=VERDICT_CLEAR,
            description="另见线样影。",
            referenced_findings=("effusion", "unknown_sign"),
        ),
        ReconcileInput(
            item_id="itm-s3",
            deltas=full_deltas(effusion=0.42),
            dominant_finding="effusion",
            delta=0.42,
            verdict=VERDICT_CLEAR,
            description="积液较前减轻。",
            referenced_findings=("effusion",),
        ),
    ],
    ids=["dimension", "unknown_finding", "direction"],
)
def test_reconcile_failure_does_not_advance_item_status(payload: ReconcileInput) -> None:
    """对账失败**不推进条目状态**：库里仍是「待医师确认」，且没有状态迁移记录。"""
    store = ItemStore(":memory:")
    item = make_item(payload.item_id)
    assert store.insert_item(item) is True
    assert store.count_transitions(payload.item_id) == 0

    outcome = reconcile_item(payload)

    assert outcome.verdict == VERDICT_INDETERMINATE
    assert outcome.status == STATUS_PENDING_CONFIRMATION
    assert outcome.writeback_allowed is False

    row = store.get(payload.item_id)
    assert row is not None
    assert row["status"] == STATUS_PENDING_CONFIRMATION
    assert store.count_transitions(payload.item_id) == 0
    store.close()


# --------------------------------------------------------------------------
# 批次与原因码工具
# --------------------------------------------------------------------------


def test_reconcile_batch_judges_each_item_independently() -> None:
    captured: list[ReconcileAuditRecord] = []
    outcomes = reconcile_batch(
        [
            ReconcileInput(
                item_id="b-1",
                deltas=full_deltas(effusion=0.42),
                dominant_finding="effusion",
                delta=0.42,
                verdict=VERDICT_CLEAR,
                description="积液较前增多。",
                referenced_findings=("effusion",),
            ),
            ReconcileInput(
                item_id="b-2",
                deltas=full_deltas(effusion=0.42),
                dominant_finding="effusion",
                delta=0.42,
                verdict=VERDICT_CLEAR,
                description="积液较前减轻。",
                referenced_findings=("effusion",),
            ),
        ],
        audit_recorder=captured.append,
    )
    assert [o.verdict for o in outcomes] == [VERDICT_CLEAR, VERDICT_INDETERMINATE]
    assert [r.item_id for r in captured] == ["b-2"]


def test_reason_codes_are_enumerable_and_stable() -> None:
    assert RECONCILE_CODE_ORDER == (
        "MISSING_VECTORS",
        "DIMENSION_MISMATCH",
        "UNKNOWN_FINDING",
        "DOMINANT_NOT_REFERENCED",
        "VERDICT_CATEGORY_MISMATCH",
        "DIRECTION_CONFLICT",
    )
    assert reconcile_code_text("DIRECTION_CONFLICT") == "文本方向与代码判定方向冲突"
    assert reconcile_code_text("NOT_A_CODE") == ""
    assert is_reconcile_code("文本方向与代码判定方向冲突") is True
    assert is_reconcile_code("瞎写的说法") is False


def test_outcome_as_dict_keeps_codes_and_labels_aligned() -> None:
    outcome = reconcile_item(
        ReconcileInput(
            item_id="itm-dict",
            deltas={},
            dominant_finding="effusion",
            delta=0.42,
            verdict=VERDICT_CLEAR,
            description="积液较前增多。",
        )
    )
    payload = outcome.as_dict()
    assert payload["consistent"] is False
    assert payload["indeterminate"] is True
    assert payload["reason_codes"] == ["MISSING_VECTORS"]
    assert payload["reason_labels"] == ["概率向量缺失"]
    assert payload["status"] == STATUS_PENDING_CONFIRMATION
    assert payload["writeback_allowed"] is False
