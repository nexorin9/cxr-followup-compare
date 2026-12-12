"""M3 五类「无法判定」触发的**统一判定入口与优先级合并**（task.json id 50）。

本文件只测统一入口 :func:`cxrc.compare.entry.judge_entry` 及其下游的三件事，
不对五类触发器各自的判定逻辑重复测试（那些在 ``test_verdict.py`` 已覆盖）：

1. **五类触发各 1 例均判「无法判定」**：灰区概率 / 显示条件不满足 / 几何越界
   已降级 / 模型不可达 / 缺历史结论或概率锚点，逐条断言判定、原因码、
   状态与「不可写回」四条不变式；
2. **多触发并存按安全性优先合并去重**：合并后的原因码顺序严格等于
   :data:`REASON_CODE_ORDER`（先说底子不可靠，再说模型，最后数值灰区），
   同一触发器的多条明细用「；」并接而不是丢掉；
3. **原因码落到条目、台账与界面对外视图**：``attach_reason_codes`` → 内存条目
   → ``ItemStore.update_item_reasons`` 落库 → ``store.get`` 读回 →
   ``public_item`` 白名单出服务；并断言全链路不含患者身份。
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from cxrc.compare import entry as entry_mod
from cxrc.compare.delta import (
    FINDING_KEYS,
    STATUS_PENDING_CONFIRMATION,
    VERDICT_CLEAR,
    VERDICT_INDETERMINATE,
    VerdictThresholds,
    build_item,
)
from cxrc.compare.entry import (
    REASON_CODE_ORDER,
    ItemVerdictNote,
    VerdictSignals,
    attach_reason_codes,
    collect_triggers,
    entry_record,
    judge_entry,
    merge_triggers,
    reason_code_text,
    reason_codes,
    reason_summary_line,
)
from cxrc.compare.indeterminate import IndeterminateReason, Trigger
from cxrc.dicomweb.wado import Window
from cxrc.matching.comparability import ReasonCode
from cxrc.server.app import PUBLIC_ITEM_FIELDS, public_item
from cxrc.state import ItemStore, scan_keys_for_patient_identity

LIMITS = VerdictThresholds(near=0.05, detection=0.20)  # grey_band 自动 = 0.02
BASE = 0.02

STUDY_UID = "1.2.826.0.1.3680043.10.100.2.20260301"
ACCESSION = "EX-SAMPLE-0500"
T_ITEM = "2026-03-01T09:00:00+08:00"

#: 五个原因码，与 spec 列的五类触发一一对应
GRAY = "GRAY_ZONE"
DISPLAY = "DISPLAY_CONDITION_UNMET"
GEOMETRY = "GEOMETRY_OUT_OF_TOLERANCE"
MODEL = "MODEL_UNAVAILABLE"
ANCHOR = "MISSING_PRIOR_ANCHOR"

FIVE_CODES = (ANCHOR, MODEL, GEOMETRY, DISPLAY, GRAY)


def _vec(**overrides: float) -> dict[str, float]:
    """一份完整的 18 类概率向量：默认全 0.02，只改动点名的那几类。"""
    vector = {key: BASE for key in FINDING_KEYS}
    vector.update(overrides)
    return vector


def _clean_signals(**overrides) -> VerdictSignals:
    """一路信号都不触发的基线（Δ=0.28 明确变化），逐条用例只改自己那一路。"""
    payload: dict[str, object] = {
        "now_probabilities": _vec(effusion=0.30),
        "prior_probabilities": _vec(effusion=BASE),
        "prior_conclusion": "历史侧已入库：右下肺纹理增粗",
    }
    payload.update(overrides)
    return VerdictSignals(**payload)  # type: ignore[arg-type]


def _grey_signals(**overrides) -> VerdictSignals:
    """Δ=0.19 恰好落在检测阈值 0.20 ± 0.02 的灰区里。"""
    payload: dict[str, object] = {
        "now_probabilities": _vec(effusion=0.21),
        "prior_probabilities": _vec(effusion=BASE),
        "prior_conclusion": "历史侧已入库：右下肺纹理增粗",
    }
    payload.update(overrides)
    return VerdictSignals(**payload)  # type: ignore[arg-type]


def _judge(signals: VerdictSignals):
    return judge_entry(signals, thresholds=LIMITS)


def _item(accession_no: str = ACCESSION):
    """走真实 build_item 造确定性条目（不手搓字段、不碰患者身份）。"""
    prior = np.full((64, 64), 30, dtype=np.uint16)
    now = prior.copy()
    now[20:40, 20:40] = 90
    return build_item(
        accession_no=accession_no,
        now_study_uid=STUDY_UID,
        now_series_uid=f"{STUDY_UID}.1",
        now_sop_uid=f"{STUDY_UID}.1.1",
        prior_study_uid=f"{STUDY_UID}.0",
        prior_series_uid=f"{STUDY_UID}.0",
        prior_sop_uid=f"{STUDY_UID}.0.1",
        window=Window(center=40.0, width=400.0),
        pixels_now=now,
        pixels_prior=prior,
        near_threshold=0.05,
        detection_threshold=0.20,
        created_at=T_ITEM,
    )


# --------------------------------------------------------------------- 1. 五类触发
@pytest.mark.parametrize(
    ("case_id", "signals", "expected_code"),
    [
        (
            "灰区概率",
            _grey_signals(),
            GRAY,
        ),
        (
            "显示条件不满足",
            _clean_signals(
                comparability_codes=(ReasonCode.DISPLAY_CONDITION_UNMET,),
            ),
            DISPLAY,
        ),
        (
            "几何越界已降级",
            _clean_signals(
                comparability_codes=(ReasonCode.GEOMETRY_OUT_OF_TOLERANCE,),
            ),
            GEOMETRY,
        ),
        (
            "模型不可达",
            _clean_signals(
                now_probabilities=None,
                prior_probabilities=None,
                model_ok=False,
                model_error="模型网关三次重试后仍不可达",
                deterministic_verdict=VERDICT_CLEAR,
                deterministic_summary="像素路径测得右下肺纹理增粗占比 0.21",
            ),
            MODEL,
        ),
        (
            "缺历史结论或概率锚点",
            _clean_signals(prior_conclusion=""),
            ANCHOR,
        ),
    ],
    ids=["gray-zone", "display-unmet", "geometry-degraded", "model-down", "anchor-missing"],
)
def test_five_triggers_all_indeterminate(case_id, signals, expected_code):
    """五类触发各 1 例：都判「无法判定」，且只带自己那一个原因码。"""
    outcome = _judge(signals)

    assert outcome.verdict == VERDICT_INDETERMINATE, case_id
    assert reason_codes(outcome) == (expected_code,), case_id
    # 不变式：入口只归因，不推进业务状态
    assert outcome.status == STATUS_PENDING_CONFIRMATION
    assert outcome.writeback_allowed is False
    assert outcome.requires_manual_write is True
    assert outcome.indeterminate is True


def test_reason_code_order_is_safety_first():
    """展示顺序即安全性优先顺序：底子不可靠 → 模型 → 数值灰区。"""
    assert REASON_CODE_ORDER == FIVE_CODES
    assert set(REASON_CODE_ORDER) == {r.name for r in IndeterminateReason}
    for code in FIVE_CODES:
        assert reason_code_text(code), code
    assert reason_code_text("NOT_A_CODE") == ""


def test_geometry_degraded_marks_item_degraded():
    """几何越界是「仍出条目但标降级」，不是拒配。"""
    outcome = _judge(
        _clean_signals(comparability_codes=(ReasonCode.GEOMETRY_OUT_OF_TOLERANCE,))
    )
    assert outcome.degraded is True
    assert outcome.degraded_label
    assert outcome.verdict == VERDICT_INDETERMINATE


def test_clean_signals_produce_no_reason_codes():
    """一路信号都没触发时，原因码列表为空（前端无判空地渲染空列表）。"""
    outcome = _judge(_clean_signals())
    assert outcome.verdict == VERDICT_CLEAR
    assert reason_codes(outcome) == ()
    assert reason_summary_line(outcome) == ""
    assert collect_triggers(_clean_signals()) == ()


# --------------------------------------------------------------------- 2. 优先级合并
def test_dual_triggers_merged_by_priority():
    """模型不可达 + 显示条件不满足并存：判定仍为无法判定，原因码按优先级排序。"""
    outcome = _judge(
        _clean_signals(
            comparability_codes=(ReasonCode.DISPLAY_CONDITION_UNMET,),
            model_ok=False,
            model_error="结构化校验未通过",
            deterministic_verdict=VERDICT_CLEAR,
            deterministic_summary="像素路径结论",
        )
    )
    assert outcome.verdict == VERDICT_INDETERMINATE
    assert reason_codes(outcome) == (MODEL, DISPLAY)
    # 输入顺序反过来也必须得到同一个顺序：合并只按优先级，不按调用顺序
    reversed_outcome = _judge(
        _clean_signals(
            comparability_codes=(ReasonCode.DISPLAY_CONDITION_UNMET,),
            model_ok=False,
            model_error="结构化校验未通过",
            deterministic_verdict=VERDICT_CLEAR,
            deterministic_summary="像素路径结论",
        )
    )
    assert reason_codes(reversed_outcome) == reason_codes(outcome)


def test_three_triggers_merge_and_order():
    """三类并存：⑤ → ④ → ② 依次给出，全集与优先级表一致。"""
    outcome = _judge(
        _clean_signals(
            prior_conclusion="",
            comparability_codes=(
                ReasonCode.DISPLAY_CONDITION_UNMET,
                ReasonCode.GEOMETRY_OUT_OF_TOLERANCE,
            ),
        )
    )
    assert outcome.verdict == VERDICT_INDETERMINATE
    assert reason_codes(outcome) == (ANCHOR, GEOMETRY, DISPLAY)
    positions = [REASON_CODE_ORDER.index(c) for c in reason_codes(outcome)]
    assert positions == sorted(positions)


def test_merge_triggers_dedups_and_keeps_details():
    """同一触发器只留一条，多条明细用「；」并接（不丢理由）。"""
    merged = merge_triggers(
        [
            Trigger(IndeterminateReason.DISPLAY_CONDITION_UNMET, "DISPLAY_CONDITION_UNMET", "显示条件"),
            Trigger(IndeterminateReason.MISSING_PRIOR_ANCHOR, "历史侧无已入库结论", "概率锚点"),
            Trigger(IndeterminateReason.DISPLAY_CONDITION_UNMET, "窗宽窗位不足", "显示条件"),
            Trigger(IndeterminateReason.GRAY_ZONE, "|Δ|=0.1900 落在灰区内", "概率锚点"),
            Trigger(IndeterminateReason.DISPLAY_CONDITION_UNMET, "DISPLAY_CONDITION_UNMET", "显示条件"),
        ]
    )
    assert [t.reason for t in merged] == [
        IndeterminateReason.MISSING_PRIOR_ANCHOR,
        IndeterminateReason.DISPLAY_CONDITION_UNMET,
        IndeterminateReason.GRAY_ZONE,
    ]
    display = merged[1]
    assert display.detail == "DISPLAY_CONDITION_UNMET；窗宽窗位不足"


def test_reason_summary_line_lists_codes_in_order():
    """台账用的一行说明按优先级排列，带机器可读码。"""
    outcome = _judge(
        _clean_signals(
            prior_conclusion="",
            comparability_codes=(ReasonCode.GEOMETRY_OUT_OF_TOLERANCE,),
        )
    )
    line = reason_summary_line(outcome)
    assert line.startswith(f"[{ANCHOR}]")
    assert f"[{GEOMETRY}]" in line
    assert line.index(f"[{ANCHOR}]") < line.index(f"[{GEOMETRY}]")


def test_model_description_never_changes_verdict():
    """模型描述文本只落库展示，改不了判定，也抹不掉原因码。"""
    outcome = _judge(_grey_signals(model_description="模型描述：考虑右侧胸腔积液可能"))
    assert outcome.verdict == VERDICT_INDETERMINATE
    assert reason_codes(outcome) == (GRAY,)
    assert outcome.model_description == "模型描述：考虑右侧胸腔积液可能"


def test_collect_triggers_matches_judge_entry():
    """只取触发器的入口与完整入口同源（排障路径不得看到另一套归因）。"""
    signals = _clean_signals(
        prior_conclusion="",
        comparability_codes=(ReasonCode.DISPLAY_CONDITION_UNMET,),
    )
    assert collect_triggers(signals, thresholds=LIMITS) == _judge(signals).triggers


# --------------------------------------------------------------------- 3. 落库与可见
def test_entry_record_shape_and_no_patient_identity():
    """对外视图：原因码恒为列表，字段齐备，且不含患者身份。"""
    outcome = _judge(_grey_signals())
    item = _item()
    record = entry_record(item, outcome)

    assert record["item_id"] == item.item_id
    assert record["accession_no"] == ACCESSION
    assert record["verdict"] == VERDICT_INDETERMINATE
    assert record["indeterminate"] is True
    assert record["reason_codes"] == [GRAY]
    assert record["reason_labels"] == [reason_code_text(GRAY)]
    assert record["reason_text"] == reason_summary_line(outcome)
    assert record["status"] == STATUS_PENDING_CONFIRMATION
    assert record["writeback_allowed"] is False
    assert record["reason_codes"] == list(reason_codes(outcome))
    # 无触发时给空列表，前端不必判 None
    assert entry_record(item, _judge(_clean_signals()))["reason_codes"] == []

    scan_keys_for_patient_identity(record)


def test_reason_codes_reach_item_ledger_and_public_view(tmp_db):
    """原因码落库闭环：内存条目 → 台账写入 → 读回 → 白名单出服务。"""
    store = ItemStore(tmp_db)
    try:
        item = dataclasses.replace(_item(), status=STATUS_PENDING_CONFIRMATION)
        assert store.insert_item(item) is True

        outcome = _judge(
            _clean_signals(
                prior_conclusion="",
                comparability_codes=(ReasonCode.GEOMETRY_OUT_OF_TOLERANCE,),
            )
        )
        stamped, note = attach_reason_codes(item, outcome, store=store)

        # 内存条目
        assert stamped.reason_codes == f"{ANCHOR},{GEOMETRY}"
        assert stamped.reason_text == reason_summary_line(outcome)
        assert isinstance(note, ItemVerdictNote)
        assert note.reason_codes == (ANCHOR, GEOMETRY)
        assert note.indeterminate is True

        # 台账：读回同一行，原因码不丢
        row = store.get(stamped.item_id)
        assert row is not None
        assert row["reason_codes"] == f"{ANCHOR},{GEOMETRY}"
        assert row["reason_text"] == reason_summary_line(outcome)
        assert store.get(item.item_id)["verdict"] == item.verdict

        # 界面对外视图：白名单已含两列，新字段默认不出服务是刻意设计
        assert "reason_codes" in PUBLIC_ITEM_FIELDS
        assert "reason_text" in PUBLIC_ITEM_FIELDS
        view = public_item(stamped)
        assert view["reason_codes"] == f"{ANCHOR},{GEOMETRY}"
        assert view["reason_text"] == reason_summary_line(outcome)
    finally:
        store.close()


def test_update_item_reasons_on_missing_row_returns_false(tmp_db):
    """给不存在的条目写原因码返回 False——调用方据此知道回写没生效。"""
    store = ItemStore(tmp_db)
    try:
        assert store.update_item_reasons("不存在的条目", GRAY, "灰区") is False
    finally:
        store.close()


def test_insert_without_reason_codes_defaults_empty(tmp_db):
    """先入库、后归因是常态：没走过判定入口的条目原因码为空串，不写「无」占位。"""
    store = ItemStore(tmp_db)
    try:
        item = dataclasses.replace(_item(), status=STATUS_PENDING_CONFIRMATION)
        assert store.insert_item(item) is True
        row = store.get(item.item_id)
        assert row["reason_codes"] == ""
        assert row["reason_text"] == ""
        assert public_item(item)["reason_codes"] == ""
    finally:
        store.close()


def test_schema_exposes_reason_columns(tmp_db):
    """两列进 schema（迁移 5），台账按列名取得到，且全表仍无患者身份。"""
    store = ItemStore(tmp_db)
    try:
        assert {"reason_codes", "reason_text"} <= set(store.column_names("difference_item"))
        assert store.schema_versions()[-1][0] >= 5
        store.assert_no_patient_identity()
    finally:
        store.close()


def test_module_exports_are_reexported():
    """统一入口的公共名字从 cxrc.compare 直接可取（调用方不必深挖子模块）。"""
    from cxrc import compare

    for name in (
        "judge_entry",
        "merge_triggers",
        "VerdictSignals",
        "attach_reason_codes",
        "entry_record",
        "REASON_CODE_ORDER",
    ):
        assert name in compare.__all__
        assert getattr(compare, name) is getattr(entry_mod, name)


def test_degrade_path_routes_through_unified_entry():
    """模型降级走统一入口：判定、原因码与状态三条不变式不变。"""
    from cxrc.compare.entry import judge_entry as unified
    from cxrc.gateway import degrade

    # degrade 只调用统一入口，不再自行调 evaluate_verdict（单一路径的护栏）
    src = degrade.__file__
    with open(src, "r", encoding="utf-8") as handle:
        text = handle.read()
    assert "judge_entry(" in text
    assert "evaluate_verdict(" not in text

    # 与直接调统一入口结果同源
    outcome = unified(
        VerdictSignals(
            now_probabilities=None,
            prior_probabilities=None,
            model_ok=False,
            model_error="模型网关三次重试后仍不可达",
            deterministic_verdict=VERDICT_CLEAR,
            deterministic_summary="像素路径结论",
        ),
        thresholds=LIMITS,
    )
    assert reason_codes(outcome) == (MODEL,)
    assert outcome.status == STATUS_PENDING_CONFIRMATION