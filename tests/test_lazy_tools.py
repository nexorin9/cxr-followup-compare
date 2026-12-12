"""M2 惰性工具工厂与选择性启用。

锁定任务书的两条断言：

1. **装载失败不反复重试**：一个缺本地权重的分类工具在一批对比里被调用多次时，
   工厂只真正跑一次（``instantiation_count == 1``），后续调用重放同一份失败内容，
   调用链指纹因此仍可复算；
2. **不可用工具不拖垮整批**：定量工具缺席时，其余工具照常跑完，每条对比仍产出条目，
   条目带「无定量锚点」并降为待人工确认，**判定方向不翻转**（仍等于 ``classify()``）。
"""

from __future__ import annotations

import uuid

import pytest
from pydicom import dcmread

from cxrc.agent.availability import (
    ANCHOR_MISSING_LABEL,
    ToolEnablement,
    mark_anchor_missing,
    missing_quant_tools,
    quant_tool_names,
    resolve_availability,
    select_enabled_tools,
)
from cxrc.agent.graph import CompareGraph, make_mainpath_pair
from cxrc.agent.tools import (
    STATUS_OK,
    STATUS_UNAVAILABLE,
    ToolLoadError,
    ToolRegistry,
)
from cxrc.compare.delta import STATUS_PENDING_CONFIRMATION, DifferenceItem, classify
from cxrc.config import load_config
from cxrc.matching.identity import EntityHandle

from dicomweb_stub import SAMPLES_DIR, STUB_TOKEN, DicomwebStub

EMPI = "DEMO-EMPI-0001"
ACCESSION_NOW = "DEMO-ACC-NOW"
IDEMPOTENCY_KEY = "1.2.840.113619.2.55.3.0|1.2.840.113619.2.55.3.1.99|compare-delta-0.1.0"

QUANT_TOOL = "quant_anchor"
WINDOW_TOOL = "window_normalize"
GEOMETRY_TOOL = "geometry_measure"


def _sample_studies() -> tuple[str, str]:
    studies: dict[str, set[str]] = {}
    for path in sorted(SAMPLES_DIR.glob("*.dcm")):
        ds = dcmread(str(path), stop_before_pixels=True)
        studies.setdefault(str(ds.StudyInstanceUID), set()).add(str(ds.StudyDate))
    ordered = sorted(studies, key=lambda uid: min(studies[uid]))
    assert len(ordered) == 2, f"样例应含两次检查，实际 {len(ordered)} 次"
    return ordered[1], ordered[0]


def _item() -> DifferenceItem:
    return DifferenceItem(
        item_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"cxrc-item:{IDEMPOTENCY_KEY}")),
        idempotency_key=IDEMPOTENCY_KEY,
        accession_no=ACCESSION_NOW,
        now_study_uid="1.2.840.113619.2.55.3.0",
        now_series_uid="1.2.840.113619.2.55.3.1.99",
        now_sop_uid="1.2.840.113619.2.55.3.1.99.1",
        prior_study_uid="1.2.840.113619.2.55.3.9",
        prior_series_uid="1.2.840.113619.2.55.3.1.11",
        prior_sop_uid="1.2.840.113619.2.55.3.1.11.1",
        window_center=40.0,
        window_width=400.0,
        changed_pixel_ratio=0.0821,
        delta_score=0.0412,
        verdict="轻微变化",
        summary="与历史胸片相比：变化像素占比 8.21%，判定「轻微变化」。",
        status=STATUS_PENDING_CONFIRMATION,
        created_at="2026-10-12T09:30:00+08:00",
    )


def _window_factory():
    def window_normalize(**_kwargs):
        return {"center": 40.0, "width": 400.0, "source": "统一窗归一"}

    return window_normalize


def _broken_quant_factory(calls: list[int]):
    """定量工具工厂：模拟「本院区无本地权重/无 GPU」——装载即失败。"""

    def factory():
        calls.append(1)
        raise RuntimeError("未找到本地分类权重 chest-xray-local.onnx")

    return factory


# ------------------------------------------------- 断言 1：失败不反复重试


def test_failed_factory_is_instantiated_only_once():
    """工厂装载失败后只真正跑一次；后续调用重放同一份失败内容。"""
    factory_calls: list[int] = []
    registry = ToolRegistry()
    registry.register(QUANT_TOOL, _broken_quant_factory(factory_calls))
    registry.register(WINDOW_TOOL, _window_factory)

    results = [
        registry.invoke(QUANT_TOOL, {}, idempotency_key=IDEMPOTENCY_KEY) for _ in range(3)
    ]

    assert len(factory_calls) == 1, "装载失败的工厂不得被反复实例化"
    assert registry.instantiation_count(QUANT_TOOL) == 1
    assert all(r.status == STATUS_UNAVAILABLE for r in results)
    # 三次失败留痕内容逐字相同 ⇒ 调用链指纹可复算
    assert len({r.content for r in results}) == 1
    assert "未找到本地分类权重" in results[0].content

    # 失败不算「已装载」，且原因可查、可运维清除后重试
    assert registry.is_loaded(QUANT_TOOL) is False
    assert QUANT_TOOL not in registry.load_events
    assert registry.has_load_failure(QUANT_TOOL) is True
    assert "未找到本地分类权重" in registry.load_failure(QUANT_TOOL)
    assert registry.is_available(QUANT_TOOL) is False

    assert registry.forget(QUANT_TOOL) is True
    assert registry.instantiation_count(QUANT_TOOL) == 0
    registry.invoke(QUANT_TOOL, {}, idempotency_key=IDEMPOTENCY_KEY)
    assert len(factory_calls) == 2, "运维清除失败缓存后允许再试一次"


def test_tool_load_error_replays_identical_message():
    """ToolLoadError 的 message 与是否命中失败缓存无关。"""
    registry = ToolRegistry()
    registry.register(QUANT_TOOL, _broken_quant_factory([]))

    first = registry.invoke(QUANT_TOOL, {}, idempotency_key=IDEMPOTENCY_KEY)
    second = registry.invoke(QUANT_TOOL, {}, idempotency_key=IDEMPOTENCY_KEY)
    assert first.content == second.content

    with pytest.raises(ToolLoadError) as excinfo:
        registry._load(registry._spec(QUANT_TOOL))
    assert excinfo.value.cached is True
    assert excinfo.value.name == QUANT_TOOL


# --------------------------------------------- 断言 2：选择性启用不拖垮整批


def test_select_enabled_tools_narrows_by_availability():
    """三种可用性写法都只停用该停的，不替调用方重开已停用的工具。"""
    registry = ToolRegistry()
    registry.register(QUANT_TOOL, _window_factory)
    registry.register(WINDOW_TOOL, _window_factory)
    registry.register(GEOMETRY_TOOL, _window_factory)

    mapping_result = select_enabled_tools(registry, {QUANT_TOOL: False})
    assert isinstance(mapping_result, ToolEnablement)
    assert mapping_result.skipped == (QUANT_TOOL,)
    assert mapping_result.enabled == (WINDOW_TOOL, GEOMETRY_TOOL)
    assert registry.is_enabled(QUANT_TOOL) is False
    assert QUANT_TOOL in mapping_result.reasons

    registry2 = ToolRegistry()
    registry2.register(QUANT_TOOL, _window_factory)
    registry2.register(WINDOW_TOOL, _window_factory)
    whitelist_result = select_enabled_tools(registry2, [WINDOW_TOOL])
    assert whitelist_result.enabled == (WINDOW_TOOL,)

    registry3 = ToolRegistry()
    registry3.register(QUANT_TOOL, _window_factory)
    registry3.register(WINDOW_TOOL, _window_factory)
    registry3.register(GEOMETRY_TOOL, _window_factory)
    checker_result = select_enabled_tools(registry3, lambda name: name != GEOMETRY_TOOL)
    assert checker_result.skipped == (GEOMETRY_TOOL,)

    # 判断器自身抛异常 ⇒ 视为不可用，原因留痕，不外泄
    registry4 = ToolRegistry()
    registry4.register(QUANT_TOOL, _window_factory)

    def _boom(_name: str) -> bool:
        raise RuntimeError("配置中心不可达")

    boom_result = select_enabled_tools(registry4, _boom)
    assert boom_result.skipped == (QUANT_TOOL,)
    assert "配置中心不可达" in boom_result.reason_of(QUANT_TOOL)

    # 已停用的工具不会被本函数重新打开
    registry.disable(WINDOW_TOOL)
    reopened = select_enabled_tools(registry, None)
    assert registry.is_enabled(WINDOW_TOOL) is False
    assert WINDOW_TOOL in reopened.skipped


def test_load_failure_is_treated_as_unavailable_by_next_selection():
    """装载失败被记住后，下一轮选择性启用直接按不可用收窄。"""
    registry = ToolRegistry()
    registry.register(QUANT_TOOL, _broken_quant_factory([]))
    registry.register(WINDOW_TOOL, _window_factory)

    assert quant_tool_names(registry) == (QUANT_TOOL,)
    # 尚未尝试过 ⇒ 不能凭空判它不可用（否则会把「没试过」和「装不上」混为一谈）
    assert select_enabled_tools(registry, None).skipped == ()

    first = registry.invoke(QUANT_TOOL, {}, idempotency_key=IDEMPOTENCY_KEY)
    assert first.status == STATUS_UNAVAILABLE

    result = select_enabled_tools(registry, None)
    assert result.skipped == (QUANT_TOOL,)
    assert registry.is_enabled(QUANT_TOOL) is False
    assert registry.enabled_names() == (WINDOW_TOOL,)
    assert "装载失败" in result.reason_of(QUANT_TOOL)

    resolved, _reasons = resolve_availability(registry, None)
    assert resolved == {QUANT_TOOL: False, WINDOW_TOOL: True}
    assert missing_quant_tools(registry) == (QUANT_TOOL,)
    assert missing_quant_tools(registry, results=[first]) == (QUANT_TOOL,)


def test_mark_anchor_missing_is_idempotent_and_keeps_verdict():
    """打标不碰判定方向，重跑不叠加说明。"""
    item = _item()
    once = mark_anchor_missing(item, missing=[QUANT_TOOL])
    twice = mark_anchor_missing(once, missing=[QUANT_TOOL])

    assert ANCHOR_MISSING_LABEL in once.summary
    assert QUANT_TOOL in once.summary
    assert once.summary == twice.summary, "同一说明不得重复叠加"
    assert once.status == STATUS_PENDING_CONFIRMATION
    assert once.verdict == item.verdict, "缺锚点不得翻转判定方向"
    assert once.delta_score == item.delta_score
    assert once.item_id == item.item_id

    untouched = mark_anchor_missing(item, missing=[])
    assert untouched is item


def test_batch_still_lands_every_item_when_quant_tool_disabled(full_env, tmp_db):
    """定量工具缺席时整批仍产出条目，且每条都带「无定量锚点」并降为待人工确认。"""
    now_study, prior_study = _sample_studies()
    with DicomwebStub() as stub:
        env = dict(full_env)
        env["PACS_DICOMWEB_BASE_URL"] = stub.base_url
        env["PACS_DICOMWEB_AUTH_TOKEN"] = STUB_TOKEN
        env["DB_PATH"] = tmp_db
        env["TOOL_CALL_LOG_DIR"] = str(tmp_db) + ".logs"
        config = load_config(env)

        registry = ToolRegistry()
        registry.register(QUANT_TOOL, _window_factory)
        registry.register(WINDOW_TOOL, _window_factory)

        graph = CompareGraph(pair=make_mainpath_pair(config))
        runs = []
        for index in range(2):  # 一批两条，逐条独立产出
            run = graph.run(
                request={
                    "handle": EntityHandle(EMPI),
                    "prior_handle": EntityHandle(EMPI),
                    "accession_no": f"{ACCESSION_NOW}-{index}",
                    "now_study_uid": now_study,
                    "prior_study_uid": prior_study,
                    "created_at": "2026-10-12T09:30:00+08:00",
                },
                registry=registry,
                idempotency_key=f"{IDEMPOTENCY_KEY}|{index}",
                log_dir=config.tool_call_log_dir,
                availability={QUANT_TOOL: False},
            )
            runs.append(run)

    assert len(runs) == 2, "整批不应被单个不可用工具中断"
    for run in runs:
        out = run.output
        item = run.item
        assert out["item_id"] == item.item_id
        assert out["anchor_label"] == ANCHOR_MISSING_LABEL
        assert out["anchor_missing_tools"] == [QUANT_TOOL]
        assert out["quant_anchor"] is None
        assert [c["name"] for c in out["tool_calls"]] == [WINDOW_TOOL]
        assert out["enabled_tools"] == [WINDOW_TOOL]
        assert ANCHOR_MISSING_LABEL in item.summary
        assert item.status == STATUS_PENDING_CONFIRMATION
        # 方向仍由确定性代码给出：定量工具缺席不翻转结论
        assert item.verdict == classify(
            item.delta_score,
            near=config.compare_near_threshold,
            detection=config.compare_detection_threshold,
        )
        assert run.log_path is not None and run.log_path.exists()

    # 其余工具照常装载并产出可用结果
    assert registry.is_loaded(WINDOW_TOOL) is True
    assert registry.invoke(WINDOW_TOOL, {}, idempotency_key=IDEMPOTENCY_KEY).status == STATUS_OK


def test_batch_records_unavailable_quant_tool_without_blocking(full_env, tmp_db):
    """定量工具装载失败时：留痕为 unavailable，其余工具照跑，条目仍降为待人工确认。"""
    now_study, prior_study = _sample_studies()
    factory_calls: list[int] = []
    with DicomwebStub() as stub:
        env = dict(full_env)
        env["PACS_DICOMWEB_BASE_URL"] = stub.base_url
        env["PACS_DICOMWEB_AUTH_TOKEN"] = STUB_TOKEN
        env["DB_PATH"] = tmp_db
        env["TOOL_CALL_LOG_DIR"] = str(tmp_db) + ".logs"
        config = load_config(env)

        registry = ToolRegistry()
        registry.register(QUANT_TOOL, _broken_quant_factory(factory_calls))
        registry.register(WINDOW_TOOL, _window_factory)

        graph = CompareGraph(pair=make_mainpath_pair(config))
        runs = [
            graph.run(
                request={
                    "handle": EntityHandle(EMPI),
                    "prior_handle": EntityHandle(EMPI),
                    "accession_no": f"{ACCESSION_NOW}-{index}",
                    "now_study_uid": now_study,
                    "prior_study_uid": prior_study,
                    "created_at": "2026-10-12T09:30:00+08:00",
                },
                registry=registry,
                idempotency_key=f"{IDEMPOTENCY_KEY}|{index}",
                log_dir=config.tool_call_log_dir,
            )
            for index in range(2)
        ]

    assert len(factory_calls) == 1, "两条对比只应触发一次工厂装载"
    assert registry.instantiation_count(QUANT_TOOL) == 1

    first, second = runs
    # 第一条：定量工具被发起，装载失败折叠成一条 unavailable 留痕，整批未中断
    assert first.output["anchor_missing_tools"] == [QUANT_TOOL]
    assert first.output["anchor_label"] == ANCHOR_MISSING_LABEL
    quant_failure = next(f for f in first.output["tool_failures"] if f["name"] == QUANT_TOOL)
    assert quant_failure["status"] == STATUS_UNAVAILABLE
    assert "未找到本地分类权重" in quant_failure["content"]

    # 第二条：失败已被记住 ⇒ 直接跳过该工具，连调用都不发起（省一次无谓往返）
    assert second.output["disabled_tools"] == [QUANT_TOOL]
    assert [f["name"] for f in second.output["tool_calls"]] == [WINDOW_TOOL]
    assert second.output["tool_failures"] == []

    for run in runs:
        out = run.output
        assert out["item_id"], "整批仍须逐条产出条目"
        assert out["item_id"] == run.item.item_id
        assert out["anchor_label"] == ANCHOR_MISSING_LABEL
        assert out["anchor_missing_tools"] == [QUANT_TOOL]
        assert run.item.status == STATUS_PENDING_CONFIRMATION
        assert ANCHOR_MISSING_LABEL in run.item.summary
        assert run.log_path is not None and run.log_path.exists()

    # 事后复现：把开关重新打开再调用，工厂不再跑，失败留痕与第一次逐字相同 ⇒ 指纹可复算
    registry.enable(QUANT_TOOL)
    replay = registry.invoke(QUANT_TOOL, {}, idempotency_key="replay")
    assert replay.status == STATUS_UNAVAILABLE
    assert replay.content == quant_failure["content"]
    assert len(factory_calls) == 1
