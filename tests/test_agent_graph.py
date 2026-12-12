"""M2 多工具协同编排：选择性启用 / 条件边 / 留痕可复算。

锁定任务书里的三条断言：

1. **关闭分类工具后全流程仍产出条目且不误判方向**（不可用工具不拖垮整批）；
2. **同一幂等键重跑得到同一调用链指纹**（指纹不含时间戳/耗时/返回顺序）；
3. **工具乱序返回时编排不崩**（按键归位），且单个工具抛异常/超时不外泄。
"""

from __future__ import annotations

import json
import uuid

import pytest
from pydicom import dcmread

from cxrc.agent.graph import ANCHOR_MISSING_LABEL, CompareGraph, make_mainpath_pair
from cxrc.agent.toolcall_log import IdentityLeakError, ToolCallLedger, ToolCallLog
from cxrc.agent.tools import (
    STATUS_ERROR,
    STATUS_OK,
    STATUS_UNAVAILABLE,
    ToolRegistry,
    make_tool_call_id,
)
from cxrc.compare.delta import (
    STATUS_PENDING_CONFIRMATION,
    DifferenceItem,
    classify,
)
from cxrc.config import load_config
from cxrc.matching.identity import EntityHandle

from dicomweb_stub import SAMPLES_DIR, STUB_TOKEN, DicomwebStub

EMPI = "DEMO-EMPI-0001"
ACCESSION_NOW = "DEMO-ACC-NOW"
IDEMPOTENCY_KEY = "1.2.840.113619.2.55.3.0|1.2.840.113619.2.55.3.1.99|compare-delta-0.1.0"

QUANT_TOOL = "quant_anchor"          # 分类/定量锚点工具：可被停用
WINDOW_TOOL = "window_normalize"     # 窗宽窗位归一工具：始终可用


def _sample_studies() -> tuple[str, str]:
    studies: dict[str, set[str]] = {}
    for path in sorted(SAMPLES_DIR.glob("*.dcm")):
        ds = dcmread(str(path), stop_before_pixels=True)
        studies.setdefault(str(ds.StudyInstanceUID), set()).add(str(ds.StudyDate))
    ordered = sorted(studies, key=lambda uid: min(studies[uid]))
    assert len(ordered) == 2, f"样例应含两次检查，实际 {len(ordered)} 次"
    return ordered[1], ordered[0]


def _fake_item(verdict: str = "轻微变化") -> DifferenceItem:
    """造一条结构完整的条目（不碰 DICOM），供编排层单测使用。"""
    idempotency_key = IDEMPOTENCY_KEY
    return DifferenceItem(
        item_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"cxrc-item:{idempotency_key}")),
        idempotency_key=idempotency_key,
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
        verdict=verdict,
        summary="与历史胸片相比：变化像素占比 8.21%，判定「轻微变化」。",
        status=STATUS_PENDING_CONFIRMATION,
        created_at="2026-10-12T09:30:00+08:00",
    )


def _fake_pair(verdict: str = "轻微变化"):
    def pair(request):
        return {"item": _fake_item(verdict), "changed_pixel_ratio": 0.0821, "delta_score": 0.0412}

    return pair


def _quant_factory():
    """定量锚点工具工厂：返回可调用对象，其返回值走 JSON 序列化（不 eval）。"""

    def quant_anchor(**_kwargs):
        return {"finding": {"右肺门区密度增高": 0.62, "未见明显新发": 0.21}}

    return quant_anchor


def _window_factory():
    def window_normalize(**_kwargs):
        return {"center": 40.0, "width": 400.0, "source": "统一窗归一"}

    return window_normalize


def _registry(**kwargs) -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(QUANT_TOOL, _quant_factory, **kwargs)
    reg.register(WINDOW_TOOL, _window_factory)
    return reg


# ---------------------------------------------------------------- 断言 1


def test_disabled_quant_tool_still_lands_item_without_flipping_direction(
    full_env, tmp_db, capsys
):
    """关闭分类工具后整批仍产出条目，且条目方向仍由确定性代码判定。"""
    now_study, prior_study = _sample_studies()
    with DicomwebStub() as stub:
        env = dict(full_env)
        env["PACS_DICOMWEB_BASE_URL"] = stub.base_url
        env["PACS_DICOMWEB_AUTH_TOKEN"] = STUB_TOKEN
        env["DB_PATH"] = tmp_db
        env["TOOL_CALL_LOG_DIR"] = str(tmp_db) + ".logs"
        config = load_config(env)

        registry = _registry()
        registry.disable(QUANT_TOOL)

        graph = CompareGraph(pair=make_mainpath_pair(config))
        run = graph.run(
            request={
                "handle": EntityHandle(EMPI),
                "prior_handle": EntityHandle(EMPI),
                "accession_no": ACCESSION_NOW,
                "now_study_uid": now_study,
                "prior_study_uid": prior_study,
                "created_at": "2026-10-12T09:30:00+08:00",
            },
            registry=registry,
            log_dir=config.tool_call_log_dir,
        )
        print(run.render_line())

    out = run.output
    item = run.item
    assert out["item_id"] == item.item_id, "条目必须真的产出，不能只剩工具留痕"
    assert out["verdict"] == item.verdict
    # 方向由 classify() 重新算一遍：停用工具没有、也改不了方向
    assert item.verdict == classify(
        item.delta_score,
        near=config.compare_near_threshold,
        detection=config.compare_detection_threshold,
    )
    assert out["anchor_label"] == ANCHOR_MISSING_LABEL
    assert out["quant_anchor"] is None
    assert QUANT_TOOL in out["disabled_tools"]
    assert [c["name"] for c in out["tool_calls"]] == [WINDOW_TOOL], "停用的工具不应进调用链"
    assert item.status == STATUS_PENDING_CONFIRMATION
    assert run.log_path is not None and run.log_path.exists()

    # 落库与脱敏照旧
    from cxrc.state.db import ItemStore

    with ItemStore(tmp_db) as store:
        stored = store.get(item.item_id)
        assert stored is not None
        assert stored["verdict"] == item.verdict
        assert stored["status"] == STATUS_PENDING_CONFIRMATION


# ---------------------------------------------------------------- 断言 2


def test_same_idempotency_key_yields_same_chain_fingerprint(tmp_path):
    """同一幂等键两次运行 → 同一调用链指纹，且可从落盘文件复算。"""
    graph = CompareGraph(pair=_fake_pair())
    fingerprints = []
    for _ in range(2):
        registry = _registry()
        run = graph.run(
            request={"idempotency_key": IDEMPOTENCY_KEY},
            registry=registry,
            log_dir=tmp_path,
        )
        fingerprints.append(run.fingerprint)
        assert run.log_path is not None and run.log_path.exists()

    assert fingerprints[0] == fingerprints[1], "同一幂等键必须复算出同一指纹"

    payload = json.loads(run.log_path.read_text(encoding="utf-8"))
    assert payload["fingerprint"] == fingerprints[1]
    assert [c["name"] for c in payload["tool_calls"]] == [QUANT_TOOL, WINDOW_TOOL]
    assert all("timestamp" in c for c in payload["tool_calls"]), "留痕仍须带时间戳"

    # 指纹只认调用链本身：换幂等键 ⇒ 指纹必变
    other = CompareGraph(pair=_fake_pair()).run(
        request={"idempotency_key": IDEMPOTENCY_KEY + "|v2"}, registry=_registry()
    )
    assert other.fingerprint != fingerprints[0]


# ---------------------------------------------------------------- 断言 3


def test_out_of_order_tool_returns_do_not_break_orchestrator(tmp_path):
    """工具乱序返回：按键归位，指纹与顺序投递一致，不抛未捕获异常。"""
    graph = CompareGraph(pair=_fake_pair())
    registry = _registry()
    in_order = graph.run(request={"idempotency_key": IDEMPOTENCY_KEY}, registry=registry)

    registry2 = _registry()
    reversed_order = [
        make_tool_call_id(IDEMPOTENCY_KEY, WINDOW_TOOL, round_index=1),
        make_tool_call_id(IDEMPOTENCY_KEY, QUANT_TOOL, round_index=1),
    ]
    out_of_order = graph.run(
        request={"idempotency_key": IDEMPOTENCY_KEY},
        registry=registry2,
        delivery_order=reversed_order,
    )

    assert out_of_order.output["item_id"] == in_order.output["item_id"]
    assert out_of_order.fingerprint == in_order.fingerprint, "乱序返回不得改变调用链指纹"
    assert [c["name"] for c in out_of_order.output["tool_calls"]] == [QUANT_TOOL, WINDOW_TOOL]
    assert all(c["status"] == STATUS_OK for c in out_of_order.output["tool_calls"])


def test_broken_tool_is_recorded_without_blocking_batch():
    """工具抛异常 / 工厂缺依赖 → 留痕带 status，条目照常产出，编排不外泄异常。"""

    def exploding(**_kwargs):
        raise RuntimeError("上游分类模型权重未挂载")

    def unloadable_factory():
        raise FileNotFoundError("本地模型目录不存在")

    registry = ToolRegistry()
    registry.register("broken_tool", lambda: exploding)
    registry.register("missing_tool", unloadable_factory)
    registry.register(WINDOW_TOOL, _window_factory)

    run = CompareGraph(pair=_fake_pair()).run(
        request={"idempotency_key": IDEMPOTENCY_KEY}, registry=registry
    )

    statuses = {c["name"]: c["status"] for c in run.output["tool_calls"]}
    assert statuses["broken_tool"] == STATUS_ERROR
    assert statuses["missing_tool"] == STATUS_UNAVAILABLE
    assert statuses[WINDOW_TOOL] == STATUS_OK
    assert run.output["verdict"] == _fake_item().verdict, "工具坏了也不许改方向"
    assert {f["status"] for f in run.output["tool_failures"]} == {STATUS_ERROR, STATUS_UNAVAILABLE}
    # 工厂缺依赖的「missing_tool」压根没被执行（加载失败不入缓存）
    assert WINDOW_TOOL in registry.load_events
    assert "missing_tool" not in registry.load_events
    assert registry.is_loaded("missing_tool") is False


# ---------------------------------------------------------------- 留痕纪律


def test_ledger_blocks_patient_identity():
    """留痕里出现患者身份明文 → 写盘前拦下。"""
    ledger = ToolCallLedger(IDEMPOTENCY_KEY)
    with pytest.raises(IdentityLeakError):
        ledger.record(
            ToolCallLog(
                timestamp="2026-10-12T09:30:00+08:00",
                tool_call_id="call_x_1",
                name=WINDOW_TOOL,
                args={"patient_id": "P-0001"},
                content="{}",
            )
        )
    with pytest.raises(IdentityLeakError):
        ledger.record(
            ToolCallLog(
                timestamp="2026-10-12T09:30:00+08:00",
                tool_call_id="call_x_2",
                name=WINDOW_TOOL,
                args={},
                content=f"命中 {EMPI}",
            )
        )
    assert len(ledger) == 0


def test_lazy_factory_runs_only_on_first_call():
    """惰性加载：登记不等于加载，第一次调用才跑工厂并缓存。"""
    calls = {"factory": 0, "impl": 0}

    def counting_factory():
        calls["factory"] += 1

        def impl(**_kwargs):
            calls["impl"] += 1
            return {"ok": True}

        return impl

    registry = ToolRegistry()
    registry.register("lazy_tool", counting_factory)
    assert calls["factory"] == 0, "登记阶段不得执行工厂"
    assert registry.is_loaded("lazy_tool") is False

    first = registry.invoke("lazy_tool", {}, idempotency_key=IDEMPOTENCY_KEY)
    second = registry.invoke("lazy_tool", {}, idempotency_key=IDEMPOTENCY_KEY, round_index=2)
    assert calls["factory"] == 1, "工厂只执行一次并缓存"
    assert calls["impl"] == 2
    assert first.ok and second.ok
    assert first.tool_call_id != second.tool_call_id, "不同轮次须是不同调用 id"