"""M2 条目 ↔ 调用链强绑定与展开字段。

锁定任务书的四条断言：

1. 条目上落 ``tool_call_id`` 列表与推理耗时（重算覆盖旧绑定）；
2. 展开查询返回**工具名 + 入参摘要 + 依据的 SOPInstanceUID + 概率**，且返回的
   条数与留痕里的调用一致（不多不少）；
3. 留痕文件缺失时展开**照常返回**并标「留痕缺失」，不做静默截断；
4. 展开结果与绑定表都**不含 PatientID**——返回体正则扫描 + 表结构自检双重把关。
"""

from __future__ import annotations

import re
import uuid

import pytest
from fastapi.testclient import TestClient

from cxrc.agent.binding import (
    ItemBinding,
    bind_run,
    expand_from_store,
    expand_item,
    persist_binding,
)
from cxrc.agent.graph import CompareGraph
from cxrc.agent.toolcall_log import IdentityLeakError, assert_no_identity, load_chain
from cxrc.agent.tools import ToolRegistry
from cxrc.compare.delta import STATUS_PENDING_CONFIRMATION, DifferenceItem
from cxrc.config import load_config
from cxrc.server.app import ServiceContainer, create_app, run_batch
from cxrc.state.db import ItemStore

ACCESSION_NOW = "DEMO-ACC-NOW"
IDEMPOTENCY_KEY = "1.2.840.113619.2.55.3.0|1.2.840.113619.2.55.3.1.99|compare-delta-0.1.0"
NOW_FRAME = "1.2.840.113619.2.55.3.1.99.1"
PRIOR_FRAME = "1.2.840.113619.2.55.3.1.11.1"

QUANT_TOOL = "quant_anchor"
WINDOW_TOOL = "window_normalize"


def _fake_item() -> DifferenceItem:
    """造一条结构完整的条目（不碰 DICOM），供绑定/展开单测使用。"""
    return DifferenceItem(
        item_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"cxrc-item:{IDEMPOTENCY_KEY}")),
        idempotency_key=IDEMPOTENCY_KEY,
        accession_no=ACCESSION_NOW,
        now_study_uid="1.2.840.113619.2.55.3.0",
        now_series_uid="1.2.840.113619.2.55.3.1.99",
        now_sop_uid=NOW_FRAME,
        prior_study_uid="1.2.840.113619.2.55.3.9",
        prior_series_uid="1.2.840.113619.2.55.3.1.11",
        prior_sop_uid=PRIOR_FRAME,
        window_center=40.0,
        window_width=400.0,
        changed_pixel_ratio=0.0821,
        delta_score=0.0412,
        verdict="轻微变化",
        summary="与历史胸片相比：变化像素占比 8.21%，判定「轻微变化」。",
        status=STATUS_PENDING_CONFIRMATION,
        created_at="2026-10-12T09:30:00+08:00",
    )


def _fake_pair(request):
    return {"item": _fake_item(), "changed_pixel_ratio": 0.0821, "delta_score": 0.0412}


def _quant_factory():
    """定量锚点工具工厂：返回值走 JSON 序列化（不 eval）。"""

    def quant_anchor(**kwargs):
        return {
            "now_frame_ref": kwargs.get("now_frame_ref", ""),
            "prior_frame_ref": kwargs.get("prior_frame_ref", ""),
            # 候选列表是分类工具最常见的返回形态：概率藏在列表项里
            "candidates": [
                {"label": "右肺门区密度增高", "probability": 0.62},
                {"label": "未见明显新发", "probability": 0.21},
            ],
            "confidence": 0.83,
        }

    return quant_anchor


def _window_factory():
    def window_normalize(**kwargs):
        return {
            "normalized_frame_ref": kwargs.get("frame_ref", ""),
            "center": 40.0,
            "width": 400.0,
            "source": "统一窗归一",
        }

    return window_normalize


#: 编排层在配对后按配对结果填的调用参数：帧标识从这里进调用链
TOOL_ARGS = {
    WINDOW_TOOL: {"frame_ref": NOW_FRAME},
    QUANT_TOOL: {"now_frame_ref": NOW_FRAME, "prior_frame_ref": PRIOR_FRAME},
}


def _run_once(log_dir: str, *, idempotency_key: str = IDEMPOTENCY_KEY):
    """跑一次编排，返回 (run, registry)。工具工厂不入参、只回显帧标识。"""
    registry = ToolRegistry()
    registry.register(QUANT_TOOL, _quant_factory)
    registry.register(WINDOW_TOOL, _window_factory)
    graph = CompareGraph(pair=_fake_pair, tool_args=TOOL_ARGS)
    run = graph.run(request={"idempotency_key": idempotency_key}, registry=registry, log_dir=log_dir)
    return run, registry


# ---------------------------------------------------------------- 断言 1


def test_binding_carries_call_ids_and_inference_duration(tmp_path):
    """条目上落 tool_call_id 列表与推理耗时；重算一次覆盖旧绑定。"""
    run, _ = _run_once(str(tmp_path))
    binding = run.binding

    assert isinstance(binding, ItemBinding)
    assert binding.item_id == run.item.item_id
    # 取的是**声明顺序**下的调用列表，不是留痕到达顺序
    assert list(binding.tool_call_ids) == [c["tool_call_id"] for c in run.output["tool_calls"]]
    assert set(binding.tool_names) == {QUANT_TOOL, WINDOW_TOOL}
    assert binding.chain_fingerprint == run.output["tool_chain_fingerprint"]
    assert binding.inference_ms > 0.0, "推理耗时应由各次调用耗时合计而来"

    with ItemStore(str(tmp_path / "bind.db")) as store:
        store.insert_item(run.item)
        persist_binding(store, binding)
        row = store.get_binding(run.item.item_id)
        assert row is not None
        assert row["tool_call_ids"] == list(binding.tool_call_ids)
        assert row["inference_ms"] == pytest.approx(binding.inference_ms)

        # 重算一次：绑定整体被新链覆盖，不追加
        second, _ = _run_once(str(tmp_path))
        persist_binding(store, bind_run(second))
        again = store.get_binding(run.item.item_id)
        assert again["tool_call_ids"] == list(second.binding.tool_call_ids)
        assert store.count_bindings() == 1


def test_binding_table_has_no_patient_identity_column(tmp_path):
    """绑定表本身不含任何身份列（表结构层面的硬保证）。"""
    with ItemStore(str(tmp_path / "bind.db")) as store:
        columns = {c.lower() for c in store.column_names("item_tool_binding")}
        assert columns.isdisjoint({"patientid", "patient_id", "patientname", "empi"})
        store.assert_no_patient_identity()


# ---------------------------------------------------------------- 断言 2


def test_expand_returns_tool_name_frame_uid_and_probability(tmp_path):
    """展开查询：≥1 次调用，且含工具名、入参摘要、依据帧 UID 与概率。"""
    run, _ = _run_once(str(tmp_path))
    chain = load_chain(str(tmp_path), IDEMPOTENCY_KEY)
    assert chain is not None, "留痕应已落盘"

    payload = expand_item(run.item, run.binding, chain)

    assert payload["chain_available"] is True
    assert payload["call_count"] == len(run.binding.tool_call_ids) >= 2
    assert payload["resolved_call_count"] == payload["call_count"]
    assert payload["item_id"] == run.item.item_id
    assert payload["now_sop_instance_uid"] == NOW_FRAME
    assert payload["prior_sop_instance_uid"] == PRIOR_FRAME
    assert payload["binding"]["call_count"] == payload["call_count"]

    by_name = {c["name"]: c for c in payload["tool_calls"]}
    assert {QUANT_TOOL, WINDOW_TOOL} <= set(by_name), "每个工具名都要能显示出来"

    quant = by_name[QUANT_TOOL]
    # 入参摘要按契约字段顺序，且帧标识来自入参
    assert quant["args_summary"]["now_frame_ref"] == NOW_FRAME
    assert quant["args_summary"]["prior_frame_ref"] == PRIOR_FRAME
    # 依据帧：本次与既往两帧都要在，缺一不可复算
    assert NOW_FRAME in quant["frame_instance_uids"]
    assert PRIOR_FRAME in quant["frame_instance_uids"]
    # 概率：嵌套候选列表摊平成「路径 → 数值」
    assert quant["probabilities"]["confidence"] == pytest.approx(0.83)
    assert "candidates[0].probability" in quant["probabilities"]
    assert quant["probabilities"]["candidates[0].probability"] == pytest.approx(0.62)
    assert all(0.0 <= v <= 1.0 for v in quant["probabilities"].values())
    # 返回值侧的帧标识也收
    assert NOW_FRAME in by_name[WINDOW_TOOL]["frame_instance_uids"]


def test_expand_view_is_reproducible_from_saved_chain(tmp_path):
    """展开只吃「条目 + 绑定 + 留痕」三样，不依赖内存里的运行态。"""
    run, _ = _run_once(str(tmp_path))
    chain = load_chain(str(tmp_path), IDEMPOTENCY_KEY)

    with ItemStore(str(tmp_path / "bind.db")) as store:
        store.insert_item(run.item)
        persist_binding(store, run.binding)
        payload = expand_from_store(store, run.item.item_id, chain=chain)
        # 不传留痕时不得编造：只有 id，状态标「留痕缺失」
        offline = expand_from_store(store, run.item.item_id)

    assert payload["call_count"] == offline["call_count"], "调用条数应与绑定一致，不做截断"
    assert offline["chain_available"] is False
    assert all(c["status"] == "留痕缺失" for c in offline["tool_calls"])
    assert [c["tool_call_id"] for c in offline["tool_calls"]] == [
        c["tool_call_id"] for c in payload["tool_calls"]
    ]


# ---------------------------------------------------------------- 断言 3/4


@pytest.fixture()
def client_and_item(full_env, tmp_path):
    """跑一条真实服务批次，返回 (TestClient, item_id, 留痕目录)。"""
    env = dict(full_env)
    env["DB_PATH"] = str(tmp_path / "svc.db")
    env["TOOL_CALL_LOG_DIR"] = str(tmp_path / "logs")
    config = load_config(env)
    container = ServiceContainer(config, log_path=tmp_path / "svc.log")
    container.graph = CompareGraph(pair=_fake_pair, tool_args=TOOL_ARGS)
    container.registry.register(QUANT_TOOL, _quant_factory)
    container.registry.register(WINDOW_TOOL, _window_factory)

    item_id = ""
    for event, data in run_batch(
        container,
        [{"accession_no": ACCESSION_NOW, "now_study_uid": "1.2.840.113619.2.55.3.0",
          "prior_study_uid": "1.2.840.113619.2.55.3.9"}],
    ):
        if event == "item":
            item_id = str(data["item_id"])
    assert item_id, "批次应产出条目"
    # 本夹具用的是假配对函数，不走主路径里的幂等写入；条目自己落库，
    # 让展开端点走「条目 + 绑定 + 留痕」三者齐全的真实形态。
    with container.store() as store:
        store.insert_item(_fake_item())
    app = create_app(config=config, container=container)
    with TestClient(app) as client:
        yield client, item_id, config.tool_call_log_dir


def test_expand_endpoint_returns_calls_and_no_patientid(client_and_item):
    """展开接口返回 ≥1 次调用且含 SOPInstanceUID；返回体正则扫描无 PatientID。"""
    client, item_id, _ = client_and_item

    resp = client.get(f"/api/items/{item_id}/expand")
    assert resp.status_code == 200
    body = resp.json()

    assert body["item_id"] == item_id
    assert body["call_count"] >= 1
    assert body["resolved_call_count"] == body["call_count"]
    assert body["chain_available"] is True
    # 调用的条数与留痕一致
    assert len(body["tool_calls"]) == body["call_count"]
    assert {c["name"] for c in body["tool_calls"]} <= {QUANT_TOOL, WINDOW_TOOL}

    joined = " ".join(
        str(uid) for call in body["tool_calls"] for uid in call["frame_instance_uids"]
    )
    assert NOW_FRAME in joined and PRIOR_FRAME in joined
    assert body["now_sop_instance_uid"] == NOW_FRAME
    assert any(call["probabilities"] for call in body["tool_calls"])

    # 返回体里不得出现任何患者身份字段（大小写不敏感的键名扫描）
    raw = resp.text
    assert not re.search(r"patient[_-]?id|patientname|\bempi\b", raw, re.IGNORECASE)


def test_expand_endpoint_404_for_unbound_item(client_and_item):
    """没绑定的条目回 404 并说明原因，不返回一个空壳页面。"""
    client, _, _ = client_and_item
    resp = client.get("/api/items/条目不存在的ID/expand")
    assert resp.status_code == 404
    assert "item_id" in resp.json()


def test_expand_payload_scrubs_and_rejects_patient_identity():
    """两道防线：身份键在入参摘要里被摘掉，漏网的**明文**值在展开出口被拦下。"""
    item = _fake_item()
    binding = ItemBinding(item_id=item.item_id, tool_call_ids=("call_x",), tool_names=(QUANT_TOOL,))

    # 第一道：禁键（empi/patientid…）进不了摘要
    scrubbed = expand_item(item, binding, [{"tool_call_id": "call_x", "name": QUANT_TOOL,
                                            "args": {"empi": "DEMO-EMPI-0001", "patientid": "P-1",
                                                     "now_frame_ref": NOW_FRAME},
                                            "content": "{}", "status": "ok", "duration_ms": 1.0}])
    assert scrubbed["tool_calls"][0]["args_summary"] == {"now_frame_ref": NOW_FRAME}

    # 第二道：换个非禁键把身份明文塞进自由文本 → 出口扫描拦下
    with pytest.raises(IdentityLeakError):
        expand_item(item, binding, [{"tool_call_id": "call_x", "name": QUANT_TOOL,
                                     "args": {"note": "复核 EMPI-000123 的历史片"},
                                     "content": "{}", "status": "ok", "duration_ms": 1.0}])
    assert_no_identity(scrubbed, where="条目展开视图")