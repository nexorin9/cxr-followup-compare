"""五类对比工具的契约与登记处（task 20 · M2）。

覆盖：契约表完整性、登记计数、未知工具名拒收、入参校验（缺字段 / 类型不符 /
越权字段）、返回值校验，以及错误码可枚举。
"""

from __future__ import annotations

import json

import pytest

from cxrc.agent.contracts import (
    CONTRACTS,
    ERROR_CODES,
    E_ARG_ENUM,
    E_ARG_FORBIDDEN,
    E_ARG_MISSING,
    E_ARG_RANGE,
    E_ARG_TYPE,
    E_ARG_UNEXPECTED,
    E_RETURN_MISSING,
    E_RETURN_ENUM,
    E_RETURN_TYPE,
    E_TOOL_UNKNOWN,
    FORBIDDEN_ARG_KEYS,
    TOOL_ORDER,
    FieldSpec,
    ToolContractError,
    contract_table,
    get_contract,
    known_tools,
    validate_args,
    validate_return,
)
from cxrc.agent.tools import (
    STATUS_ERROR,
    STATUS_OK,
    STATUS_UNAVAILABLE,
    ToolRegistry,
    build_compare_registry,
)

KEY = "idem-task20"


# ---- 五类契约的假实现（形状对齐契约，不连真实 PACS） ----------------


def _fetch(**kwargs):
    return {
        "instance_uid": f"{kwargs['series_instance_uid']}.{kwargs.get('instance_number', 1)}",
        "frame_number": kwargs.get("instance_number", 1),
        "rows": 1024,
        "columns": 1024,
        "pixel_spacing": [0.15, 0.15],
    }


def _window(**kwargs):
    return {
        "normalized_frame_ref": kwargs["frame_ref"],
        "window_center": kwargs.get("window_center") or 1024.0,
        "window_width": kwargs.get("window_width") or 2000.0,
    }


def _anchor(**kwargs):
    return {"anchor_present": True, "label": "实变影", "confidence": 0.82}


def _measure(**kwargs):
    return {"matched_landmarks": 3, "distances": [1.2, 2.8, 0.4]}


def _followup(**kwargs):
    return {"has_prior": True, "source": "报告", "snippet": "复查片：右上肺斑片影较前吸收。"}


def _factory(impl):
    """零参工厂：被调用时才返回实现本身，模拟「按需加载」语义。"""

    def _make():
        return impl

    return _make


FACTORIES = {
    "dicom_fetch": _factory(_fetch),
    "window_normalize": _factory(_window),
    "quant_anchor": _factory(_anchor),
    "geometry_measure": _factory(_measure),
    "followup_snippet": _factory(_followup),
}

VALID_ARGS = {
    "dicom_fetch": {"study_instance_uid": "1.2.840.1", "series_instance_uid": "1.2.840.1.9"},
    "window_normalize": {"frame_ref": "frame-now"},
    "quant_anchor": {"frame_ref": "frame-now"},
    "geometry_measure": {"prior_frame_ref": "frame-prior", "now_frame_ref": "frame-now"},
    "followup_snippet": {"accession_no": "EX-0001"},
}


def _registry() -> ToolRegistry:
    return build_compare_registry(FACTORIES)


# ---- 契约表 --------------------------------------------------------


def test_五类工具全部登记且顺序固定():
    assert known_tools() == TOOL_ORDER
    assert len(CONTRACTS) == 5


def test_每个契约都有名称用途入参与返回值表():
    table = contract_table()
    assert len(table) == 5
    for row in table:
        assert row["name"] and row["purpose"] and row["description"]
        assert row["input_schema"], f"{row['name']} 缺入参 schema"
        assert row["return_schema"], f"{row['name']} 缺返回值 schema"
        assert row["required_args"], f"{row['name']} 无必填字段"


def test_契约字段类型均受支持():
    with pytest.raises(ValueError):
        FieldSpec("bad", type="matrix")


def test_错误码可枚举且无重复():
    assert len(set(ERROR_CODES)) == len(ERROR_CODES)
    for code in (E_TOOL_UNKNOWN, E_ARG_MISSING, E_ARG_TYPE, E_ARG_UNEXPECTED):
        assert code in ERROR_CODES


# ---- 登记 ----------------------------------------------------------


def test_登记五类工具计数正确():
    registry = _registry()
    assert len(registry.names()) == 5
    assert set(registry.names()) == set(TOOL_ORDER)
    assert registry.enabled_names() == TOOL_ORDER


def test_每类工具都带契约且用途可读():
    registry = _registry()
    for name in TOOL_ORDER:
        contract = registry.contract_of(name)
        assert contract is not None
        assert registry._spec(name).purpose


def test_按契约登记时未知工具名被拒():
    registry = ToolRegistry()
    with pytest.raises(ToolContractError) as excinfo:
        registry.register_known("lung_nodule_magic", lambda: _anchor)
    assert excinfo.value.code == E_TOOL_UNKNOWN
    assert "lung_nodule_magic" in excinfo.value.message
    assert registry.names() == ()


def test_调用未登记工具名返回可枚举错误码():
    registry = _registry()
    result = registry.invoke("not_a_tool", {}, idempotency_key=KEY)
    assert result.ok is False
    assert result.status == STATUS_UNAVAILABLE
    assert "未登记" in json.loads(result.content)["error"]


def test_未提供工厂的工具不登记():
    registry = build_compare_registry({"dicom_fetch": _factory(_fetch)})
    assert registry.names() == ("dicom_fetch",)


# ---- 入参校验 ------------------------------------------------------


def test_缺字段调用被拒并返回可枚举错误码():
    registry = _registry()
    result = registry.invoke("dicom_fetch", {"study_instance_uid": "1.2.840.1"}, idempotency_key=KEY)
    assert result.status == STATUS_ERROR
    assert result.error_code == E_ARG_MISSING
    body = json.loads(result.content)
    assert body["error_code"] == E_ARG_MISSING
    assert "series_instance_uid" in body["error"]
    assert registry.is_loaded("dicom_fetch") is False  # 校验失败不加载工厂


def test_类型不符被拒():
    registry = _registry()
    args = dict(VALID_ARGS["dicom_fetch"], instance_number="第三帧")
    result = registry.invoke("dicom_fetch", args, idempotency_key=KEY)
    assert result.error_code == E_ARG_TYPE


def test_布尔不当作数字通过():
    registry = _registry()
    args = dict(VALID_ARGS["window_normalize"], window_width=True)
    result = registry.invoke("window_normalize", args, idempotency_key=KEY)
    assert result.error_code == E_ARG_TYPE


def test_越权字段被拒():
    registry = _registry()
    args = dict(VALID_ARGS["quant_anchor"], extra_hint="别写诊断")
    result = registry.invoke("quant_anchor", args, idempotency_key=KEY)
    assert result.error_code == E_ARG_UNEXPECTED
    assert "extra_hint" in json.loads(result.content)["error"]


def test_患者身份字段被拒且身份值不落结果():
    registry = _registry()
    args = dict(VALID_ARGS["followup_snippet"], PatientID="P0001")
    result = registry.invoke("followup_snippet", args, idempotency_key=KEY)
    assert result.error_code == E_ARG_FORBIDDEN
    assert registry.is_loaded("followup_snippet") is False
    assert "P0001" not in json.dumps(result.as_dict(), ensure_ascii=False)


def test_返回值枚举不符被拒():
    """随访片段来源只认报告 / 病历 / 随访记录。"""
    contract = get_contract("followup_snippet")
    bad = {"has_prior": True, "source": "外院口述", "snippet": "x"}
    with pytest.raises(ToolContractError) as excinfo:
        validate_return(contract, bad)
    assert excinfo.value.code == E_RETURN_ENUM
    assert excinfo.value.field == "source"


def test_入参必填字段齐备时可校验通过():
    contract = get_contract("followup_snippet")
    resolved = validate_args(contract, {"accession_no": "EX-0001", "item_id": "i-1"})
    assert resolved == {"accession_no": "EX-0001", "item_id": "i-1"}


def test_入参范围越界被拒():
    contract = get_contract("window_normalize")
    with pytest.raises(ToolContractError) as excinfo:
        validate_args(contract, {"frame_ref": "f", "window_width": 0})
    assert excinfo.value.code == E_ARG_RANGE
    assert excinfo.value.field == "window_width"


def test_可选字段补默认值():
    contract = get_contract("geometry_measure")
    resolved = validate_args(contract, VALID_ARGS["geometry_measure"])
    assert resolved["tolerance_mm"] == 2.0
    assert resolved["now_frame_ref"] == "frame-now"


def test_正常调用补默认值后成功():
    registry = _registry()
    result = registry.invoke("dicom_fetch", VALID_ARGS["dicom_fetch"], idempotency_key=KEY)
    assert result.status == STATUS_OK
    assert result.args["instance_number"] == 1
    assert json.loads(result.content)["rows"] == 1024


# ---- 返回值校验 ----------------------------------------------------


def test_返回值缺字段被拒():
    contract = get_contract("quant_anchor")
    with pytest.raises(ToolContractError) as excinfo:
        validate_return(contract, {"anchor_present": True, "label": "实变影"})
    assert excinfo.value.code == E_RETURN_MISSING
    assert excinfo.value.field == "confidence"


def test_返回值类型不符被拒():
    contract = get_contract("geometry_measure")
    with pytest.raises(ToolContractError) as excinfo:
        validate_return(contract, {"matched_landmarks": "3"})
    assert excinfo.value.code == E_RETURN_TYPE


def test_返回值非对象被拒():
    contract = get_contract("window_normalize")
    with pytest.raises(ToolContractError) as excinfo:
        validate_return(contract, ["frame"])
    assert excinfo.value.code == "E_RETURN_SHAPE"


def test_return_枚举不符被拒():
    """返回值里的身份字段也一律拒收。"""
    contract = get_contract("quant_anchor")
    with pytest.raises(ToolContractError) as excinfo:
        validate_return(contract, {"anchor_present": True, "label": "x", "confidence": 0.5, "PatientID": "P1"})
    assert excinfo.value.code == E_ARG_FORBIDDEN
    assert "patientid" in FORBIDDEN_ARG_KEYS


def test_工具返回值违约时折叠成错误结果():
    registry = build_compare_registry(
        {"followup_snippet": _factory(lambda **_k: {"has_prior": True, "source": "报告"})}
    )
    result = registry.invoke("followup_snippet", VALID_ARGS["followup_snippet"], idempotency_key=KEY)
    assert result.status == STATUS_ERROR
    assert result.error_code == E_RETURN_MISSING
    assert result.error_code in ERROR_CODES


def test_无契约工具保持自由入参_向后兼容():
    registry = ToolRegistry()
    registry.register("legacy_probe", _factory(lambda **kwargs: {"echo": kwargs}))
    result = registry.invoke("legacy_probe", {"anything": 1}, idempotency_key=KEY)
    assert result.status == STATUS_OK
    assert json.loads(result.content) == {"echo": {"anything": 1}}
    assert registry.contract_of("legacy_probe") is None