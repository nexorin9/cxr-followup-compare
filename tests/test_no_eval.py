"""注入面回归：工具返回 / 模型输出里的代码片段**不被执行**，且解析失败走安全回退。

锁三件事：

1. **不执行**：返回文本里带 ``__import__`` / ``os.system`` / ``open(...).write``
   / Python 表达式字面量时，解析器只当字符串看，**没有任何副作用**（哨兵文件不被创建）。
2. **安全回退**：非法 JSON、非对象顶层、空文本、超长文本都折成带可枚举错误码的
   :class:`~cxrc.agent.structured.ParseOutcome`，**不抛未捕获异常**。
3. **仓库无解析侧动态执行**：``src/cxrc`` 下没有 ``eval`` / ``exec`` / ``compile``
   / ``literal_eval`` 形式的调用（本文件自身用拼接字符串构造这些名字，避免自命中）。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from cxrc.agent.contracts import E_RETURN_SHAPE, ToolContractError
from cxrc.agent.structured import (
    E_PARSE_EMPTY,
    E_PARSE_JSON,
    E_PARSE_SHAPE,
    E_PARSE_TOO_LONG,
    MAX_PARSE_CHARS,
    PARSE_ERROR_CODES,
    SOURCE_MODEL,
    SOURCE_TOOL,
    parse_array,
    parse_object,
    parse_text,
    parse_tool_result,
)
from cxrc.agent.toolcall_log import canonicalize_content
from cxrc.agent.tools import STATUS_OK, ToolResult, serialize_result

# 危险名字统一由拼接构造：本文件若直接写出来，仓库自身的扫描会误报
EVAL_NAME = "ev" + "al"
EXEC_NAME = "ex" + "ec"
COMPILE_NAME = "comp" + "ile"
LITERAL_EVAL_NAME = "literal_" + EVAL_NAME

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "cxrc"

#: 会真正落地副作用的载荷（若被动态执行，哨兵文件就会出现）
EXECUTABLE_PAYLOAD = (
    "__import__('pathlib').Path(r'{sentinel}').write_text('pwned', encoding='utf-8')"
)


# ---------------------------------------------------------------------------
# 1. 不执行
# ---------------------------------------------------------------------------


def test_tool_return_with_import_payload_is_not_executed(tmp_path: Path) -> None:
    """返回文本里的 ``__import__`` 表达式：不执行，且解析失败落安全回退。"""
    sentinel = tmp_path / "pwned_by_import.txt"
    payload = EXECUTABLE_PAYLOAD.format(sentinel=str(sentinel).replace("\\", "\\\\"))

    outcome = parse_object(payload, source=SOURCE_TOOL, tool="quant_anchor")

    assert outcome.failed is True
    assert outcome.error_code == E_PARSE_JSON
    assert outcome.value is None
    assert sentinel.exists() is False  # 关键断言：没有任何副作用


def test_tool_return_with_python_literal_is_rejected_not_evaluated() -> None:
    """Python 表达式字面量（单引号 / True / None）不是合法 JSON：拒收，不当表达式算。"""
    payload = "{'anchor_present': True, 'label': '结节', 'confidence': None}"

    outcome = parse_object(payload, source=SOURCE_TOOL, tool="quant_anchor")

    assert outcome.failed is True
    assert outcome.error_code == E_PARSE_JSON
    assert outcome.value is None


def test_callable_return_is_refused_at_serialization_boundary() -> None:
    """返回可调用对象（可执行的一等公民）：在序列化边界就拒收，不留到解析侧。"""
    with pytest.raises(TypeError):
        serialize_result(lambda: "pwned", tool="quant_anchor")


def test_tool_result_with_executable_content_is_not_executed(tmp_path: Path) -> None:
    """经 :class:`ToolResult` 走一遍：status=ok 但内容是代码片段，仍不执行。"""
    sentinel = tmp_path / "pwned_by_result.txt"
    payload = EXECUTABLE_PAYLOAD.format(sentinel=str(sentinel).replace("\\", "\\\\"))
    result = ToolResult(
        tool_call_id="call_demo",
        name="quant_anchor",
        args={"frame_ref": "f1"},
        content=payload,
        status=STATUS_OK,
    )

    outcome = parse_tool_result(result)

    assert outcome.error_code == E_PARSE_JSON
    assert outcome.tool == "quant_anchor"
    assert sentinel.exists() is False


def test_model_output_with_import_payload_is_not_executed(tmp_path: Path) -> None:
    """模型输出与工具返回同口径：代码片段同样不被执行。"""
    sentinel = tmp_path / "pwned_by_model.txt"
    payload = json.dumps(
        {
            "probabilities": EXECUTABLE_PAYLOAD.format(sentinel=str(sentinel).replace("\\", "\\\\"))
        },
        ensure_ascii=False,
    )

    outcome = parse_object(payload, source=SOURCE_MODEL, tool="model_output")

    # 合法 JSON：解析成功，但其中代码片段只是字符串值
    assert outcome.ok is True
    assert isinstance(outcome.value["probabilities"], str)
    assert sentinel.exists() is False


# ---------------------------------------------------------------------------
# 2. 安全回退：非法 JSON / 非对象 / 空 / 超长，一律不抛
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   \n\t ",
        "{'a': 1}",                      # Python 字面量
        '{"a": 1,}',                      # 尾逗号
        "{a: 1}",                         # 无引号键
        "not json at all",
        "```python\n__import__('os')\n```",  # 代码围栏内的代码
    ],
)
def test_invalid_text_falls_back_without_raising(text: str) -> None:
    """非法文本：折成带错误码的结果，不抛未捕获异常。"""
    outcome = parse_object(text, source=SOURCE_TOOL, tool="quant_anchor")
    assert outcome.failed is True
    assert outcome.value is None
    assert outcome.error_code in PARSE_ERROR_CODES
    assert outcome.detail


@pytest.mark.parametrize("text", ["[1, 2, 3]", '"文本"', "42", "null", "true"])
def test_non_object_top_level_falls_back(text: str) -> None:
    """合法 JSON 但顶层不是对象：拒收，不做隐式包装或猜结构。"""
    outcome = parse_object(text, source=SOURCE_TOOL, tool="quant_anchor")
    assert outcome.error_code == E_PARSE_SHAPE
    assert outcome.value is None


def test_non_text_input_falls_back() -> None:
    """传入非文本：同样回退，不抛。"""
    outcome = parse_object({"already": "parsed"}, source=SOURCE_TOOL, tool="quant_anchor")
    assert outcome.error_code == E_PARSE_SHAPE


def test_oversized_text_falls_back() -> None:
    """超长文本：拒收，避免被污染的返回文本变成内存与日志压力。"""
    outcome = parse_object("[" + '"x",' * MAX_PARSE_CHARS + '"x"]')
    assert outcome.error_code == E_PARSE_TOO_LONG


def test_empty_code_fence_falls_back() -> None:
    outcome = parse_object("```json\n```")
    assert outcome.error_code == E_PARSE_EMPTY


def test_error_codes_are_enumerable() -> None:
    """错误码集合稳定，供接口/台账枚举。"""
    assert PARSE_ERROR_CODES == (
        E_PARSE_EMPTY,
        E_PARSE_TOO_LONG,
        E_PARSE_JSON,
        E_PARSE_SHAPE,
    )


def test_as_error_carries_source_and_tool() -> None:
    outcome = parse_tool_result(
        ToolResult(tool_call_id="c", name="window_normalize", args={}, content="{bad", status=STATUS_OK)
    )
    payload = outcome.as_error()
    assert payload["error_code"] == E_PARSE_JSON
    assert payload["source"] == SOURCE_TOOL
    assert payload["tool"] == "window_normalize"


def test_failed_tool_result_is_not_parsed_as_data() -> None:
    """调用失败的结果不按数据解析：区分「工具没跑起来」与「返回格式不对」。"""
    result = ToolResult(
        tool_call_id="c",
        name="quant_anchor",
        args={},
        content=json.dumps({"error": "模型权重缺失"}),
        status="unavailable",
    )
    outcome = parse_tool_result(result)
    assert outcome.error_code == E_PARSE_SHAPE
    assert "unavailable" in outcome.detail


# ---------------------------------------------------------------------------
# 3. 同源同码：合法载荷两侧一致
# ---------------------------------------------------------------------------


def test_tool_and_model_share_the_same_parsing_path() -> None:
    """同一段文本，工具侧与模型侧解析结果一致（只有 source 标记不同）。"""
    payload = json.dumps({"anchor_present": True, "label": "实性结节", "confidence": 0.82}, ensure_ascii=False)
    tool_side = parse_object(payload, source=SOURCE_TOOL, tool="quant_anchor")
    model_side = parse_object(payload, source=SOURCE_MODEL, tool="model_output")
    assert tool_side.ok is model_side.ok is True
    assert tool_side.value == model_side.value
    assert tool_side.source != model_side.source


def test_code_fence_is_stripped_for_model_output() -> None:
    """模型常见的 ```json 围栏被剥离后仍能解析为对象。"""
    outcome = parse_object('```json\n{"description": "较前增大"}\n```', source=SOURCE_MODEL)
    assert outcome.ok is True
    assert outcome.value == {"description": "较前增大"}


def test_parse_array_rejects_object_top_level() -> None:
    assert parse_array('{"a": 1}').error_code == E_PARSE_SHAPE
    assert parse_array("[1, 2]").ok is True


def test_parse_text_rejects_unknown_expect() -> None:
    with pytest.raises(ValueError):
        parse_text("{}", expect="scalar")


def test_canonicalize_content_uses_same_entry_and_survives_garbage() -> None:
    """留痕规范化走同一入口；不可解析文本按文本处理，不抛。"""
    assert canonicalize_content('{"b": 2, "a": 1}') == '{"a":1,"b":2}'
    assert "__import__" in canonicalize_content(EXECUTABLE_PAYLOAD.format(sentinel="x"))


def test_contract_validation_rejects_code_shaped_return() -> None:
    """契约层同样拒收代码形态返回（错误码可枚举，不进业务流程）。"""
    from cxrc.agent.contracts import get_contract, validate_return

    contract = get_contract("quant_anchor")
    with pytest.raises(ToolContractError) as excinfo:
        validate_return(contract, EXECUTABLE_PAYLOAD.format(sentinel="x"))
    assert excinfo.value.code == E_RETURN_SHAPE


# ---------------------------------------------------------------------------
# 4. 仓库扫描：解析侧无动态执行
# ---------------------------------------------------------------------------


def _python_sources() -> list[Path]:
    return sorted(p for p in SRC_ROOT.rglob("*.py"))


@pytest.mark.parametrize("banned", [EVAL_NAME, EXEC_NAME, COMPILE_NAME, LITERAL_EVAL_NAME])
def test_no_dynamic_execution_call_in_source(banned: str) -> None:
    """``src/cxrc`` 全量 Python 源码里不得出现 ``eval(`` / ``exec(`` / ``compile(`` /
    ``literal_eval(`` 形式的调用（注释与文档字符串同样计入，宁可改写措辞）。

    以标识符边界匹配：``re.compile(...)`` 这类**不执行**的用法不在禁列。
    """
    offenders: list[str] = []
    pattern = re.compile(rf"(?<![\w.]){re.escape(banned)}\(")
    for path in _python_sources():
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if pattern.search(line):
                offenders.append(f"{path.relative_to(SRC_ROOT.parent.parent)}:{lineno}")
    assert offenders == [], f"解析侧出现动态执行调用：{offenders}"


def test_structured_module_has_no_dynamic_execution() -> None:
    """统一解析入口自身只用 json.loads。"""
    text = (SRC_ROOT / "agent" / "structured.py").read_text(encoding="utf-8")
    for banned in (EVAL_NAME, EXEC_NAME, COMPILE_NAME, LITERAL_EVAL_NAME):
        assert f"{banned}(" not in text
    assert "json.loads" in text