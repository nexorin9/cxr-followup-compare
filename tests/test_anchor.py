"""概率锚点字典与向量结构（M3 地基）测试。

覆盖 task 28 的四条验收：定长、取值域、缺类/重复类检测，以及校验失败一律
带**可枚举原因码**并进入「无法判定」路径。
"""

from __future__ import annotations

import pytest

from cxrc.compare import (
    ANCHOR_LENGTH,
    ANCHOR_PROBLEM_CODES,
    ANCHOR_PROBLEM_DUPLICATE,
    ANCHOR_PROBLEM_INCOMPLETE,
    ANCHOR_PROBLEM_MISSING_PRIOR,
    ANCHOR_PROBLEM_NON_NUMERIC,
    ANCHOR_PROBLEM_OUT_OF_RANGE,
    ANCHOR_PROBLEM_UNKNOWN_FINDING,
    FINDING_DEFINITIONS,
    FINDING_KEYS,
    AnchorValidationError,
    AnchorVector,
    VerdictThresholds,
    anchor_delta,
    anchor_from_pairs,
    evaluate_verdict,
    missing_anchor_outcome,
    validate_anchor,
)
from cxrc.compare.delta import ProbabilityVectorError


def _full(**overrides: float) -> dict[str, float]:
    """构造一份合法的 18 类锚点（默认全 0），单点覆盖用于构造异常用例。"""
    vector = {key: 0.0 for key in FINDING_KEYS}
    vector.update(overrides)
    return vector


# ---------------------------------------------------------------------------
# 字典与定长结构
# ---------------------------------------------------------------------------


def test_dictionary_is_eighteen_classes_fixed_length():
    assert ANCHOR_LENGTH == 18
    assert len(FINDING_KEYS) == ANCHOR_LENGTH
    assert len(set(FINDING_KEYS)) == ANCHOR_LENGTH, "18 类征象标识不得重复"
    assert len(FINDING_DEFINITIONS) == ANCHOR_LENGTH
    assert [d.key for d in FINDING_DEFINITIONS] == list(FINDING_KEYS)
    assert [d.index for d in FINDING_DEFINITIONS] == list(range(ANCHOR_LENGTH))
    assert all(d.label_zh for d in FINDING_DEFINITIONS), "每类征象都要有院内口语名"


def test_valid_vector_passes_and_is_fixed_length():
    vector = validate_anchor(_full(nodule=0.31, effusion=0.12), side="本次")

    assert isinstance(vector, AnchorVector)
    assert len(vector) == ANCHOR_LENGTH
    assert vector.side == "本次"
    assert vector.at("nodule") == pytest.approx(0.31)
    assert vector.at("effusion") == pytest.approx(0.12)
    assert set(vector.as_mapping()) == set(FINDING_KEYS)


def test_vector_values_are_aligned_to_finding_order_regardless_of_input_order():
    shuffled = {key: round(index / 100, 2) for index, key in enumerate(reversed(FINDING_KEYS))}

    vector = validate_anchor(shuffled, side="历史")

    assert vector.values == tuple(
        round(FINDING_KEYS.index(key) / 100, 2) for key in reversed(FINDING_KEYS)
    )
    assert vector.fingerprint() == validate_anchor(
        {key: vector.at(key) for key in FINDING_KEYS}, side="历史"
    ).fingerprint()


def test_top_findings_is_deterministic_descending():
    """同值并列时按规范顺序取靠前者，保证展示与指纹稳定。"""
    vector = validate_anchor(_full(mass=0.4, nodule=0.9, edema=0.4), side="本次")

    top = vector.top_findings(3)

    assert [key for key, _, _ in top] == ["nodule", "edema", "mass"]
    assert top[1][1] == "肺水肿", "应带院内口语名"


# ---------------------------------------------------------------------------
# 校验失败：空、缺类、重复类、越界、未知、非数值
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("empty", [None, {}, [], "0.3,0.2", b"nodule"])
def test_empty_or_wrong_type_vector_fails_as_missing_anchor(empty):
    with pytest.raises(AnchorValidationError) as excinfo:
        validate_anchor(empty, side="历史")

    assert excinfo.value.problem == ANCHOR_PROBLEM_MISSING_PRIOR
    assert excinfo.value.side == "历史"
    assert "概率锚点" in str(excinfo.value) or "概率向量" in str(excinfo.value)


def test_missing_class_fails_as_incomplete():
    partial = _full(nodule=0.4)
    partial.pop("pneumothorax")
    partial.pop("hernia")

    with pytest.raises(AnchorValidationError) as excinfo:
        validate_anchor(partial, side="本次")

    assert excinfo.value.problem == ANCHOR_PROBLEM_INCOMPLETE
    assert set(excinfo.value.offenders) == {"pneumothorax", "hernia"}


def test_duplicate_class_fails_instead_of_silently_overwriting():
    pairs = [(key, 0.1) for key in FINDING_KEYS]
    pairs.append(("nodule", 0.7))

    with pytest.raises(AnchorValidationError) as excinfo:
        anchor_from_pairs(pairs, side="本次")

    assert excinfo.value.problem == ANCHOR_PROBLEM_DUPLICATE
    assert excinfo.value.offenders == ("nodule",)


@pytest.mark.parametrize("bad", [1.01, -0.01, 1.5, -2])
def test_probability_out_of_zero_one_fails(bad):
    with pytest.raises(AnchorValidationError) as excinfo:
        validate_anchor(_full(effusion=bad), side="本次")

    assert excinfo.value.problem == ANCHOR_PROBLEM_OUT_OF_RANGE
    assert excinfo.value.offenders == ("effusion",)


def test_boundary_probabilities_zero_and_one_are_accepted():
    vector = validate_anchor(_full(effusion=0.0, nodule=1.0), side="本次")

    assert vector.at("effusion") == 0.0
    assert vector.at("nodule") == 1.0


@pytest.mark.parametrize("bad", ["0.4", None, True, float("nan"), float("inf")])
def test_non_numeric_or_non_finite_probability_fails(bad):
    with pytest.raises(AnchorValidationError) as excinfo:
        validate_anchor(_full(mass=bad), side="本次")

    assert excinfo.value.problem == ANCHOR_PROBLEM_NON_NUMERIC


def test_unknown_finding_fails():
    with pytest.raises(AnchorValidationError) as excinfo:
        validate_anchor(_full(**{"lung_nodule": 0.3}), side="本次")

    assert excinfo.value.problem == ANCHOR_PROBLEM_UNKNOWN_FINDING


def test_unknown_finding_detected_before_missing_class():
    """未知征象不得被当成「缺类」的替罪羊——原因码要指向真正的问题。"""
    broken = {key: 0.1 for key in FINDING_KEYS if key != "hernia"}
    broken["lung_nodule"] = 0.3

    with pytest.raises(AnchorValidationError) as excinfo:
        validate_anchor(broken, side="历史")

    assert excinfo.value.problem == ANCHOR_PROBLEM_UNKNOWN_FINDING


def test_anchor_vector_constructor_rejects_wrong_length():
    with pytest.raises(AnchorValidationError) as excinfo:
        AnchorVector(values=(0.1, 0.2), side="本次")

    assert excinfo.value.problem == "概率向量长度不符"


def test_every_failure_problem_code_is_enumerable():
    assert exc_code_is_registered(ANCHOR_PROBLEM_MISSING_PRIOR)
    assert exc_code_is_registered(ANCHOR_PROBLEM_INCOMPLETE)
    assert exc_code_is_registered(ANCHOR_PROBLEM_OUT_OF_RANGE)
    assert exc_code_is_registered(ANCHOR_PROBLEM_NON_NUMERIC)
    assert exc_code_is_registered(ANCHOR_PROBLEM_UNKNOWN_FINDING)
    assert exc_code_is_registered(ANCHOR_PROBLEM_DUPLICATE)
    assert len(ANCHOR_PROBLEM_CODES) == len(set(ANCHOR_PROBLEM_CODES))


def exc_code_is_registered(code: str) -> bool:
    return code in ANCHOR_PROBLEM_CODES


def test_unregistered_problem_code_cannot_be_raised():
    with pytest.raises(ValueError):
        AnchorValidationError("瞎写的原因码", problem="随手编的码")


# ---------------------------------------------------------------------------
# 校验失败 → 无法判定路径
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "broken",
    [None, {}, "not-a-vector", {**{k: 0.1 for k in FINDING_KEYS if k != "mass"}, "mass": 2.0}],
)
def test_broken_anchor_enters_indeterminate_path(broken):
    with pytest.raises(AnchorValidationError) as excinfo:
        validate_anchor(broken, side="历史")

    outcome = missing_anchor_outcome(excinfo.value)

    assert outcome.verdict == "无法判定"
    assert outcome.indeterminate is True
    assert outcome.reasons == ("缺历史结论或概率锚点",)
    assert excinfo.value.problem in outcome.trigger_text()
    assert outcome.status == "待医师确认"
    assert outcome.writeback_allowed is False
    assert outcome.requires_manual_write is True
    assert outcome.deltas == {}, "锚点不可信时不得产出 Δ"


def test_evaluate_verdict_also_routes_broken_anchor_to_indeterminate():
    """与 evaluate_verdict 内部同源：两侧锚点坏了就走同一条触发路径。"""

    outcome = evaluate_verdict(
        now_probabilities=_full(nodule=0.5),
        prior_probabilities={},
        prior_conclusion="历史已入库结论",
        thresholds=VerdictThresholds(),
    )

    assert outcome.verdict == "无法判定"
    assert outcome.reasons == ("缺历史结论或概率锚点",)
    assert outcome.status == "待医师确认"
    assert outcome.writeback_allowed is False


def test_broken_anchor_is_also_caught_by_historical_exception_name():
    """既有的 ``except ProbabilityVectorError`` 调用方无需改动即可捕获。"""
    with pytest.raises(ProbabilityVectorError) as excinfo:
        validate_anchor({}, side="历史")

    assert excinfo.value.problem == ANCHOR_PROBLEM_MISSING_PRIOR


# ---------------------------------------------------------------------------
# Δ 与向量的下游用法
# ---------------------------------------------------------------------------


def test_anchor_delta_is_fixed_length_and_signed():
    now = _full(nodule=0.6, effusion=0.1)
    prior = _full(nodule=0.4, effusion=0.4)

    deltas = anchor_delta(now, prior)

    assert len(deltas) == ANCHOR_LENGTH
    assert deltas[FINDING_KEYS.index("nodule")] == pytest.approx(0.2)
    assert deltas[FINDING_KEYS.index("effusion")] == pytest.approx(-0.3)


def test_anchor_delta_rejects_when_either_side_broken():
    with pytest.raises(AnchorValidationError) as excinfo:
        anchor_delta(_full(nodule=0.6), None)

    assert excinfo.value.problem == ANCHOR_PROBLEM_MISSING_PRIOR
    assert excinfo.value.side == "历史"


def test_anchor_payload_carries_no_patient_identifier():
    """锚点只含征象与概率：导出/审计对象不得混入患者标识。"""
    payload = validate_anchor(_full(nodule=0.3), side="本次").as_dict()

    flat = repr(payload)
    for banned in ("patient", "PatientID", "EMPI", "住院号", "姓名"):
        assert banned not in flat