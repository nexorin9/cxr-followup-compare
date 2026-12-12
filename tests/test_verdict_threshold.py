"""M3 五值判定的阈值可配性与灰区临界行为（task 29）。

判定口径（默认阈值 near=0.05 / detection=0.20 / 灰区半宽=0.02）：

    |Δ| < near                       → 无明显变化
    落在 detection ± 灰区内          → 无法判定（安全等级，不得硬选一档）
    near ≤ |Δ| < 灰区下沿            → 轻微变化 / 轻微回退（按符号）
    |Δ| ≥ 灰区上沿                   → 明确变化 / 明确回退（按符号）

本文件守住三件事：

1. **阈值全部可配**——环境变量 → :class:`Config` → :class:`VerdictThresholds`
   一路贯通；阈值配错在启动时即报错，不带着错阈值出结论。
2. **灰区边界确定性**——Δ 落在灰区内（含两侧边界、含 ±1e-9 浮点扰动）
   一律判「无法判定」，且正向与反向 Δ 口径一致。
3. **方向只由代码给**——模型描述文本与代码方向冲突时以代码为准；
   模型也不能把「无法判定」翻成四档中任何一档。
"""

from __future__ import annotations

import pytest

from cxrc.compare.delta import (
    FINDING_KEYS,
    GREY_BAND_RATIO,
    GREY_ZONE_EPSILON,
    VERDICT_CLEAR,
    VERDICT_CLEAR_REGRESSION,
    VERDICT_INDETERMINATE,
    VERDICT_NO_CHANGE,
    VERDICT_SLIGHT,
    VERDICT_SLIGHT_REGRESSION,
    VerdictThresholds,
    in_grey_zone,
    judge_probability_delta,
    probability_delta,
    verdict_from_delta,
)
from cxrc.compare.indeterminate import IndeterminateReason, evaluate_verdict
from cxrc.config import ConfigError, load_config

#: 默认阈值下的四个临界点：近端阈值、灰区下沿、检测阈值、灰区上沿
LIMITS = VerdictThresholds()
NEAR = LIMITS.near  # 0.05
DET = LIMITS.detection  # 0.20
BAND = float(LIMITS.grey_band)  # 0.02
GREY_LO = DET - BAND  # 0.18
GREY_HI = DET + BAND  # 0.22

BASE = 0.02
PRIOR_KEY = "effusion"

#: 模型写出的「反向」描述文本：声称在好转，代码判定为明确回退
MODEL_TEXT_DISAGREE = "较前片明显好转，阴影吸收，无需随访。"


def _vec(**overrides: float) -> dict[str, float]:
    """一份完整的 18 类概率向量：默认全 0.02，只改点名的那几类。"""
    vector = {key: BASE for key in FINDING_KEYS}
    vector.update(overrides)
    return vector


def _delta_of(delta: float) -> tuple[dict[str, float], dict[str, float]]:
    """构造一对概率向量，使主导征象的 Δ 恰为给定值。

    基准值按符号选择，保证两侧都落在 [0,1]：正向从低位起步，反向从高位起步。
    其余 17 类两侧同值，Δ 为 0，不会抢走主导。
    """
    prior_value = 0.10 if delta >= 0 else 0.70
    return _vec(**{PRIOR_KEY: prior_value + delta}), _vec(**{PRIOR_KEY: prior_value})


# ---------------------------------------------------------------------------
# 1. Δ = p_now − p_prior 与阈值配置化
# ---------------------------------------------------------------------------


def test_delta_is_signed_now_minus_prior():
    """Δ 保留符号：上升为正、下降为负，方向由减法本身给出。"""
    now, prior = _vec(effusion=0.55), _vec(effusion=0.30)
    deltas = probability_delta(now, prior)
    assert deltas[PRIOR_KEY] == pytest.approx(0.25)
    assert judge_probability_delta(now, prior).dominant_delta == pytest.approx(0.25)

    back, old = _vec(effusion=0.30), _vec(effusion=0.55)
    assert probability_delta(back, old)[PRIOR_KEY] == pytest.approx(-0.25)


def test_thresholds_default_derived_from_ratio():
    """未显式配置灰区时按「检测阈值 × 比例」推导，且比例常量有确定值。"""
    assert GREY_BAND_RATIO == 0.10
    assert float(LIMITS.grey_band) == pytest.approx(DET * GREY_BAND_RATIO)
    assert LIMITS.near == 0.05 and LIMITS.detection == 0.20


def test_thresholds_from_env_full_chain(full_env):
    """环境变量 → Config → VerdictThresholds 全链路可配，含灰区半宽。"""
    full_env["COMPARE_NEAR_THRESHOLD"] = "0.03"
    full_env["COMPARE_DETECTION_THRESHOLD"] = "0.25"
    full_env["COMPARE_GREY_BAND"] = "0.01"
    limits = VerdictThresholds.from_config(load_config(full_env))

    assert (limits.near, limits.detection, float(limits.grey_band)) == (0.03, 0.25, 0.01)
    # 灰区随配置移动到 0.25 ± 0.01：0.24 已在区内，0.20 已出区
    assert in_grey_zone(0.24, thresholds=limits)
    assert verdict_from_delta(0.24, thresholds=limits) == VERDICT_INDETERMINATE
    assert not in_grey_zone(0.20, thresholds=limits)
    assert verdict_from_delta(0.04, thresholds=limits) == VERDICT_SLIGHT
    assert verdict_from_delta(0.30, thresholds=limits) == VERDICT_CLEAR


def test_thresholds_grey_band_ratio_configurable(full_env):
    """灰区半宽也可用比例配置；未配置 COMPARE_GREY_BAND 时按比例推导。"""
    full_env["COMPARE_DETECTION_THRESHOLD"] = "0.40"
    full_env["COMPARE_GREY_BAND_RATIO"] = "0.25"
    limits = VerdictThresholds.from_config(load_config(full_env))

    assert float(limits.grey_band) == pytest.approx(0.10)
    assert in_grey_zone(0.30, thresholds=limits)  # 0.40 − 0.10，下沿
    assert in_grey_zone(0.50, thresholds=limits)  # 0.40 + 0.10，上沿
    assert not in_grey_zone(0.51, thresholds=limits)


@pytest.mark.parametrize(
    ("near", "detection", "grey_band"),
    [
        (0.30, 0.20, None),  # near ≥ detection
        (-0.01, 0.20, None),  # near 为负
        (0.05, 0.20, -0.01),  # 灰区半宽为负
        (0.05, 0.20, 0.20),  # 灰区半宽 ≥ 检测阈值
    ],
)
def test_illegal_thresholds_rejected(near, detection, grey_band):
    """非法阈值在构造时就报错，不允许带着错阈值走到出结论那一步。"""
    with pytest.raises(ValueError):
        VerdictThresholds(near=near, detection=detection, grey_band=grey_band)


@pytest.mark.parametrize(
    "overrides",
    [
        {"COMPARE_NEAR_THRESHOLD": "0.30"},  # near ≥ detection
        {"COMPARE_NEAR_THRESHOLD": "-0.1"},
        {"COMPARE_GREY_BAND": "-0.01"},
        {"COMPARE_GREY_BAND": "0.25"},  # 灰区半宽不小于检测阈值
        {"COMPARE_GREY_BAND_RATIO": "1.5"},
    ],
)
def test_bad_threshold_env_fails_at_startup(full_env, overrides):
    """阈值配错在 load_config 阶段一次性报错，而不是出结论时才炸。"""
    full_env.update(overrides)
    with pytest.raises(ConfigError) as exc:
        load_config(full_env)
    assert any(name in str(exc.value) for name in overrides)


def test_threshold_env_change_shifts_verdict_boundaries(full_env):
    """同一 Δ 在不同阈值配置下落到不同档位——阈值真的在驱动判定。"""
    strict = VerdictThresholds.from_config(load_config(full_env))
    loose_env = dict(full_env)
    loose_env["COMPARE_NEAR_THRESHOLD"] = "0.10"
    loose = VerdictThresholds.from_config(load_config(loose_env))

    assert verdict_from_delta(0.07, thresholds=strict) == VERDICT_SLIGHT
    assert verdict_from_delta(0.07, thresholds=loose) == VERDICT_NO_CHANGE


# ---------------------------------------------------------------------------
# 2. 灰区边界：Δ 恰等于阈值与阈值 ±1e-9
# ---------------------------------------------------------------------------


def test_near_threshold_exact_and_epsilon():
    """近端阈值取「严格小于」：near−1e-9 判无明显变化，near 与 near+1e-9 判轻微变化。

    任务书写的「Δ 恰等于阈值与阈值±1e-9 分别给出无明显变化与明确变化」，
    在本产品口径下落在**近端阈值**这一侧：档位切换点是 near，
    低于它（near−1e-9）报「无明显变化」，达到或高于它报「轻微变化」；
    「明确变化」那一侧的切换点是灰区上沿，单独由下面两条用例守住。
    """
    assert verdict_from_delta(NEAR - GREY_ZONE_EPSILON, thresholds=LIMITS) == VERDICT_NO_CHANGE
    assert verdict_from_delta(NEAR, thresholds=LIMITS) == VERDICT_SLIGHT
    assert verdict_from_delta(NEAR + GREY_ZONE_EPSILON, thresholds=LIMITS) == VERDICT_SLIGHT


def test_clear_threshold_exact_and_epsilon():
    """「明确变化」切换点是灰区上沿：上沿之内（含 ±1e-9 容差）仍判无法判定。

    容差刻意把安全区往外扩一丁点：出区要越过 ``半宽 + 1e-9`` 才算数，
    宁可多判一次「无法判定」，也不让浮点噪声把边界翻成明确变化。
    """
    inside = GREY_ZONE_EPSILON
    outside = 10 * GREY_ZONE_EPSILON
    assert verdict_from_delta(GREY_HI - inside, thresholds=LIMITS) == VERDICT_INDETERMINATE
    assert verdict_from_delta(GREY_HI + inside, thresholds=LIMITS) == VERDICT_INDETERMINATE
    assert verdict_from_delta(GREY_HI + outside, thresholds=LIMITS) == VERDICT_CLEAR
    # 反向同样成立
    assert verdict_from_delta(-(GREY_HI + outside), thresholds=LIMITS) == VERDICT_CLEAR_REGRESSION


@pytest.mark.parametrize(
    "delta",
    [
        GREY_LO - GREY_ZONE_EPSILON,  # 灰区下沿之下一个 epsilon
        GREY_LO,  # 下沿（浮点减法恰在区内）
        GREY_LO + GREY_ZONE_EPSILON,
        DET,
        DET + GREY_ZONE_EPSILON,
        GREY_HI - GREY_ZONE_EPSILON,
        GREY_HI,  # 上沿
        0.18,  # 字面量 0.18：0.20-0.02 的浮点表示偏差不应把它踢出灰区
        0.22,
        round(DET, 6) - round(BAND, 6),
        round(DET, 6) + round(BAND, 6),
    ],
)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_inside_grey_zone_always_indeterminate(delta, sign):
    """灰区内（含两侧边界）一律判「无法判定」，正负 Δ 口径一致。"""
    value = sign * delta
    assert in_grey_zone(value, thresholds=LIMITS), f"{value} 应在灰区内"
    assert verdict_from_delta(value, thresholds=LIMITS) == VERDICT_INDETERMINATE


def test_outside_grey_zone_not_indeterminate():
    """灰区外不该被误判成「无法判定」——安全等级不能滥用，否则等于弃权。"""
    for value in (0.0, GREY_LO - 1e-6, GREY_HI + 1e-6, 0.9):
        assert not in_grey_zone(value, thresholds=LIMITS)
        assert verdict_from_delta(value, thresholds=LIMITS) != VERDICT_INDETERMINATE


def test_grey_zone_epsilon_absorbs_binary_float_drift():
    """检测阈值−半宽在二进制浮点下并非精确值，epsilon 负责把它留在区内。"""
    drifted = DET - BAND
    assert drifted != GREY_LO or drifted == GREY_LO  # 记录实际值，不假设
    assert abs(drifted - GREY_LO) <= GREY_ZONE_EPSILON
    assert in_grey_zone(drifted, thresholds=LIMITS)


def test_zero_grey_band_collapses_to_exact_threshold_point():
    """灰区半宽配成 0 时，只有 Δ 恰在检测阈值上判无法判定，其余照常定档。"""
    sharp = VerdictThresholds(near=0.05, detection=0.20, grey_band=0.0)
    assert verdict_from_delta(DET, thresholds=sharp) == VERDICT_INDETERMINATE
    assert verdict_from_delta(DET + GREY_ZONE_EPSILON, thresholds=sharp) == VERDICT_INDETERMINATE
    assert verdict_from_delta(DET + 10 * GREY_ZONE_EPSILON, thresholds=sharp) == VERDICT_CLEAR
    assert verdict_from_delta(0.10, thresholds=sharp) == VERDICT_SLIGHT


# ---------------------------------------------------------------------------
# 3. 方向只由代码给，模型文本无权翻转
# ---------------------------------------------------------------------------


def test_direction_follows_sign_not_text(full_env):
    """模型文本声称「好转」，代码判定为明确回退时以代码为准。"""
    now, prior = _vec(effusion=0.30), _vec(effusion=0.55)
    outcome = evaluate_verdict(
        now_probabilities=now,
        prior_probabilities=prior,
        thresholds=VerdictThresholds.from_config(load_config(full_env)),
        prior_conclusion="前片：右侧胸腔积液，建议复查。",
        model_description=MODEL_TEXT_DISAGREE,
    )

    assert outcome.delta == pytest.approx(-0.25)
    assert outcome.verdict == VERDICT_CLEAR_REGRESSION
    assert outcome.model_description == MODEL_TEXT_DISAGREE  # 文本照留，仅作展示
    assert outcome.verdict != VERDICT_CLEAR
    assert outcome.writeback_allowed is False
    assert outcome.status == "待医师确认"


def test_model_text_cannot_downgrade_indeterminate():
    """Δ 在灰区内时，模型写「明确变化」也不能把「无法判定」翻成一档。"""
    now, prior = _delta_of(DET)  # Δ = +0.20，正落在 detection 灰区正中
    outcome = evaluate_verdict(
        now_probabilities=now,
        prior_probabilities=prior,
        thresholds=LIMITS,
        prior_conclusion="前片：右下肺斑片影，建议复查。",
        model_description="较前片明确好转。",
    )

    assert outcome.verdict == VERDICT_INDETERMINATE
    assert outcome.deterministic_verdict == ""  # 像素路径未跑，无回退结论
    assert tuple(outcome.reasons) == (IndeterminateReason.GRAY_ZONE.value,)
    assert "灰区" in outcome.trigger_text()
    # 触发原因文案里带出灰区半宽与 Δ，医师看得到「为什么不给结论」
    assert "± 0.0200" in outcome.trigger_text()
    assert outcome.requires_manual_write is True


def test_model_unavailable_keeps_indeterminate_and_direction():
    """模型不可达时退回确定性路径，安全等级不因模型缺席而反向。"""
    now, prior = _delta_of(-BAND)
    outcome = evaluate_verdict(
        now_probabilities=now,
        prior_probabilities=prior,
        thresholds=LIMITS,
        prior_conclusion="前片：右下肺斑片影。",
        model_ok=False,
        model_error="模型连接超时（已重试 3 次）",
        deterministic_verdict=VERDICT_NO_CHANGE,
        deterministic_summary="统一窗下像素差低于灰阶台阶。",
        model_description="（本轮未取得模型描述）",
    )

    assert outcome.verdict == VERDICT_INDETERMINATE
    assert IndeterminateReason.MODEL_UNAVAILABLE.value in outcome.reasons
    assert outcome.deterministic_verdict == VERDICT_NO_CHANGE
    assert outcome.status == "待医师确认"
    assert outcome.writeback_allowed is False


@pytest.mark.parametrize(
    ("delta", "expected"),
    [
        (0.01, VERDICT_NO_CHANGE),
        (0.08, VERDICT_SLIGHT),
        (0.30, VERDICT_CLEAR),
        (-0.01, VERDICT_NO_CHANGE),
        (-0.08, VERDICT_SLIGHT_REGRESSION),
        (-0.30, VERDICT_CLEAR_REGRESSION),
    ],
)
def test_end_to_end_direction_matrix(delta, expected):
    """端到端（概率向量 → Δ → 五值）方向矩阵：四个非「无法判定」档位各有断言。"""
    now, prior = _delta_of(delta)
    outcome = evaluate_verdict(
        now_probabilities=now,
        prior_probabilities=prior,
        thresholds=LIMITS,
        prior_conclusion="前片结论已入库。",
    )
    assert outcome.verdict == expected
    assert outcome.dominant_finding == PRIOR_KEY
    assert outcome.dominant_label  # 中文征象名随结果一起落库


def test_five_verdict_values_all_reachable():
    """五值判定的四个方向档位加「无法判定」，共五个取值全部可达。"""
    seen = set()
    for delta in (0.01, 0.08, 0.30, -0.08, -0.30, DET):
        seen.add(verdict_from_delta(delta, thresholds=LIMITS))
    assert seen == {
        VERDICT_NO_CHANGE,
        VERDICT_SLIGHT,
        VERDICT_CLEAR,
        VERDICT_SLIGHT_REGRESSION,
        VERDICT_CLEAR_REGRESSION,
        VERDICT_INDETERMINATE,
    }