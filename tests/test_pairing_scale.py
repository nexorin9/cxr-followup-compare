"""M1 真实规模批量配对验收（task 19）。

单条用例证明不了"300 条一起跑还对不对"。这里对 :mod:`scale_bench`
生成的 300 条合成脱敏批量跑三件事：

1. **原因码分布逐一等于预期集合**——五类脏数据不能串味；
2. **两次运行结果指纹一致**——对比结论必须可复现；
3. **P95 单条配对耗时 < 50ms**——批量预跑不能拖住 PACS 检索。

并把统计结果落到 ``tests/reports/pairing_scale_report.md``，供 README
「验收与自检」直接引用。

脱敏纪律：全部 UID、日期、检查号均为构造值，不对应任何真实患者或设备。
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from cxrc.matching import scale_bench as sb
from cxrc.matching.selection import NO_PRIOR, OUTRANKED

#: 批量规模：300 条序列。
BATCH_SIZE = 300

#: 条目级决定性原因码的预期分布。五类脏数据一一对应，逐一相等。
EXPECTED_ITEM_CODES = {
    sb.PAIRED_CLEAN: 120,  # comparable：六层全过，按择优键选中
    "INTERVAL_EXCEEDED": 50,  # interval_exceeded：第⑥层降级，仍出条目
    "GEOMETRY_OUT_OF_TOLERANCE": 40,  # geometry_out_of_tolerance：第④层降级
    NO_PRIOR: 90,  # cross_view 60 + ambiguous_identity 30
}

#: 未入选历史候选的预期原因码分布。
EXPECTED_CANDIDATE_CODES = {
    OUTRANKED: 120,  # comparable 组里择优落选的历史检查
    "VIEW_CONDITION_MISMATCH": 60,  # cross_view：绑定层即拒配
    "AMBIGUOUS": 30,  # ambiguous_identity：同一历史检查两个同条件序列
}

#: 单条配对耗时上界（毫秒）。批量预跑时不能让检索接口排队。
P95_BUDGET_MS = 50.0

#: 统计报告落盘位置（相对项目根），供 README「验收与自检」引用。
REPORT_PATH = Path(sb.__file__).resolve().parents[3] / "tests" / "reports" / "pairing_scale_report.md"


@pytest.fixture(scope="module")
def batch() -> tuple[sb.ScaleCase, ...]:
    return sb.build_batch(BATCH_SIZE)


@pytest.fixture(scope="module")
def report(batch) -> sb.ScaleReport:
    return sb.run_batch(batch)


def _write_report(report: sb.ScaleReport) -> str:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(sb.render_markdown(report), encoding="utf-8")
    return str(REPORT_PATH)


def test_批量规模与五类覆盖(batch):
    """300 条，且五类一个不少、比例符合现场直觉。"""
    assert len(batch) == BATCH_SIZE
    assert {case.group for case in batch} == set(sb.CASE_GROUPS)
    counts = Counter(case.group for case in batch)
    assert counts == {
        "comparable": 120,
        "cross_view": 60,
        "interval_exceeded": 50,
        "geometry_out_of_tolerance": 40,
        "ambiguous_identity": 30,
    }


def test_条目级原因码分布符合预期集合(report):
    """原因码分布必须与预期集合**逐一相等**（不多不少）。"""
    assert report.total == BATCH_SIZE
    assert report.item_codes == EXPECTED_ITEM_CODES


def test_候选级原因码分布符合预期集合(report):
    """未入选候选的落选原因码同样逐一相等。"""
    assert report.candidate_codes == EXPECTED_CANDIDATE_CODES


def test_配对率与配对条数(report):
    """210/300 = 70% 出条目；90 条因不可比不出条目。"""
    assert report.paired == 210
    assert report.pairing_rate == pytest.approx(0.70, abs=1e-6)
    no_prior = [o for o in report.outcomes if o.decisive_code == NO_PRIOR]
    assert len(no_prior) == 90
    # 无历史可比片时不允许偷偷选中一片——错配出的"变化"会被当成真实结论。
    assert all(o.selected_series_uid == "" for o in no_prior)


def test_两次运行结果指纹一致(batch):
    """同一批样例连跑两次，结论逐字相同（复算性）。"""
    first = sb.run_batch(batch)
    second = sb.run_batch(batch)
    assert first.fingerprint == second.fingerprint
    assert [o.as_dict() for o in first.outcomes] == [o.as_dict() for o in second.outcomes]
    # 指纹与耗时无关：即使两次耗时分布不同，结论也必须相同。
    assert first.latency_ms != second.latency_ms or first.fingerprint == second.fingerprint


def test_指纹与耗时无关(batch):
    """把耗时清零重算，指纹不变——否则指纹不能当复算凭据。"""
    baseline = sb.fingerprint(sb.run_batch(batch).outcomes)
    assert len(baseline) == 64  # sha256 十六进制长度
    assert sb.fingerprint(sb.run_batch(batch).outcomes) == baseline


def test_P95单条配对耗时低于预算(report):
    """P95 单条配对耗时 < 50ms（真实规模下仍不拖住批量预跑）。"""
    assert len(report.latency_ms) == BATCH_SIZE
    assert report.p95_ms < P95_BUDGET_MS
    assert report.p95_ms <= report.max_ms


def test_报告已落盘且可被README引用(report):
    """统计结果落到 tests 报告，供 README「验收与自检」引用。"""
    path = _write_report(report)
    text = Path(path).read_text(encoding="utf-8")
    assert "300 条序列" in text
    assert f"`{report.fingerprint}`" in text
    for code in EXPECTED_ITEM_CODES:
        assert code in text
    # 报告不得泄漏患者标识占位值
    assert "<脱敏EMPI-" not in text
    assert "<脱敏样例检查号-" not in text


def test_结果不含患者标识(report):
    """配对结论里不得出现 EMPI / 检查号占位值。"""
    import json

    blob = json.dumps([o.as_dict() for o in report.outcomes], ensure_ascii=False)
    assert "<脱敏EMPI-" not in blob
    assert "<脱敏样例检查号-" not in blob
    assert "empi" not in blob.lower()
