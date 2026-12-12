"""M2：与「单次 LLM 直出描述」基线的可复现对照。

对照口径写在 :mod:`cxrc.agent.baseline_compare`，本测试负责**独立复算**：

* 重新跑一遍两条路径（基线 = 一次模型调用直出文本；本方案 = 真编排 + 真留痕），
  自己算出条目一致率 / 方向错误率 / 结论可复算率；
* 把 :data:`REPORT_PATH`（``docs/baseline_comparison.md``）里写着的数字抠出来，
  逐格与独立复算结果比对——文档不是自说自话，是被测试按数字核对的；
* 断言重新渲染出的 Markdown 与落盘文件**逐字节相同**，即这份对照可复现。

模型端点是本机 HTTP 替身（**测试数据层**），逐例返回脚本化的描述文本；
产品代码走的是与真实部署完全相同的 OpenAI-compatible 出站路径、请求头与凭据位。
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from cxrc.agent.baseline_compare import (
    BENCH_VERSION,
    LABEL_BASELINE,
    LABEL_ORCHESTRATION,
    build_bench_cases,
    describe_direction,
    render_markdown,
    run_comparison,
)
from cxrc.gateway import ModelGateway
from model_stub import STUB_TOKEN, UNPARSABLE_SENTINEL, ModelStub

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = PROJECT_ROOT / "docs" / "baseline_comparison.md"

#: 重算用的批量样例数。与 :data:`cxrc.agent.baseline_compare.DEFAULT_CASE_COUNT` 同值。
CASE_COUNT = 40

_AGREEMENT_PATTERN = re.compile(
    r"条目一致率：\*\*([0-9.]+)%\*\*（(\d+)/(\d+) 例判断相同；"
    r"基线单独出条目 (\d+) 例，本方案单独出条目 (\d+) 例）"
)


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    """整模块只跑一次两条路径：40 例 × 2 遍编排，够慢，别每个用例重跑一遍。"""
    cases = build_bench_cases(CASE_COUNT)
    scripted = {
        case.case_id: (case.baseline_description if case.baseline_payable else UNPARSABLE_SENTINEL)
        for case in cases
    }
    log_dir = tmp_path_factory.mktemp("baseline_chains")
    with ModelStub(mode="per_case", case_descriptions=scripted) as stub:
        gateway = ModelGateway(
            base_url=stub.base_url,
            api_key=STUB_TOKEN,
            model="stub-model",
            timeout=15.0,
            # 对照口径：基线侧只给一次机会。真实运行期默认重试 3 次，
            # 这里固定为 1 是为了让「单次调用直出文本」这一基线定义逐字成立。
            max_attempts=1,
        )
        result = run_comparison(cases=cases, gateway=gateway, log_dir=log_dir)
    return result


def _parse_metrics(markdown: str) -> dict[str, dict[str, str]]:
    """从落盘的 Markdown 里抠出三条指标行的数字。**不 import 产品模块的渲染器**。"""
    parsed: dict[str, dict[str, str]] = {}
    for line in markdown.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) != 9 or not cells[1].isdigit() or not cells[2].isdigit():
            continue
        label = cells[0]
        if label not in (LABEL_BASELINE, LABEL_ORCHESTRATION):
            continue
        parsed[label] = {
            "total": cells[1],
            "items": cells[2],
            "item_rate": cells[3],
            "direction_scored": cells[4],
            "direction_errors": cells[5],
            "direction_error_rate": cells[6],
            "recomputable_items": cells[7],
            "reproducibility_rate": cells[8],
        }
    return parsed


# ---------------------------------------------------------------------------
# 样例集本身
# ---------------------------------------------------------------------------


def test_样例集确定性_无随机数():
    """同一份代码重跑必得同一批样例——这是「可复现对照」的前提。"""
    first = build_bench_cases(CASE_COUNT)
    second = build_bench_cases(CASE_COUNT)
    assert first == second
    assert len(first) == CASE_COUNT
    assert len({case.idempotency_key for case in first}) == CASE_COUNT


def test_参考方向与两条路径都无关():
    """参考方向只由确定性判据从概率向量差推出，扫不出方向的样例记「无法判定」。"""
    assert describe_direction("心影大小未见明显改变，请复核。") == "无法判定"
    assert describe_direction("与历史相比为明确变化。") == "明确变化"
    assert describe_direction("与历史相比为明确回退。") == "明确回退"
    assert describe_direction("与历史相比为无明显变化。") == "无明显变化"
    assert describe_direction("与历史相比为轻微变化。") == "轻微变化"
    assert describe_direction("与历史相比为轻微回退。") == "轻微回退"


def test_本方案方向错误为零(report):
    """本方案的方向直接来自确定性判据，参考方向与之逐例一致。"""
    assert report.orchestration.direction_errors == 0
    assert report.orchestration.direction_error_rate == 0.0


def test_本方案结论全部可复算_基线没有可复算对象(report):
    """可复算率：本方案 100%，基线 0%——不是算错，是没有留痕可供第三方复算。"""
    assert report.orchestration.recomputable_items == report.orchestration.items
    assert report.orchestration.reproducibility_rate == 1.0
    assert report.baseline.recomputable_items == 0
    assert report.baseline.reproducibility_rate == 0.0


def test_本方案在配对被拒的样例上不出条目(report):
    """交叉体位这类样例本方案不出条目，基线照样给方向——记为方向错误。"""
    row = next(item for item in report.breakdown if item.key == "cross_view_unpaired")
    assert row.orchestration_emitted == 0
    assert row.baseline_emitted == row.total
    assert row.baseline_direction_errors == row.total
    assert row.reference_verdict == ""


def test_模型返回不可解析时本方案不依赖这一次调用(report):
    """结构化输出失败的那一类：基线整条没了，本方案条目照出。"""
    row = next(item for item in report.breakdown if item.key == "unparsable_reply")
    assert row.baseline_emitted == 0
    assert row.orchestration_emitted == row.total
    assert row.orchestration_direction == "明确变化"


def test_方向错误率基线高于本方案(report):
    assert report.baseline.direction_error_rate > report.orchestration.direction_error_rate


# ---------------------------------------------------------------------------
# 落盘文档：存在 + 数字可被测试独立复算
# ---------------------------------------------------------------------------


def test_对照结果文件存在(report):
    assert REPORT_PATH.exists(), f"缺少对照结果文件：{REPORT_PATH}"
    markdown = REPORT_PATH.read_text(encoding="utf-8")
    assert f"批次版本 `{BENCH_VERSION}`" in markdown
    assert f"样例 {CASE_COUNT} 条" in markdown
    for keyword in ("条目一致率", "方向错误率", "结论可复算率"):
        assert keyword in markdown


def test_三项指标可由测试重新计算并与文件比对(report):
    """核心验收：文档里的每一个数字都由本次测试独立算出，不是抄来的。"""
    parsed = _parse_metrics(REPORT_PATH.read_text(encoding="utf-8"))
    assert set(parsed) == {LABEL_BASELINE, LABEL_ORCHESTRATION}
    for metrics in (report.baseline, report.orchestration):
        row = parsed[metrics.label]
        assert row["total"] == str(metrics.total)
        assert row["items"] == str(metrics.items)
        assert row["item_rate"] == f"{metrics.item_rate:.2%}"
        assert row["direction_scored"] == str(metrics.direction_scored)
        assert row["direction_errors"] == str(metrics.direction_errors)
        assert row["direction_error_rate"] == f"{metrics.direction_error_rate:.2%}"
        assert row["recomputable_items"] == str(metrics.recomputable_items)
        assert row["reproducibility_rate"] == f"{metrics.reproducibility_rate:.2%}"


def test_条目一致率数字与复算一致(report):
    markdown = REPORT_PATH.read_text(encoding="utf-8")
    match = _AGREEMENT_PATTERN.search(markdown)
    assert match, "对照结果文件里找不到条目一致率那一行"
    rate, agree, total, baseline_only, orchestration_only = match.groups()
    assert f"{float(rate):.2f}" == f"{report.agreement.agree_rate * 100:.2f}"
    assert int(agree) == report.agreement.agree
    assert int(total) == report.agreement.total
    assert int(baseline_only) == report.agreement.baseline_only
    assert int(orchestration_only) == report.agreement.orchestration_only
    assert report.agreement.agree + report.agreement.baseline_only + (
        report.agreement.orchestration_only
    ) == report.agreement.total


def test_重渲染与落盘文件逐字节相同(report):
    """这份对照可复现：不含墙钟时间，重跑逐字节相同。"""
    rendered = render_markdown(report)
    if os.environ.get("CXRC_REFRESH_BASELINE_DOC") == "1":
        REPORT_PATH.write_text(rendered, encoding="utf-8")
        pytest.skip("已按 CXRC_REFRESH_BASELINE_DOC=1 重写对照结果文件")
    assert REPORT_PATH.exists(), f"缺少对照结果文件：{REPORT_PATH}"
    on_disk = REPORT_PATH.read_text(encoding="utf-8")
    assert rendered == on_disk, (
        "docs/baseline_comparison.md 与本次重算结果不一致；"
        "确认是代码变了（改用 CXRC_REFRESH_BASELINE_DOC=1 重生成），还是复算不稳定"
    )