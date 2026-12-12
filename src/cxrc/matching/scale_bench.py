"""M1 真实规模批量配对与复算验收（task 19，深度口径 c）。

单条用例只能证明"这一组能配上"。放射科真正要签字的是**一整个随访批次**：
上午导出的 300 条待比对序列里，混着交叉体位、时间超窗、几何越界和
"同一检查两个同条件序列"的历史脏数据。信息科要回答的是三个问题：

1. **配对率是多少**——哪些条目根本不会出现在医师的待确认列表里；
2. **拒配原因码怎么分布**——脏数据集中在哪一层，是 PACS 元数据问题还是
   检查安排问题；
3. **同一样例跑两次结果是否一样**——不可复现的对比结论没人敢签；
4. **单条耗时**能不能支撑批量预跑而不拖住 PACS 检索。

本模块把这件事做成**可复用的验收台**：构造 300 条脱敏合成样例（覆盖
可比 / 交叉体位 / 超窗 / 几何越界 / 歧义身份五类），逐条走**真实产品路径**
——先 :func:`~cxrc.matching.identity.bind_four_keys` 绑定四键，再
:func:`~cxrc.matching.selection.select_prior` 跑六层判据与确定性择优——
然后统计配对率、原因码分布、单条耗时，并给出**结果指纹**（sha256）
供两次运行比对。

脱敏纪律：全部 UID、日期、检查号均为构造值，**不对应任何真实患者或设备**；
患者标识只以 :class:`~cxrc.matching.identity.EntityHandle` 在内存中存在，
不进本模块任何返回结构、不进报告文本。
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, timedelta

from ..dicomweb.qido import SeriesCandidate
from .comparability import CODE_LABELS, FrameMeta, Severity
from .identity import EntityHandle, PairingRejected, bind_four_keys
from .selection import (
    NO_PRIOR,
    OUTRANKED,
    OUTRANKED_LABEL,
    HistoricalCandidate,
    SelectionOutcome,
    select_prior,
)

#: 五类样例。顺序即报告里的展示顺序，也是预期原因码集合的分组依据。
CASE_GROUPS = (
    "comparable",  # 六层全过 → 择优选中
    "cross_view",  # 历史侧交叉体位 → 绑定层拒配
    "interval_exceeded",  # 间隔超窗 → 第⑥层降级，仍出条目
    "geometry_out_of_tolerance",  # 几何越界 → 第④层降级，仍出条目
    "ambiguous_identity",  # 同一历史检查两个同条件序列 → 判歧义
)

#: 默认批量规模（task.json 定的「300 条序列」）。
DEFAULT_BATCH_SIZE = 300

#: 基准日期（合成样例锚点，非真实检查日期）。
ANCHOR = date(2026, 1, 6)

#: 择优键全同时用来兜底的"完全可比"标记：六层全过且无降级层。
PAIRED_CLEAN = "PAIRED_CLEAN"

#: 绑定层（:class:`~cxrc.matching.identity.PairingReasonCode`）原因码的中文短标签。
#: 六层判据的码走 ``comparability.CODE_LABELS``，绑定层的码不在那张表里。
BIND_CODE_LABELS = {
    "VIEW_CONDITION_MISMATCH": "历史片模态/部位/体位与本次不一致（交叉体位不默认配对）",
    "AMBIGUOUS": "同一历史检查存在多个同条件序列，判歧义不挑一个凑数",
    "EMPI_MISSING": "本次或历史侧缺患者标识",
    "EMPI_MISMATCH": "两侧患者标识不一致",
    "ACCESSION_MISSING": "缺检查号",
    "STUDY_UID_MISSING": "缺检查 UID",
    "SAME_STUDY": "历史片与本次属同一次检查",
    "NO_NOW_CANDIDATE": "本次侧无候选序列",
    "NO_PRIOR_CANDIDATE": "历史侧无候选序列",
    "FOREIGN_SERIES_MIXED": "候选序列混入其他检查",
    "SAME_SERIES_UID": "历史片与本次为同一序列",
}

#: 批量样例的固定几何：2048×2048、0.15 mm 像素间距（对角跨度约 434 mm）。
_ROWS = 2048
_COLUMNS = 2048
_SPACING = (0.15, 0.15)
#: 合成 IPP 原点。两侧都取负值，让 ``relative_deviation`` 有非零分母。
_BASE_ORIGIN = (-100.0, -100.0, 0.0)
#: 几何越界样例的历史侧横移量（mm）：中心偏移 60 mm ≈ 相对偏差 0.138 > 容差 0.10。
_SHIFT_MM = 60.0
_WINDOW_CENTER = 1024.0
_WINDOW_WIDTH = 2048.0


def _uid(root: str, *parts: object) -> str:
    """构造占位 UID（非真实 DICOM UID 根，仅用于脱敏样例）。"""
    return ".".join(["1.2.826.0.1.3680043.9.9999", root, *(str(p) for p in parts)])


def _da(value: date) -> str:
    """DICOM DA（``YYYYMMDD``）。"""
    return value.strftime("%Y%m%d")


def _series(*, study_uid: str, series_uid: str, view: str, study_date: str) -> SeriesCandidate:
    return SeriesCandidate(
        study_instance_uid=study_uid,
        series_instance_uid=series_uid,
        modality="DX",
        body_part_examined="CHEST",
        view_position=view,
        study_date=study_date,
        instance_count=1,
    )


def _frame(*, study_date: str, view: str, origin: tuple[float, float, float]) -> FrameMeta:
    return FrameMeta(
        rows=_ROWS,
        columns=_COLUMNS,
        pixel_spacing=_SPACING,
        image_position_patient=origin,
        window_center=_WINDOW_CENTER,
        window_width=_WINDOW_WIDTH,
        study_date=study_date,
        view_position=view,
    )


@dataclass(frozen=True)
class PriorGroup:
    """一次历史检查召回：同一 ``study_instance_uid`` 下的若干序列。

    真实召回里"一次历史检查"就是这样一个组——组内多条同条件序列正是
    歧义判定的现场来源，所以分组粒度必须落在检查级而不是序列级。
    """

    study_instance_uid: str
    study_date: str
    series: tuple[SeriesCandidate, ...]
    origin: tuple[float, float, float] = _BASE_ORIGIN


@dataclass(frozen=True)
class ScaleCase:
    """一条待配对样例：本次复查侧 + 若干历史检查组。"""

    case_id: str
    group: str
    handle: EntityHandle
    prior_handle: EntityHandle
    accession_no: str
    now_study_uid: str
    now_series: SeriesCandidate
    now_frame: FrameMeta
    priors: tuple[PriorGroup, ...]

    @property
    def candidate_count(self) -> int:
        """历史候选序列总数（歧义组含同检查的多个序列）。"""
        return sum(len(g.series) for g in self.priors)


def build_batch(size: int = DEFAULT_BATCH_SIZE) -> tuple[ScaleCase, ...]:
    """构造 ``size`` 条脱敏合成样例，五类按比例铺开。

    比例（120/60/50/40/30 = 300）是按现场直觉定的：真实随访批次里
    大多数是正常可比片，脏数据集中在体位、间隔与几何三类，歧义最少见。

    构造**完全确定**（无随机数）：同一 ``size`` 永远得到同一批样例，
    这是"两次运行指纹一致"能成立的前提。
    """
    if size < len(CASE_GROUPS):
        raise ValueError(f"批量规模至少 {len(CASE_GROUPS)} 条，才能覆盖五类")

    # 按目标配比分配；余数补给 comparable（正常片最多）。
    weights = {"comparable": 0.40, "cross_view": 0.20, "interval_exceeded": 1 / 6, "geometry_out_of_tolerance": 2 / 15, "ambiguous_identity": 0.10}
    counts: dict[str, int] = {}
    assigned = 0
    for name in CASE_GROUPS[:-1]:
        n = int(size * weights[name])
        counts[name] = n
        assigned += n
    counts[CASE_GROUPS[-1]] = max(1, size - assigned)
    counts["comparable"] += size - sum(counts.values())

    cases: list[ScaleCase] = []
    for group in CASE_GROUPS:
        for ordinal in range(counts[group]):
            cases.append(_build_case(group, ordinal))
    return tuple(cases)


def _build_case(group: str, ordinal: int) -> ScaleCase:
    case_id = f"{group}-{ordinal:03d}"
    # 检查号与 EMPI 均为占位值，绝不进入报告与指纹。
    accession = f"<脱敏样例检查号-{case_id}>"
    handle = EntityHandle(empi=f"<脱敏EMPI-{case_id}>")
    prior_handle = EntityHandle(empi=handle.empi)

    now_study = _uid("study", "now", case_id)
    now_date = ANCHOR + timedelta(days=ordinal % 21)
    now_series = _series(
        study_uid=now_study,
        series_uid=_uid("series", "now", case_id),
        view="PA",
        study_date=_da(now_date),
    )
    now_frame = _frame(study_date=_da(now_date), view="PA", origin=_BASE_ORIGIN)

    if group == "comparable":
        # 1~3 次历史检查，全部六层全过；间隔 30/120/240 天（均在窗内）。
        offsets = (30, 120, 240)
        depth = 1 + (ordinal % 3)
        priors = tuple(
            _comparable_group(case_id, idx, now_date, offsets[idx])
            for idx in range(depth)
        )
    elif group == "cross_view":
        # 历史侧为 AP，本次为 PA —— 绑定层直接拒配，绝不放宽成弱匹配。
        study = _uid("study", "prior", case_id)
        priors = (
            PriorGroup(
                study_instance_uid=study,
                study_date=_da(now_date - timedelta(days=90)),
                series=(
                    _series(
                        study_uid=study,
                        series_uid=_uid("series", "prior", case_id),
                        view="AP",
                        study_date=_da(now_date - timedelta(days=90)),
                    ),
                ),
            ),
        )
    elif group == "interval_exceeded":
        # 间隔 366~800 天：第⑥层降级，仍出条目但标「间隔超窗」。
        days = 366 + (ordinal % 435)
        priors = (_comparable_group(case_id, 0, now_date, days),)
    elif group == "geometry_out_of_tolerance":
        # 历史侧画面横移 60 mm，中心相对偏差 ≈0.138 > 容差 0.10。
        study = _uid("study", "prior", case_id)
        study_date = _da(now_date - timedelta(days=90))
        priors = (
            PriorGroup(
                study_instance_uid=study,
                study_date=study_date,
                series=(
                    _series(
                        study_uid=study,
                        series_uid=_uid("series", "prior", case_id),
                        view="PA",
                        study_date=study_date,
                    ),
                ),
                origin=(_BASE_ORIGIN[0] + _SHIFT_MM, _BASE_ORIGIN[1], _BASE_ORIGIN[2]),
            ),
        )
    elif group == "ambiguous_identity":
        # 同一历史检查内两个同条件序列 —— 判歧义，不挑一个凑数。
        study = _uid("study", "prior", case_id)
        study_date = _da(now_date - timedelta(days=90))
        priors = (
            PriorGroup(
                study_instance_uid=study,
                study_date=study_date,
                series=(
                    _series(
                        study_uid=study,
                        series_uid=_uid("series", "prior", case_id, 1),
                        view="PA",
                        study_date=study_date,
                    ),
                    _series(
                        study_uid=study,
                        series_uid=_uid("series", "prior", case_id, 2),
                        view="PA",
                        study_date=study_date,
                    ),
                ),
            ),
        )
    else:  # pragma: no cover - CASE_GROUPS 已穷举
        raise ValueError(f"未知样例类别：{group}")

    return ScaleCase(
        case_id=case_id,
        group=group,
        handle=handle,
        prior_handle=prior_handle,
        accession_no=accession,
        now_study_uid=now_study,
        now_series=now_series,
        now_frame=now_frame,
        priors=priors,
    )


def _comparable_group(case_id: str, idx: int, now_date: date, days: int) -> PriorGroup:
    """一次完全可比的历史检查（几何与显示条件与本次一致）。"""
    study = _uid("study", "prior", case_id, idx)
    study_date = _da(now_date - timedelta(days=days))
    return PriorGroup(
        study_instance_uid=study,
        study_date=study_date,
        series=(
            _series(
                study_uid=study,
                series_uid=_uid("series", "prior", case_id, idx),
                view="PA",
                study_date=study_date,
            ),
        ),
    )


@dataclass(frozen=True)
class CandidateOutcome:
    """一个历史候选的归宿：被选中 / 可比但落选 / 被拒。"""

    role: str  # selected | outranked | rejected | bind_rejected
    series_instance_uid: str
    study_instance_uid: str
    code: str
    label: str
    detail: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "role": self.role,
            "series_instance_uid": self.series_instance_uid,
            "study_instance_uid": self.study_instance_uid,
            "code": self.code,
            "label": self.label,
        }


@dataclass(frozen=True)
class ItemOutcome:
    """一条样例跑完的结论（不含耗时以外的任何随机量）。"""

    case_id: str
    group: str
    candidate_count: int
    paired: bool
    reason_code: str
    decisive_code: str
    selected_series_uid: str
    candidates: tuple[CandidateOutcome, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "group": self.group,
            "candidate_count": self.candidate_count,
            "paired": self.paired,
            "reason_code": self.reason_code,
            "decisive_code": self.decisive_code,
            "selected_series_uid": self.selected_series_uid,
            "candidates": [c.as_dict() for c in self.candidates],
        }


def _decisive_code(outcome: SelectionOutcome) -> str:
    """条目的**决定性原因码**：选中则取第一个降级层码，六层全过记 ``PAIRED_CLEAN``。"""
    if outcome.selected is None:
        return NO_PRIOR
    for _, _, code, _ in outcome.selected.layer_verdicts:
        if code and code not in ("", NO_PRIOR) and _severity_of(code) is Severity.DEGRADE:
            return code
    return PAIRED_CLEAN


def _severity_of(code: str) -> Severity | None:
    from .comparability import ReasonCode

    try:
        return ReasonCode(code).severity
    except ValueError:
        return None


def _candidate_outcomes(outcome: SelectionOutcome) -> tuple[CandidateOutcome, ...]:
    rows: list[CandidateOutcome] = []
    if outcome.selected is not None:
        rows.append(
            CandidateOutcome(
                role="selected",
                series_instance_uid=outcome.selected.series_instance_uid,
                study_instance_uid=outcome.selected.study_instance_uid,
                code=_decisive_code(outcome),
                label=outcome.selected.status_label,
            )
        )
    for item in outcome.rejections:
        rows.append(
            CandidateOutcome(
                role="rejected" if item.hard_rejected else "outranked",
                series_instance_uid=item.series_instance_uid,
                study_instance_uid=item.study_instance_uid,
                code=item.code,
                label=item.label,
                detail=item.ranking_note,
            )
        )
    return tuple(rows)


def run_case(case: ScaleCase) -> ItemOutcome:
    """跑一条样例的**真实产品路径**：四键绑定 → 六层判据 → 确定性择优。"""
    now_candidates = [case.now_series]
    candidates: list[HistoricalCandidate] = []
    outcomes: list[CandidateOutcome] = []

    for group in case.priors:
        try:
            paired = bind_four_keys(
                case.handle,
                prior_handle=case.prior_handle,
                accession_no=case.accession_no,
                now_candidates=now_candidates,
                prior_candidates=list(group.series),
                now_study_uid=case.now_study_uid,
                prior_study_uid=group.study_instance_uid,
            )
        except PairingRejected as rejected:
            code = rejected.reason_code.value if rejected.reason_code else "PAIRING_REJECTED"
            outcomes.append(
                CandidateOutcome(
                    role="bind_rejected",
                    series_instance_uid=group.series[0].series_instance_uid if group.series else "",
                    study_instance_uid=group.study_instance_uid,
                    code=code,
                    label=rejected.reason,
                )
            )
            continue
        candidates.append(
            HistoricalCandidate(
                paired=paired,
                prior_frame=_frame(
                    study_date=group.study_date,
                    view=group.series[0].view_position,
                    origin=group.origin,
                ),
            )
        )

    selection = select_prior(
        handle=case.handle,
        prior_handle=case.prior_handle,
        accession_no=case.accession_no,
        now_frame=case.now_frame,
        candidates=candidates,
    )
    outcomes.extend(_candidate_outcomes(selection))

    return ItemOutcome(
        case_id=case.case_id,
        group=case.group,
        candidate_count=case.candidate_count,
        paired=selection.selected is not None,
        reason_code=selection.reason_code or "",
        decisive_code=_decisive_code(selection),
        selected_series_uid=selection.selected_series_uid or "",
        candidates=tuple(outcomes),
    )


@dataclass(frozen=True)
class ScaleReport:
    """批量跑批的统计结果 + 结果指纹。"""

    outcomes: tuple[ItemOutcome, ...]
    latency_ms: tuple[float, ...]
    fingerprint: str
    item_codes: dict[str, int] = field(default_factory=dict)
    candidate_codes: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return len(self.outcomes)

    @property
    def paired(self) -> int:
        return sum(1 for o in self.outcomes if o.paired)

    @property
    def pairing_rate(self) -> float:
        return self.paired / self.total if self.total else 0.0

    @property
    def p50_ms(self) -> float:
        return _percentile(self.latency_ms, 0.50)

    @property
    def p95_ms(self) -> float:
        return _percentile(self.latency_ms, 0.95)

    @property
    def max_ms(self) -> float:
        return max(self.latency_ms) if self.latency_ms else 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "total": self.total,
            "paired": self.paired,
            "pairing_rate": round(self.pairing_rate, 4),
            "item_codes": dict(self.item_codes),
            "candidate_codes": dict(self.candidate_codes),
            "latency_ms": {
                "p50": round(self.p50_ms, 3),
                "p95": round(self.p95_ms, 3),
                "max": round(self.max_ms, 3),
            },
            "fingerprint": self.fingerprint,
        }


def _percentile(values: tuple[float, ...], q: float) -> float:
    """分位数（最近秩法，样本量小也要稳定可复现）。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(1, min(len(ordered), math.ceil(q * len(ordered))))
    return ordered[index - 1]


def fingerprint(outcomes: tuple[ItemOutcome, ...]) -> str:
    """结果指纹：与耗时无关，只取决于结论，供两次运行比对复算性。"""
    payload = json.dumps(
        [o.as_dict() for o in outcomes],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run_batch(
    cases: tuple[ScaleCase, ...] | None = None,
    *,
    size: int = DEFAULT_BATCH_SIZE,
) -> ScaleReport:
    """跑全量配对，统计配对率 / 原因码分布 / 单条耗时，并给结果指纹。"""
    batch = cases if cases is not None else build_batch(size)
    outcomes: list[ItemOutcome] = []
    latencies: list[float] = []
    for case in batch:
        started = time.perf_counter()
        outcomes.append(run_case(case))
        latencies.append((time.perf_counter() - started) * 1000.0)

    item_codes = Counter(o.decisive_code for o in outcomes)
    candidate_codes = Counter(c.code for o in outcomes for c in o.candidates if c.role != "selected")
    return ScaleReport(
        outcomes=tuple(outcomes),
        latency_ms=tuple(latencies),
        fingerprint=fingerprint(tuple(outcomes)),
        item_codes=dict(sorted(item_codes.items())),
        candidate_codes=dict(sorted(candidate_codes.items())),
    )


def render_markdown(report: ScaleReport) -> str:
    """渲染成 Markdown 报告，供 README「验收与自检」直接引用。"""
    lines = [
        "# M1 真实规模批量配对报告（300 条序列）",
        "",
        "全部样例为**合成脱敏数据**，UID、日期、检查号均为构造值，不对应任何真实患者或设备；",
        "患者标识只在内存中的 `EntityHandle` 内参与四键绑定，不进本报告、不进结果指纹。",
        "",
        "## 总览",
        "",
        "| 指标 | 数值 |",
        "| --- | --- |",
        f"| 样例条数 | {report.total} |",
        f"| 历史候选序列数 | {sum(o.candidate_count for o in report.outcomes)} |",
        f"| 配对成功条数 | {report.paired} |",
        f"| 配对率 | {report.pairing_rate:.2%} |",
        f"| 单条配对耗时 P50 | {report.p50_ms:.2f} ms |",
        f"| 单条配对耗时 P95 | {report.p95_ms:.2f} ms |",
        f"| 单条配对耗时 最大 | {report.max_ms:.2f} ms |",
        f"| 结果指纹（sha256） | `{report.fingerprint}` |",
        "",
        "## 条目级原因码分布",
        "",
        "| 决定性原因码 | 条数 | 含义 |",
        "| --- | --- | --- |",
    ]
    for code, count in report.item_codes.items():
        lines.append(f"| `{code}` | {count} | {_code_label(code)} |")

    lines += [
        "",
        "## 候选级原因码分布（未入选的历史候选）",
        "",
        "| 原因码 | 候选数 | 含义 |",
        "| --- | --- | --- |",
    ]
    for code, count in report.candidate_codes.items():
        lines.append(f"| `{code}` | {count} | {_code_label(code)} |")

    lines += [
        "",
        "## 复算性",
        "",
        "同一批样例连跑两次，两次结果指纹必须逐字相同——",
        "对比结论不可复现，医师就无法追问「为什么是这一张」。",
        "",
        f"- 第一次指纹：`{report.fingerprint}`",
        "- 验收：见 `tests/test_pairing_scale.py::test_两次运行结果指纹一致`",
        "",
    ]
    return "\n".join(lines)


def _code_label(code: str) -> str:
    if code == PAIRED_CLEAN:
        return "六层全过，按择优键选中"
    if code == NO_PRIOR:
        return "无历史可比片"
    if code == OUTRANKED:
        return f"{OUTRANKED_LABEL}（可比但择优键落后）"
    if code in BIND_CODE_LABELS:
        return BIND_CODE_LABELS[code]
    return CODE_LABELS.get(_reason_code(code), code)


def _reason_code(code: str):
    from .comparability import ReasonCode

    try:
        return ReasonCode(code)
    except ValueError:
        return code


__all__ = [
    "ANCHOR",
    "BIND_CODE_LABELS",
    "CASE_GROUPS",
    "DEFAULT_BATCH_SIZE",
    "PAIRED_CLEAN",
    "CandidateOutcome",
    "ItemOutcome",
    "PriorGroup",
    "ScaleCase",
    "ScaleReport",
    "build_batch",
    "fingerprint",
    "render_markdown",
    "run_batch",
    "run_case",
]
