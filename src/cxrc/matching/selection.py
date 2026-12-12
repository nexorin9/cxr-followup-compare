"""M1 候选序列择优配对：多候选的确定性择优与落选记账（主路径第二步之后）。

一次召回常带回**多个**历史序列候选：同一患者上一次胸片的几何不同版本、
不同期别的重复检查、PACS 返回顺序还可能随手变化。若"取第一个"或"取最清晰"，
同一次请求在不同时间会得到不同的历史片——对比结论不可复现，医师也无法
追问"为什么是这一次"。

本模块只做**确定性择优**，不猜、不放宽：

1. 每个候选都跑完整六层判据（复用 :mod:`comparability`，不重复实现判据）；
2. 只有**无 REJECT**（即 :attr:`ComparabilityResult.paired`）的候选进入择优；
3. 择优键严格按 **可比层数 → 时间更近 → 几何偏差更小**，逐级比较，全部相等
   时按 ``SeriesInstanceUID`` 字典序兜底，保证同输入同输出；
4. 落选的候选**逐条记账**（层名 + 原因码 + 中文短标签），供界面回答
   "为什么选了另一次"——这是放射科敢用它的前提；
5. **无任何可比候选时返回 ``NO_PRIOR``**，条目标「无历史可比片」，
   绝不退而配错（错配出的"变化"会被当成真实结论写进报告）。

脱敏纪律：本模块不引入任何患者标识，历史侧实体只以
:class:`~cxrc.matching.identity.EntityHandle` 在内存中参与比对。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ..dicomweb.qido import parse_study_date
from .comparability import (
    CODE_LABELS,
    ComparabilityInput,
    ComparabilityReport,
    FrameMeta,
    ReasonCode,
    Severity,
    evaluate,
)
from .identity import EntityHandle, PairedSeries

#: 无任何可比候选时的机器可读结果码（稳定枚举，界面与审计都按它筛选）。
NO_PRIOR = "NO_PRIOR"

#: 无任何可比候选时条目标题。**不是**空串——留空会被界面渲染成"加载中"。
NO_PRIOR_LABEL = "无历史可比片"

#: 择优键的三个名字，落选时用来解释"差在哪一档"。
RANK_KEYS = ("可比层数", "时间更近", "几何偏差更小")


@dataclass(frozen=True)
class HistoricalCandidate:
    """一个待评的历史候选：配对结果 + 历史侧帧元数据。

    本次复查侧（``now``）对所有候选是同一条，故由 :func:`select_prior` 统一传入。
    """

    paired: PairedSeries
    prior_frame: FrameMeta


@dataclass(frozen=True)
class CandidateScore:
    """单个候选的评估结果：各层度量值 + 择优键。"""

    series_instance_uid: str
    study_instance_uid: str
    study_date: str
    view_position: str
    #: 六层中判定为通过（或降级但仍出条目）的层数
    passed_layers: int
    #: 距本次复查的天数；日期缺失为 ``None``（不按 0 天算，宁可排后）
    interval_days: int | None
    #: 四项几何偏差中的最大值；缺几何为 ``inf``
    geometry_worst: float
    report: ComparabilityReport

    @property
    def geometry_field(self) -> str:
        return self.report.geometry.field

    @property
    def layer_verdicts(self) -> tuple[tuple[str, bool, str, str], ...]:
        """``(层名, 是否通过, 原因码值, 中文标签)``，界面直接渲染。"""
        rows: list[tuple[str, bool, str, str]] = []
        for verdict in self.report.result.verdicts:
            if verdict.code is None:
                rows.append((verdict.layer, verdict.passed, "", "未判定" if not verdict.passed else "通过"))
            else:
                rows.append(
                    (
                        verdict.layer,
                        verdict.passed,
                        verdict.code.value,
                        CODE_LABELS.get(verdict.code, verdict.code.value),
                    )
                )
        return tuple(rows)

    @property
    def status_label(self) -> str:
        return self.report.status_label

    @property
    def sort_key(self) -> tuple[int, float, float, str]:
        """择优键：可比层数多 → 时间更近 → 几何偏差更小 → UID 兜底。

        ``-passed_layers`` 让层数多的排前；``-interval_days`` 让间隔小的
        （历史片更近）排前，日期缺失用 ``inf`` 顶到末位；``geometry_worst``
        越小越靠前。
        """
        interval = self.interval_days if self.interval_days is not None else 10**9
        return (-self.passed_layers, float(interval), self.geometry_worst, self.series_instance_uid)

    def as_dict(self) -> dict[str, object]:
        return {
            "series_instance_uid": self.series_instance_uid,
            "study_instance_uid": self.study_instance_uid,
            "study_date": self.study_date,
            "view_position": self.view_position,
            "passed_layers": self.passed_layers,
            "interval_days": self.interval_days,
            "geometry_worst": None if self.geometry_worst == float("inf") else round(self.geometry_worst, 6),
            "geometry_field": self.geometry_field,
            "status_label": self.status_label,
            "layers": [
                {"layer": layer, "passed": passed, "code": code, "label": label}
                for layer, passed, code, label in self.layer_verdicts
            ],
        }


@dataclass(frozen=True)
class CandidateRejection:
    """落选候选的记账：卡在哪一层、什么原因码、界面怎么显示。"""

    series_instance_uid: str
    study_instance_uid: str
    study_date: str
    view_position: str
    #: 卡住/决定落选的层名（六层之一）
    layer: str
    #: 原因码值：REJECT/DEGRADE 用细粒度 :class:`ReasonCode`，
    #: 六层全过只是排序靠后的用 ``OUTRANKED``
    code: str
    #: 中文短标签，界面直接显示
    label: str
    detail: str = ""
    #: 落选相对被选中候选的差距键（如「可比层数 6 < 5」），可为空
    ranking_note: str = ""
    #: 是否因不可比被拒（区别于"可比但降级/排序靠后"）
    hard_rejected: bool = False

    @property
    def rejected(self) -> bool:
        """True = 因不可比被拒（不该拿来做前后片）。"""
        return self.hard_rejected

    def as_dict(self) -> dict[str, object]:
        return {
            "series_instance_uid": self.series_instance_uid,
            "study_instance_uid": self.study_instance_uid,
            "study_date": self.study_date,
            "view_position": self.view_position,
            "layer": self.layer,
            "code": self.code,
            "label": self.label,
            "detail": self.detail,
            "ranking_note": self.ranking_note,
        }


#: 可比但排序落后于被选中者的落选码。
OUTRANKED = "OUTRANKED"
OUTRANKED_LABEL = "排序落选"


@dataclass(frozen=True)
class SelectionOutcome:
    """择优结论。

    ``selected`` 为 ``None`` 时，``reason_code`` 恒为 ``NO_PRIOR``，
    ``reason_label`` 恒为「无历史可比片」，``status_label`` 给出条目标题。
    """

    selected: CandidateScore | None
    #: 进入择优（无 REJECT）的候选，已按择优键排好序
    ranked: tuple[CandidateScore, ...] = ()
    #: 未进入择优的候选 + 可比但落选的候选，按择优键排好序
    rejections: tuple[CandidateRejection, ...] = ()
    reason_code: str | None = None
    reason_label: str = ""

    @property
    def no_prior(self) -> bool:
        return self.selected is None

    @property
    def selected_series_uid(self) -> str | None:
        return self.selected.series_instance_uid if self.selected else None

    @property
    def selected_study_uid(self) -> str | None:
        return self.selected.study_instance_uid if self.selected else None

    @property
    def status_label(self) -> str:
        """条目标题。无历史可比片时是「无历史可比片」，不是空串。"""
        if self.selected is None:
            return NO_PRIOR_LABEL
        return self.selected.status_label

    def rejection_for(self, series_instance_uid: str) -> CandidateRejection | None:
        """按序列 UID 取落选原因，供界面「为什么选了另一次」逐条展开。"""
        for item in self.rejections:
            if item.series_instance_uid == series_instance_uid:
                return item
        return None

    def as_dict(self) -> dict[str, object]:
        return {
            "selected_series_uid": self.selected_series_uid,
            "selected_study_uid": self.selected_study_uid,
            "reason_code": self.reason_code,
            "reason_label": self.reason_label,
            "status_label": self.status_label,
            "ranked": [item.as_dict() for item in self.ranked],
            "rejections": [item.as_dict() for item in self.rejections],
        }


def _interval_days(prior: FrameMeta, now: FrameMeta) -> int | None:
    prior_date = parse_study_date(prior.study_date)
    now_date = parse_study_date(now.study_date)
    if prior_date is None or now_date is None:
        return None
    return abs((now_date - prior_date).days)


def _passed_layers(report: ComparabilityReport) -> int:
    """**连续无异常**的层数：从①层起逐层判，遇到第一个降级或拒配即停。

    为什么不按"通过的层数"计：降级层仍出条目，若把它算作通过，一个
    几何越界、时间超窗的候选会和六层全过的候选同分，择优键第一档就废了。
    连续计数让"卡得越靠前越不值钱"这件事直接体现在名次上。
    """
    total = 0
    for verdict in report.result.verdicts:
        if not verdict.passed:
            break
        total += 1
    return total


def _first_reject(report: ComparabilityReport) -> tuple[str, ReasonCode, str] | None:
    """取**第一个** REJECT 层（①②③ 层按顺序判，拒配后其余层未判定）。"""
    for verdict in report.result.verdicts:
        if verdict.code is not None and verdict.code.severity is Severity.REJECT:
            return verdict.layer, verdict.code, verdict.detail
    return None


def _first_degrade(report: ComparabilityReport) -> tuple[str, ReasonCode, str] | None:
    """取**第一个** DEGRADE 层（可比但有瑕疵，用于落选原因）。"""
    for verdict in report.result.verdicts:
        if verdict.code is not None and verdict.code.severity is Severity.DEGRADE:
            return verdict.layer, verdict.code, verdict.detail
    return None


def evaluate_candidate(
    *,
    handle: EntityHandle,
    prior_handle: EntityHandle,
    accession_no: str,
    candidate: HistoricalCandidate,
    now_frame: FrameMeta,
    geometry_tolerance: float = 0.10,
    max_interval_days: int = 365,
) -> CandidateScore:
    """对**单个**候选跑完六层，返回各层度量值与择优键。"""
    report = evaluate(
        ComparabilityInput(
            handle=handle,
            prior_handle=prior_handle,
            accession_no=accession_no,
            paired=candidate.paired,
            prior_frame=candidate.prior_frame,
            now_frame=now_frame,
            geometry_tolerance=geometry_tolerance,
            max_interval_days=max_interval_days,
        )
    )
    prior = candidate.paired.prior
    return CandidateScore(
        series_instance_uid=prior.series_instance_uid,
        study_instance_uid=prior.study_instance_uid,
        study_date=prior.study_date,
        view_position=prior.view_position,
        passed_layers=_passed_layers(report),
        interval_days=_interval_days(candidate.prior_frame, now_frame),
        geometry_worst=report.geometry.worst,
        report=report,
    )


def _rejection_from(score: CandidateScore, detail: str) -> CandidateRejection:
    """因不可比被拒的候选：层名 + 细粒度原因码 + 中文标签。"""
    reject = _first_reject(score.report)
    if reject is None:  # 理论上不会走到：只有 paired 的候选才生成落选记录
        return CandidateRejection(
            series_instance_uid=score.series_instance_uid,
            study_instance_uid=score.study_instance_uid,
            study_date=score.study_date,
            view_position=score.view_position,
            layer="择优",
            code=OUTRANKED,
            label=OUTRANKED_LABEL,
            detail=detail,
        )
    layer, code, verdict_detail = reject
    return CandidateRejection(
        series_instance_uid=score.series_instance_uid,
        study_instance_uid=score.study_instance_uid,
        study_date=score.study_date,
        view_position=score.view_position,
        layer=layer,
        code=code.value,
        label=CODE_LABELS.get(code, code.value),
        detail=verdict_detail,
        hard_rejected=True,
    )


def _outranked_from(loser: CandidateScore, note: str) -> CandidateRejection:
    """可比但没被选中的候选。

    原因码优先给**第一个降级层**（``INTERVAL_EXCEEDED`` / ``GEOMETRY_OUT_OF_TOLERANCE``
    等）而不是笼统的"排序落选"——界面问的是"为什么选了另一次"，
    答案应该是"那一次间隔超窗"，而不是"排序规则把它排后面了"。
    """
    degrade = _first_degrade(loser.report)
    if degrade is None:
        return CandidateRejection(
            series_instance_uid=loser.series_instance_uid,
            study_instance_uid=loser.study_instance_uid,
            study_date=loser.study_date,
            view_position=loser.view_position,
            layer="择优",
            code=OUTRANKED,
            label=OUTRANKED_LABEL,
            detail=loser.status_label,
            ranking_note=note,
            hard_rejected=False,
        )
    layer, code, verdict_detail = degrade
    return CandidateRejection(
        series_instance_uid=loser.series_instance_uid,
        study_instance_uid=loser.study_instance_uid,
        study_date=loser.study_date,
        view_position=loser.view_position,
        layer=layer,
        code=code.value,
        label=CODE_LABELS.get(code, code.value),
        detail=verdict_detail,
        ranking_note=note,
        hard_rejected=False,
    )


def _ranking_note(loser: CandidateScore, winner: CandidateScore) -> str:
    """说明落选卡在择优键的哪一档——界面「为什么选了另一次」的正文。"""
    if loser.passed_layers != winner.passed_layers:
        return f"可比层数 {loser.passed_layers} < {winner.passed_layers}"
    loser_interval = loser.interval_days if loser.interval_days is not None else None
    winner_interval = winner.interval_days if winner.interval_days is not None else None
    if loser_interval != winner_interval:
        return f"时间更近 {winner_interval} 天 < {loser_interval if loser_interval is not None else '缺日期'}"
    if loser.geometry_worst != winner.geometry_worst:
        return f"几何偏差 {loser.geometry_worst:.4f} > {winner.geometry_worst:.4f}（{loser.geometry_field}）"
    return "择优键全同，按 SeriesInstanceUID 字典序兜底"


def select_prior(
    *,
    handle: EntityHandle,
    prior_handle: EntityHandle,
    accession_no: str,
    now_frame: FrameMeta,
    candidates: Iterable[HistoricalCandidate],
    geometry_tolerance: float = 0.10,
    max_interval_days: int = 365,
) -> SelectionOutcome:
    """对召回的多个候选跑六层判据并确定性择优。

    返回值三种情形：

    * **有可比候选**：``selected`` 为择优第一名，其余候选在 ``rejections``
      里逐条带落选原因（不可比的带层名+原因码，可比但排序落后的带
      ``OUTRANKED`` 与差距说明）；
    * **候选存在但全部不可比**：``selected=None``、``reason_code=NO_PRIOR``、
      ``status_label`` 为「无历史可比片」；
    * **没有候选**：同上（空列表也是 NO_PRIOR，不是空条目）。

    **不抛异常**：不可比是业务结论，界面要显示"卡在第几层、为什么"。
    """
    scored: list[CandidateScore] = []
    hard_rejections: list[CandidateRejection] = []

    for candidate in candidates:
        score = evaluate_candidate(
            handle=handle,
            prior_handle=prior_handle,
            accession_no=accession_no,
            candidate=candidate,
            now_frame=now_frame,
            geometry_tolerance=geometry_tolerance,
            max_interval_days=max_interval_days,
        )
        if score.report.paired:
            scored.append(score)
        else:
            hard_rejections.append(_rejection_from(score, score.status_label))

    # 择优：层数多 → 时间更近 → 几何偏差更小 → UID 兜底（键内已含负号）
    scored.sort(key=lambda item: item.sort_key)

    if not scored:
        return SelectionOutcome(
            selected=None,
            ranked=(),
            rejections=tuple(hard_rejections),
            reason_code=NO_PRIOR,
            reason_label=NO_PRIOR_LABEL,
        )

    winner = scored[0]
    outranked: list[CandidateRejection] = []
    for loser in scored[1:]:
        outranked.append(_outranked_from(loser, _ranking_note(loser, winner)))

    # 界面按"先说不可比的、再说排序靠后的"读，两组各自保持择优键顺序
    return SelectionOutcome(
        selected=winner,
        ranked=tuple(scored),
        rejections=tuple(hard_rejections) + tuple(outranked),
        reason_code=None,
        reason_label="",
    )


__all__ = [
    "NO_PRIOR",
    "NO_PRIOR_LABEL",
    "OUTRANKED",
    "OUTRANKED_LABEL",
    "RANK_KEYS",
    "CandidateRejection",
    "CandidateScore",
    "HistoricalCandidate",
    "SelectionOutcome",
    "evaluate_candidate",
    "select_prior",
]