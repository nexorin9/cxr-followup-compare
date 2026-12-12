"""M1 多候选序列择优配对（task 15）。

按 task.json 的四条 step 落用例：

1. 每个候选都算出各层度量值与通过层数；
2. 择优键严格「可比层数 → 时间更近 → 几何偏差更小」，并逐条记账落选原因
   （界面要回答"为什么选了另一次"）；
3. 无任何可比候选时返回 ``NO_PRIOR``、条目标「无历史可比片」，**不退而配错**；
4. **三候选用例**：1 个交叉体位、1 个超窗、1 个完全可比 → 选中唯一完全可比序列，
   另两个候选的落选原因分别是 ``CROSS_VIEWPOSITION`` 与 ``INTERVAL_EXCEEDED``。

样例标识一律用占位/类目（``<示例检查号>``、``1.2.3.*`` 伪造 UID、脱敏日期），
不引入任何真实患者标识。
"""

from __future__ import annotations

import pytest

from cxrc.dicomweb.qido import SeriesCandidate
from cxrc.matching.comparability import DEGRADED_LABEL, FrameMeta, ReasonCode
from cxrc.matching.identity import EntityHandle, PairedSeries
from cxrc.matching.selection import (
    NO_PRIOR,
    NO_PRIOR_LABEL,
    OUTRANKED,
    CandidateRejection,
    HistoricalCandidate,
    evaluate_candidate,
    select_prior,
)

NOW_STUDY = "1.2.840.113619.2.55.3.100.20260301"
NOW_DATE = "20260301"
ACCESSION = "<示例检查号>"


def _series(
    *,
    series_uid: str,
    study_uid: str = "1.2.840.113619.2.55.3.100.20250901",
    view_position: str = "PA",
    modality: str = "DX",
    body_part: str = "CHEST",
    study_date: str = "20250901",
) -> SeriesCandidate:
    return SeriesCandidate(
        study_instance_uid=study_uid,
        series_instance_uid=series_uid,
        modality=modality,
        body_part_examined=body_part,
        view_position=view_position,
        study_date=study_date,
        instance_count=1,
    )


def _paired(*, prior: SeriesCandidate, now: SeriesCandidate | None = None) -> PairedSeries:
    return PairedSeries(
        accession_no=ACCESSION,
        now=now
        or _series(
            series_uid="1.2.3.now",
            study_uid=NOW_STUDY,
            view_position="PA",
            study_date=NOW_DATE,
        ),
        prior=prior,
        now_sop_instance_uid="1.2.3.now.sop",
        prior_sop_instance_uid=f"{prior.series_instance_uid}.sop",
    )


def _frame(
    *,
    rows: int = 2048,
    columns: int = 2048,
    spacing: tuple[float, float] = (0.15, 0.15),
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    window_center: float | None = 1024.0,
    window_width: float | None = 2048.0,
    study_date: str = "20250901",
) -> FrameMeta:
    return FrameMeta(
        rows=rows,
        columns=columns,
        pixel_spacing=spacing,
        image_position_patient=origin,
        window_center=window_center,
        window_width=window_width,
        study_date=study_date,
    )


NOW_FRAME = _frame(study_date=NOW_DATE)
HANDLE = EntityHandle(empi="<脱敏EMPI样例>")


def _candidate(
    *,
    series_uid: str,
    prior_view: str = "PA",
    prior_date: str = "20250901",
    rows: int = 2048,
    columns: int = 2048,
    study_uid: str = "1.2.840.113619.2.55.3.100.20250901",
) -> HistoricalCandidate:
    return HistoricalCandidate(
        paired=_paired(
            prior=_series(
                series_uid=series_uid,
                study_uid=study_uid,
                view_position=prior_view,
                study_date=prior_date,
            )
        ),
        prior_frame=_frame(rows=rows, columns=columns, study_date=prior_date),
    )


def _select(candidates, **kwargs):
    return select_prior(
        handle=HANDLE,
        prior_handle=HANDLE,
        accession_no=ACCESSION,
        now_frame=NOW_FRAME,
        candidates=candidates,
        **kwargs,
    )


def _codes(outcome) -> dict[str, str]:
    return {item.series_instance_uid: item.code for item in outcome.rejections}


# ---------------------------------------------------------------------------
# step 4：三候选用例（本任务的验收主线）
# ---------------------------------------------------------------------------


def test_three_candidates_pick_the_only_fully_comparable_series():
    """1 个交叉体位 + 1 个超窗 + 1 个完全可比 → 选中唯一完全可比序列。"""
    outcome = _select(
        [
            _candidate(series_uid="1.2.3.cross", prior_view="AP", prior_date="20250901"),
            _candidate(series_uid="1.2.3.stale", prior_view="PA", prior_date="20200101"),
            _candidate(series_uid="1.2.3.ok", prior_view="PA", prior_date="20250901"),
        ]
    )

    assert outcome.no_prior is False
    assert outcome.reason_code is None
    assert outcome.selected_series_uid == "1.2.3.ok"
    assert outcome.status_label == "可比"

    # 另两个候选的落选原因分别是体位交叉与间隔超限
    assert _codes(outcome) == {
        "1.2.3.cross": ReasonCode.CROSS_VIEWPOSITION.value,
        "1.2.3.stale": ReasonCode.INTERVAL_EXCEEDED.value,
    }

    cross = outcome.rejection_for("1.2.3.cross")
    assert cross is not None
    assert cross.layer == "体位"
    assert cross.rejected is True
    assert "AP" in cross.detail and "PA" in cross.detail

    stale = outcome.rejection_for("1.2.3.stale")
    assert stale is not None
    assert stale.layer == "时间窗"
    # 超窗是降级不是拒配：该候选仍出条目，只是拿不到「完全可比」的名次
    assert stale.rejected is False
    assert "间隔" in stale.detail
    assert stale.ranking_note == "可比层数 5 < 6"


def test_degraded_candidate_still_produces_item_and_loses_by_geometry():
    """降级候选仍出条目（标「不可比-已降级」），几何偏差更小者胜出。"""
    tight = _select(
        [
            _candidate(series_uid="1.2.3.big", rows=1800, columns=1800),
            _candidate(series_uid="1.2.3.near", rows=2040, columns=2040),
        ],
        geometry_tolerance=0.0005,  # 两者都越界 → 都在④层降级，才由几何偏差分档
    )
    assert tight.selected_series_uid == "1.2.3.near"
    assert tight.status_label == DEGRADED_LABEL
    # 被选中的候选本身也是降级条目，不是拒配
    assert tight.selected.passed_layers == 3
    assert tight.selected.report.paired is True

    ranking = tight.rejection_for("1.2.3.big")
    assert ranking is not None
    # 落选原因给具体的降级码而不是笼统的 OUTRANKED，界面才答得出「为什么选了另一次」
    assert ranking.code == ReasonCode.GEOMETRY_OUT_OF_TOLERANCE.value
    assert ranking.layer == "几何容差"
    assert ranking.rejected is False
    assert "几何偏差" in ranking.ranking_note


# ---------------------------------------------------------------------------
# step 1：逐候选的各层度量值
# ---------------------------------------------------------------------------


def test_candidate_metrics_expose_layers_passed_count_and_deviation():
    """每个候选都要能回答"过了几层、几何偏多少、隔多少天"。"""
    candidate = _candidate(series_uid="1.2.3.ok", rows=2040, columns=2040)
    score = evaluate_candidate(
        handle=HANDLE,
        prior_handle=HANDLE,
        accession_no=ACCESSION,
        candidate=candidate,
        now_frame=NOW_FRAME,
    )

    assert score.series_instance_uid == "1.2.3.ok"
    assert score.passed_layers == 6  # 六层全过（几何偏差在容差内）
    assert score.interval_days == 181  # 2025-09-01 → 2026-03-01，在 365 天窗内
    assert score.geometry_worst == pytest.approx((2048 - 2040) / 2048)
    assert score.geometry_field in {"rows", "columns", "spacing", "origin"}
    assert [row[0] for row in score.layer_verdicts] == [
        "身份",
        "模态与部位",
        "体位",
        "几何容差",
        "显示条件",
        "时间窗",
    ]
    assert all(row[1] for row in score.layer_verdicts)


def test_identity_rejection_short_circuits_later_layers_but_keeps_six_rows():
    """跨患者候选在①层即拒，但六层结论仍齐全（界面不能出现空洞行）。"""
    score = evaluate_candidate(
        handle=HANDLE,
        prior_handle=EntityHandle(empi="<另一个脱敏EMPI样例>"),
        accession_no=ACCESSION,
        candidate=_candidate(series_uid="1.2.3.other"),
        now_frame=NOW_FRAME,
    )
    assert score.report.paired is False
    assert score.status_label == "不可比-已拒配"
    assert score.passed_layers == 0
    assert [row[0] for row in score.layer_verdicts] == [
        "身份",
        "模态与部位",
        "体位",
        "几何容差",
        "显示条件",
        "时间窗",
    ]
    assert score.layer_verdicts[0][2] == ReasonCode.IDENTITY_MISMATCH.value
    # 上游拒配后三层标"未判定"，而不是留空
    assert [row[3] for row in score.layer_verdicts[3:]] == ["未判定", "未判定", "未判定"]


def test_cross_empi_rejection_is_recorded() -> None:
    outcome = select_prior(
        handle=HANDLE,
        prior_handle=EntityHandle(empi="<另一个脱敏EMPI样例>"),
        accession_no=ACCESSION,
        now_frame=NOW_FRAME,
        candidates=[_candidate(series_uid="1.2.3.other")],
    )
    assert outcome.no_prior is True
    assert outcome.reason_code == NO_PRIOR
    rejection = outcome.rejections[0]
    assert isinstance(rejection, CandidateRejection)
    assert rejection.layer == "身份"
    assert rejection.code == ReasonCode.IDENTITY_MISMATCH.value
    assert rejection.rejected is True


# ---------------------------------------------------------------------------
# step 2：确定性择优 + 落选记账
# ---------------------------------------------------------------------------


def test_more_passed_layers_wins_over_more_recent_date():
    """层数优先于时间：A 几何降级（3 层）虽更近，也压不过 B 的 6 层。"""
    outcome = _select(
        [
            _candidate(series_uid="1.2.3.recent_degraded", prior_date="20260101", rows=1800, columns=1800),
            _candidate(series_uid="1.2.3.clean", prior_date="20250601"),
        ]
    )
    assert outcome.selected_series_uid == "1.2.3.clean"
    loser = outcome.rejection_for("1.2.3.recent_degraded")
    assert loser is not None
    assert loser.code == ReasonCode.GEOMETRY_OUT_OF_TOLERANCE.value
    assert loser.rejected is False  # 它仍是可用条目，只是排序落后
    assert "可比层数" in loser.ranking_note


def test_closer_in_time_wins_when_layers_tie():
    """层数相同则取时间更近的历史片。"""
    outcome = _select(
        [
            _candidate(series_uid="1.2.3.old", prior_date="20250501"),
            _candidate(series_uid="1.2.3.new", prior_date="20251201"),
        ]
    )
    assert outcome.selected_series_uid == "1.2.3.new"
    loser = outcome.rejection_for("1.2.3.old")
    assert loser is not None
    assert "时间更近" in loser.ranking_note


def test_selection_is_deterministic_regardless_of_input_order():
    """同输入同输出：PACS 返回顺序变化不影响择优结果。"""
    a = _candidate(series_uid="1.2.3.cross", prior_view="AP")
    b = _candidate(series_uid="1.2.3.stale", prior_date="20200101")
    c = _candidate(series_uid="1.2.3.ok")

    first = _select([a, b, c])
    second = _select([c, a, b])
    assert first.selected_series_uid == second.selected_series_uid == "1.2.3.ok"
    assert _codes(first) == _codes(second)
    assert first.as_dict() == second.as_dict()


def test_uid_lexicographic_tiebreak_is_reproducible():
    """择优键全同时按 SeriesInstanceUID 字典序兜底，且两次一致。"""
    d = _candidate(series_uid="1.2.3.dup", study_uid="1.2.840.113619.2.55.3.100.20250101")
    e = _candidate(series_uid="1.2.3.dup.b", study_uid="1.2.840.113619.2.55.3.100.20250101")
    outcome = _select([e, d])
    assert outcome.selected_series_uid == "1.2.3.dup"
    loser = outcome.rejection_for("1.2.3.dup.b")
    assert loser is not None
    assert "SeriesInstanceUID" in loser.ranking_note
    # 六层全过、只是字典序靠后 → 这时才用笼统的 OUTRANKED
    assert loser.code == OUTRANKED
    assert loser.rejected is False
    assert _select([d, e]).selected_series_uid == "1.2.3.dup"


def test_rejections_expose_labels_for_ui():
    """落选原因要带中文短标签，界面直接显示「为什么选了另一次」。"""
    outcome = _select(
        [
            _candidate(series_uid="1.2.3.cross", prior_view="AP"),
            _candidate(series_uid="1.2.3.stale", prior_date="20200101"),
            _candidate(series_uid="1.2.3.ok"),
        ]
    )
    assert outcome.rejection_for("1.2.3.cross").label != ""
    assert outcome.rejection_for("1.2.3.stale").label != ""
    payload = outcome.as_dict()
    assert payload["selected_series_uid"] == "1.2.3.ok"
    assert {row["code"] for row in payload["rejections"]} == {
        ReasonCode.CROSS_VIEWPOSITION.value,
        ReasonCode.INTERVAL_EXCEEDED.value,
    }


# ---------------------------------------------------------------------------
# step 3：NO_PRIOR —— 没有可比候选就明说，不留空、不配错
# ---------------------------------------------------------------------------


def test_no_comparable_candidate_returns_no_prior_with_label():
    """全部候选不可比 → NO_PRIOR，条目标「无历史可比片」而非留空。"""
    outcome = _select(
        [
            _candidate(series_uid="1.2.3.cross", prior_view="AP"),
            _candidate(series_uid="1.2.3.lateral", prior_view="LAT"),
            _candidate(series_uid="1.2.3.cross2", prior_view="AP"),
        ]
    )
    assert outcome.selected is None
    assert outcome.selected_series_uid is None
    assert outcome.no_prior is True
    assert outcome.reason_code == NO_PRIOR
    assert outcome.reason_label == NO_PRIOR_LABEL == "无历史可比片"
    assert outcome.status_label == "无历史可比片"  # 不是空串
    assert outcome.ranked == ()
    assert outcome.rejections and all(item.rejected for item in outcome.rejections)


def test_empty_candidate_list_is_no_prior_not_blank_entry():
    """候选为空同样走 NO_PRIOR，绝不返回一个空条目。"""
    outcome = _select([])
    assert outcome.no_prior is True
    assert outcome.reason_code == NO_PRIOR
    assert outcome.status_label == NO_PRIOR_LABEL
    assert outcome.rejections == ()


def test_cross_patient_candidates_all_rejected_returns_no_prior():
    """跨患者的候选一个都不能配 → NO_PRIOR，不因为"最近"就放行。"""
    outcome = select_prior(
        handle=HANDLE,
        prior_handle=EntityHandle(empi="<另一个脱敏EMPI样例>"),
        accession_no=ACCESSION,
        now_frame=NOW_FRAME,
        candidates=[
            _candidate(series_uid="1.2.3.a", prior_date="20260101"),
            _candidate(series_uid="1.2.3.b", prior_date="20251201"),
        ],
    )
    assert outcome.no_prior is True
    assert outcome.reason_code == NO_PRIOR
    assert {item.code for item in outcome.rejections} == {ReasonCode.IDENTITY_MISMATCH.value}


def test_missing_date_sorts_last_but_still_yields_item():
    """日期缺失不当 0 天算：仍出条目（有标签），但排序顶到末位。"""
    outcome = _select(
        [
            _candidate(series_uid="1.2.3.nodate", prior_date=""),
            _candidate(series_uid="1.2.3.ok"),
        ]
    )
    assert outcome.selected_series_uid == "1.2.3.ok"
    nodate = outcome.rejection_for("1.2.3.nodate")
    assert nodate is not None
    assert nodate.code == ReasonCode.DATE_MISSING.value
    assert nodate.layer == "时间窗"
    assert nodate.rejected is False  # 缺日期只降级，仍是可用条目
    # 层数先分出胜负（5 < 6），根本不用拿"0 天"去和 181 天比
    assert nodate.ranking_note == "可比层数 5 < 6"
    score = next(s for s in outcome.ranked if s.series_instance_uid == "1.2.3.nodate")
    assert score.interval_days is None
    assert score.passed_layers == 5  # 在⑥层降级，没有当成 0 天算


def test_missing_date_is_explained_when_layers_tie():
    """层数打平时，缺日期的候选在"时间更近"这一档被明确点名，不当 0 天算。"""
    outcome = _select(
        [
            _candidate(series_uid="1.2.3.nodate", prior_date="", rows=1800, columns=1800),
            _candidate(series_uid="1.2.3.dated", rows=1800, columns=1800),
        ]
    )
    assert outcome.selected_series_uid == "1.2.3.dated"
    assert outcome.selected.passed_layers == 3  # 两者都在④层降级，层数打平
    loser = outcome.rejection_for("1.2.3.nodate")
    assert loser is not None
    # code 报**第一个**降级层（④几何），ranking_note 报**真正分出胜负**的那一档（时间）
    assert loser.code == ReasonCode.GEOMETRY_OUT_OF_TOLERANCE.value
    assert "缺日期" in loser.ranking_note
    assert "时间更近" in loser.ranking_note