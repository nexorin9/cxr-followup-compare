"""实体绑定与四键配对（主路径第二步）。

四键：`EMPI` ↔ `检查号` ↔ `StudyInstanceUID` ↔ `SeriesInstanceUID`。
四键缺一即不配对；出现多个候选即判歧义并拒绝配对——**宁可不出条目，
也不错配**（错配出的「变化」会被医师当成真实结论写进报告）。

脱敏纪律：`EMPI` 只在内存中以 :class:`EntityHandle` 流转，
``str()`` / ``repr()`` / f-string 一律输出 ``***``，
不进 SQLite、不进日志、不进 API 响应。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ..dicomweb.qido import SeriesCandidate


class PairingReasonCode(str, Enum):
    """拒配的**机器可读**原因码。

    `reason` 是给人看的中文说明，`reason_code` 是给界面筛选、审计统计与
    回归测试用的稳定枚举：文案会改，原因码不改。新增分支时先加码再写文案。
    """

    #: 四键缺一 —— **不足以绑定**，按拒配处理，绝不「放宽」成弱匹配
    EMPI_MISSING = "EMPI_MISSING"
    EMPI_MISMATCH = "EMPI_MISMATCH"
    ACCESSION_MISSING = "ACCESSION_MISSING"
    STUDY_UID_MISSING = "STUDY_UID_MISSING"
    SERIES_UID_MISSING = "SERIES_UID_MISSING"

    #: 结构性问题
    SAME_STUDY = "SAME_STUDY"
    NO_NOW_CANDIDATE = "NO_NOW_CANDIDATE"
    NO_PRIOR_CANDIDATE = "NO_PRIOR_CANDIDATE"
    FOREIGN_SERIES_MIXED = "FOREIGN_SERIES_MIXED"
    SAME_SERIES_UID = "SAME_SERIES_UID"

    #: 体位/部位不匹配（可比性第 ③ 层）
    VIEW_CONDITION_MISMATCH = "VIEW_CONDITION_MISMATCH"

    #: 多解 —— 同一实体命中多个候选检查号或序列，判歧义拒配
    AMBIGUOUS = "AMBIGUOUS"


#: 四键任一缺失时统一归到这个码，便于界面统一提示「信息不全，需人工指定」。
MISSING_KEY_REASONS = frozenset(
    {
        PairingReasonCode.EMPI_MISSING,
        PairingReasonCode.ACCESSION_MISSING,
        PairingReasonCode.STUDY_UID_MISSING,
        PairingReasonCode.SERIES_UID_MISSING,
    }
)


class PairingRejected(RuntimeError):
    """拒绝配对。`reason` 供界面与审计展示，不含患者可识别信息。"""

    def __init__(
        self,
        reason: str,
        *,
        layer: str,
        reason_code: PairingReasonCode | None = None,
    ) -> None:
        super().__init__(f"[{layer}] {reason}")
        self.reason = reason
        self.layer = layer
        #: 四键层永远显式给码；可比性层有自己的细粒度 `ReasonCode`，由子类映射过来。
        self.reason_code = PairingReasonCode(reason_code) if reason_code else None

    @property
    def is_ambiguous(self) -> bool:
        return self.reason_code is PairingReasonCode.AMBIGUOUS

    @property
    def is_missing_key(self) -> bool:
        return self.reason_code in MISSING_KEY_REASONS


@dataclass(frozen=True)
class EntityHandle:
    """内存中的患者实体句柄。EMPI 原值不出本对象的方法接口。"""

    empi: str

    def __repr__(self) -> str:  # pragma: no cover - 防御日志误打
        return "EntityHandle(empi=***)"

    def __str__(self) -> str:  # pragma: no cover - 防御日志误打
        return "EntityHandle(empi=***)"

    def matches(self, other: "EntityHandle") -> bool:
        return bool(self.empi) and self.empi == other.empi

    @property
    def redacted(self) -> str:
        return "***"


@dataclass(frozen=True)
class PairedSeries:
    """配对成功的结果：前后各一个序列 + 各自选中的实例。"""

    accession_no: str
    now: SeriesCandidate
    prior: SeriesCandidate
    now_sop_instance_uid: str
    prior_sop_instance_uid: str


def bind_four_keys(
    handle: EntityHandle,
    *,
    prior_handle: EntityHandle,
    accession_no: str,
    now_candidates: list[SeriesCandidate],
    prior_candidates: list[SeriesCandidate],
    now_study_uid: str,
    prior_study_uid: str,
) -> PairedSeries:
    """四键 + 模态/部位/体位的一致性检查，通过则返回唯一配对。

    本任务只落地四层中的前三层（身份、模态与部位、体位）；
    几何容差、显示条件、时间窗由后续可比性任务补齐，届时本函数
    会在几何越界时**仍然出条目但标「不可比-已降级」**，而不是静默拒配。
    """
    if not handle.empi:
        raise PairingRejected(
            "缺 EMPI，无法确认实体",
            layer="身份",
            reason_code=PairingReasonCode.EMPI_MISSING,
        )
    if not prior_handle.empi:
        # 历史侧 EMPI 为空属「信息不全」，不是「跨患者」——两者都拒配，但
        # 要分开记账：前者要补录 EMPI，后者是跨患者请求，界面提示不一样。
        raise PairingRejected(
            "历史侧缺 EMPI，无法确认实体",
            layer="身份",
            reason_code=PairingReasonCode.EMPI_MISSING,
        )
    if not handle.matches(prior_handle):
        raise PairingRejected(
            "EMPI 不一致，拒绝跨患者配对",
            layer="身份",
            reason_code=PairingReasonCode.EMPI_MISMATCH,
        )
    if not accession_no.strip():
        raise PairingRejected(
            "缺检查号，无法确认本次检查",
            layer="身份",
            reason_code=PairingReasonCode.ACCESSION_MISSING,
        )
    if now_study_uid != prior_study_uid:
        if not now_study_uid or not prior_study_uid:
            raise PairingRejected(
                "缺 StudyInstanceUID，四键不全",
                layer="身份",
                reason_code=PairingReasonCode.STUDY_UID_MISSING,
            )
    else:
        raise PairingRejected(
            "本次与历史为同一检查，无可对比对象",
            layer="身份",
            reason_code=PairingReasonCode.SAME_STUDY,
        )

    if not now_candidates:
        raise PairingRejected(
            "本次检查未召回任何序列",
            layer="身份",
            reason_code=PairingReasonCode.NO_NOW_CANDIDATE,
        )
    if not prior_candidates:
        raise PairingRejected(
            "未召回历史检查的任何序列",
            layer="身份",
            reason_code=PairingReasonCode.NO_PRIOR_CANDIDATE,
        )

    def _check(cands: list[SeriesCandidate], want_uid: str, side: str) -> None:
        wrong = [c for c in cands if c.study_instance_uid != want_uid]
        if wrong:
            raise PairingRejected(
                f"{side}候选混入其他检查的序列",
                layer="身份",
                reason_code=PairingReasonCode.FOREIGN_SERIES_MIXED,
            )

    _check(now_candidates, now_study_uid, "本次")
    _check(prior_candidates, prior_study_uid, "历史")

    # 基准序列必须**确定性**地选出来：同一次检查常同时有 PA 与 AP，
    # 取 candidates[0] 会随 PACS 返回顺序漂移，导致同一份数据昨天配得上、
    # 今天配不上。这里按「正位优先（PA > AP > 其余）」+ 序列 UID 排序，
    # 规则写在代码里而不是依赖对端返回顺序。
    base = _pick_baseline(now_candidates)
    same = [
        c
        for c in prior_candidates
        if c.modality == base.modality
        and c.body_part_examined == base.body_part_examined
        and c.view_position == base.view_position
    ]
    if not same:
        raise PairingRejected(
            "历史片模态/部位/体位与本次不一致（PA↔AP 交叉体位不默认配对）",
            layer="模态与部位/体位",
            reason_code=PairingReasonCode.VIEW_CONDITION_MISMATCH,
        )
    if len({c.series_instance_uid for c in same}) > 1:
        raise PairingRejected(
            f"历史侧有 {len(same)} 个同条件序列，判歧义，不挑一个凑数",
            layer="模态与部位/体位",
            reason_code=PairingReasonCode.AMBIGUOUS,
        )

    now_same = [
        c
        for c in now_candidates
        if c.modality == base.modality
        and c.body_part_examined == base.body_part_examined
        and c.view_position == base.view_position
    ]
    if len({c.series_instance_uid for c in now_same}) > 1:
        raise PairingRejected(
            "本次存在多个同条件序列，需人工指定",
            layer="模态与部位/体位",
            reason_code=PairingReasonCode.AMBIGUOUS,
        )

    now_series = now_same[0] if now_same else base
    prior_series = same[0]
    if not now_series.series_instance_uid or not prior_series.series_instance_uid:
        raise PairingRejected(
            "序列候选缺 SeriesInstanceUID，四键不全",
            layer="身份",
            reason_code=PairingReasonCode.SERIES_UID_MISSING,
        )
    if now_series.series_instance_uid == prior_series.series_instance_uid:
        raise PairingRejected(
            "前后序列 UID 相同，疑似重复导入",
            layer="身份",
            reason_code=PairingReasonCode.SAME_SERIES_UID,
        )

    return PairedSeries(
        accession_no=accession_no,
        now=now_series,
        prior=prior_series,
        now_sop_instance_uid="",  # 由调用方用 QIDO 实例召回填入
        prior_sop_instance_uid="",
    )


@dataclass(frozen=True)
class StudyCandidate:
    """一次历史检查的召回候选（只带四键中需要判歧义的键）。"""

    accession_no: str
    study_instance_uid: str
    study_date: str = ""


def resolve_prior_study(
    handle: EntityHandle,
    prior_handle: EntityHandle,
    candidates: list[StudyCandidate],
) -> StudyCandidate:
    """在同一 EMPI 的历史检查里挑出**唯一**可对比的那次，多解即拒。

    这是「同一 EMPI 命中多个候选检查号」这一层的歧义检测：归档工作站
    经常把同一次复查的修订、不同期别、甚至外院补录分别建成独立
    StudyInstanceUID。此时挑一个「最近」而不是挑一个「最清晰」，
    会把不相干的两次检查凑成前后片——所以**宁缺毋错**，直接
    ``AMBIGUOUS``，让放射科人工指定。

    排序只看日期与 UID（确定性），不依赖 PACS 返回顺序。
    """
    if not handle.empi:
        raise PairingRejected(
            "缺 EMPI，无法确认实体",
            layer="身份",
            reason_code=PairingReasonCode.EMPI_MISSING,
        )
    if not prior_handle.empi:
        # 历史侧 EMPI 为空属「信息不全」，不是「跨患者」——两者都拒配，但
        # 要分开记账：前者要补录 EMPI，后者是跨患者请求，界面提示不一样。
        raise PairingRejected(
            "历史侧缺 EMPI，无法确认实体",
            layer="身份",
            reason_code=PairingReasonCode.EMPI_MISSING,
        )
    if not handle.matches(prior_handle):
        raise PairingRejected(
            "EMPI 不一致，拒绝跨患者配对",
            layer="身份",
            reason_code=PairingReasonCode.EMPI_MISMATCH,
        )
    usable = [c for c in candidates if c.study_instance_uid and c.study_instance_uid.strip()]
    if not usable:
        raise PairingRejected(
            "未召回历史检查的任何序列",
            layer="身份",
            reason_code=PairingReasonCode.NO_PRIOR_CANDIDATE,
        )

    distinct_uids = {c.study_instance_uid for c in usable}
    if len(distinct_uids) > 1:
        raise PairingRejected(
            f"同一 EMPI 命中 {len(distinct_uids)} 个历史检查号，判歧义，不挑一个凑数",
            layer="身份",
            reason_code=PairingReasonCode.AMBIGUOUS,
        )
    return usable[0]


#: 基准序列的体位优先序：正位片（PA）优先，其次 AP，斜位/侧位排最后。
#: 放射科常规随访对比以正位片为基准；显式偏好写死在这里，结果可复现。
BASELINE_VIEW_ORDER = ("PA", "AP")


def _view_rank(view_position: str) -> int:
    try:
        return BASELINE_VIEW_ORDER.index(view_position.strip().upper())
    except ValueError:
        return len(BASELINE_VIEW_ORDER)


def _pick_baseline(candidates: list[SeriesCandidate]) -> SeriesCandidate:
    """在本次候选里确定性地选出基准序列。"""
    return min(
        candidates,
        key=lambda c: (_view_rank(c.view_position), c.series_instance_uid),
    )


__all__ = [
    "BASELINE_VIEW_ORDER",
    "MISSING_KEY_REASONS",
    "EntityHandle",
    "PairedSeries",
    "PairingReasonCode",
    "PairingRejected",
    "StudyCandidate",
    "bind_four_keys",
    "resolve_prior_study",
]