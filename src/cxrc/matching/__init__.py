"""序列配对：实体绑定（四键）与可比性判据。"""

from __future__ import annotations

from .identity import (
    MISSING_KEY_REASONS,
    EntityHandle,
    PairedSeries,
    PairingReasonCode,
    PairingRejected,
    StudyCandidate,
    bind_four_keys,
    resolve_prior_study,
)
from .selection import (
    NO_PRIOR,
    NO_PRIOR_LABEL,
    OUTRANKED,
    RANK_KEYS,
    CandidateRejection,
    CandidateScore,
    HistoricalCandidate,
    SelectionOutcome,
    evaluate_candidate,
    select_prior,
)

__all__ = [
    "MISSING_KEY_REASONS",
    "NO_PRIOR",
    "NO_PRIOR_LABEL",
    "OUTRANKED",
    "RANK_KEYS",
    "CandidateRejection",
    "CandidateScore",
    "EntityHandle",
    "HistoricalCandidate",
    "PairedSeries",
    "PairingReasonCode",
    "PairingRejected",
    "SelectionOutcome",
    "StudyCandidate",
    "bind_four_keys",
    "evaluate_candidate",
    "resolve_prior_study",
    "select_prior",
]