"""概率锚点字典与向量结构（M3 地基）。

概率锚点是本产品与「只看两帧像素差」的关键分野：前后两次检查各自给出一份
**18 类胸片所见征象的结构化概率**，Δ = p_now − p_prior 才是判定依据。本模块只
管三件事，不碰判定阈值、不碰「无法判定」的最终结论：

1. **字典**：18 类征象的规范标识与院内口语名称，顺序固定（审计展示与取指纹
   都依赖它，重排会改变历史条目的展示顺序）；
2. **向量结构**：定长 18 的不可变向量 ``AnchorVector``，取值域 ``[0, 1]``；
3. **校验**：定长、取值域、缺类、重复类、未知征象、非数值，失败一律抛带
   **可枚举原因码**的 :class:`AnchorValidationError`。

原因码是「锚点为什么不可信」的唯一机器可读口径，由
:mod:`cxrc.compare.indeterminate` 映射成第 ⑤ 类触发器
（缺历史结论或概率锚点 → 判「无法判定」）。**校验失败绝不猜值、不填 0、
不静默丢类**——锚点不可信时唯一正确的动作是判「无法判定」交回医师。

本模块**刻意不含** PatientID / EMPI / 患者化名：锚点只有征象与概率。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256

#: 18 类胸片所见征象的规范标识（顺序即审计展示顺序，不可随意重排）。
#: 取值域为分类工具的结构化输出键：``{征象: 概率 0-1}``。
FINDING_KEYS: tuple[str, ...] = (
    "atelectasis",
    "cardiomegaly",
    "consolidation",
    "edema",
    "effusion",
    "emphysema",
    "enlarged_cardiomediastinum",
    "fibrosis",
    "fracture",
    "hernia",
    "infiltration",
    "lung_lesion",
    "lung_opacity",
    "mass",
    "nodule",
    "pleural_thickening",
    "pneumonia",
    "pneumothorax",
)

#: 征象 → 院内口语名称（供界面与描述文本使用）
FINDING_LABELS_ZH: dict[str, str] = {
    "atelectasis": "肺不张",
    "cardiomegaly": "心脏增大",
    "consolidation": "肺实变",
    "edema": "肺水肿",
    "effusion": "胸腔积液",
    "emphysema": "肺气肿",
    "enlarged_cardiomediastinum": "心影纵隔增大",
    "fibrosis": "肺纤维化",
    "fracture": "肋骨骨折",
    "hernia": "膈疝",
    "infiltration": "浸润影",
    "lung_lesion": "肺内病灶",
    "lung_opacity": "肺部阴影",
    "mass": "肿块",
    "nodule": "结节",
    "pleural_thickening": "胸膜增厚",
    "pneumonia": "肺炎",
    "pneumothorax": "气胸",
}

#: 锚点向量定长：与 :data:`FINDING_KEYS` 一一对应，不多不少。
ANCHOR_LENGTH = len(FINDING_KEYS)

# ---------------------------------------------------------------------------
# 可枚举原因码：锚点为什么不可信（唯一机器可读口径）
# ---------------------------------------------------------------------------

ANCHOR_PROBLEM_MISSING_PRIOR = "缺历史侧概率"
ANCHOR_PROBLEM_UNKNOWN_FINDING = "出现未知征象"
ANCHOR_PROBLEM_INCOMPLETE = "概率向量不完整"
ANCHOR_PROBLEM_DUPLICATE = "概率锚点存在重复类"
ANCHOR_PROBLEM_OUT_OF_RANGE = "概率取值不在 0-1"
ANCHOR_PROBLEM_NON_NUMERIC = "概率取值非数值"
ANCHOR_PROBLEM_LENGTH = "概率向量长度不符"

#: 全部原因码（界面下拉、审计落库与测试断言都从这份枚举取，不写字面量）
ANCHOR_PROBLEM_CODES: tuple[str, ...] = (
    ANCHOR_PROBLEM_MISSING_PRIOR,
    ANCHOR_PROBLEM_UNKNOWN_FINDING,
    ANCHOR_PROBLEM_INCOMPLETE,
    ANCHOR_PROBLEM_DUPLICATE,
    ANCHOR_PROBLEM_OUT_OF_RANGE,
    ANCHOR_PROBLEM_NON_NUMERIC,
    ANCHOR_PROBLEM_LENGTH,
)

#: 会导向第 ⑤ 类触发器「缺历史结论或概率锚点」的原因码。
#: 历史侧锚点整体不可用时用 ``ANCHOR_PROBLEM_MISSING_PRIOR``；
#: 本次侧锚点缺类/越界同样不能靠历史侧兜底（两侧必须都可信才谈得上 Δ）。
ANCHOR_PROBLEMS_TO_INDETERMINATE: frozenset[str] = frozenset(ANCHOR_PROBLEM_CODES)


class AnchorValidationError(ValueError):
    """概率锚点不合法。带机器可读 ``problem``，由上层转成「无法判定」。"""

    def __init__(
        self,
        message: str,
        *,
        problem: str,
        side: str = "",
        offenders: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        if problem not in ANCHOR_PROBLEM_CODES:
            raise ValueError(f"未登记的锚点原因码：{problem!r}")
        self.problem = problem
        self.side = side
        self.offenders = tuple(offenders)

    def as_dict(self) -> dict[str, object]:
        return {
            "problem": self.problem,
            "side": self.side,
            "detail": str(self),
            "offenders": list(self.offenders),
        }


@dataclass(frozen=True)
class FindingDefinition:
    """字典里的一行：一类征象的规范标识、口语名与向量下标。"""

    key: str
    label_zh: str
    index: int


def _build_definitions() -> tuple[FindingDefinition, ...]:
    return tuple(
        FindingDefinition(key=key, label_zh=FINDING_LABELS_ZH[key], index=index)
        for index, key in enumerate(FINDING_KEYS)
    )


#: 18 类征象的字典条目（定长 18，顺序与 :data:`FINDING_KEYS` 一致）
FINDING_DEFINITIONS: tuple[FindingDefinition, ...] = _build_definitions()

#: 下标 → 规范标识（向量按定长元组存，取值时按此表还原成键）
FINDING_BY_INDEX: tuple[str, ...] = FINDING_KEYS


def finding_label(key: str) -> str:
    """征象 → 院内口语名；未知征象原样返回（校验层会先拦掉未知征象）。"""
    return FINDING_LABELS_ZH.get(key, key)


@dataclass(frozen=True)
class AnchorVector:
    """一侧检查的 18 类概率锚点，定长不可变。

    ``values`` 按 :data:`FINDING_KEYS` 的顺序对齐，因此**同一份数据无论来自
    哪一版字典，落库与取指纹都一致**。
    """

    values: tuple[float, ...]
    side: str = ""

    def __post_init__(self) -> None:
        if len(self.values) != ANCHOR_LENGTH:
            raise AnchorValidationError(
                f"{self.side or '锚点'}侧概率向量长度为 {len(self.values)}，应为 {ANCHOR_LENGTH}",
                problem=ANCHOR_PROBLEM_LENGTH,
                side=self.side,
            )

    def __len__(self) -> int:
        return len(self.values)

    def __iter__(self):
        return iter(self.values)

    def at(self, key: str) -> float:
        """按规范标识取概率；未知标识抛 :class:`KeyError`。"""
        return self.values[FINDING_KEYS.index(key)]

    def as_mapping(self) -> dict[str, float]:
        """还原成 ``{征象: 概率}``，供 Δ 计算与导出使用。"""
        return dict(zip(FINDING_KEYS, self.values))

    def top_findings(self, count: int = 3) -> tuple[tuple[str, str, float], ...]:
        """概率最高的 N 类征象（确定性排序：概率降序，同值按规范顺序）。"""
        ordered = sorted(
            zip(FINDING_KEYS, self.values), key=lambda item: (-item[1], FINDING_KEYS.index(item[0]))
        )
        return tuple((key, finding_label(key), value) for key, value in ordered[: max(0, count)])

    def fingerprint(self) -> str:
        """锚点指纹：同一次检查重跑取同一值，便于审计对账。"""
        payload = "|".join(f"{key}={value:.6f}" for key, value in zip(FINDING_KEYS, self.values))
        return sha256(payload.encode("utf-8")).hexdigest()[:16]

    def as_dict(self) -> dict[str, object]:
        return {
            "side": self.side,
            "values": list(self.values),
            "fingerprint": self.fingerprint(),
        }


def _coerce_probability(value: object, *, key: str, side: str) -> float:
    """把单个取值转成 ``[0, 1]`` 的浮点数；不合规抛带原因码的错误。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AnchorValidationError(
            f"{side}侧征象「{key}」概率非数值：{value!r}",
            problem=ANCHOR_PROBLEM_NON_NUMERIC,
            side=side,
            offenders=(key,),
        )
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        raise AnchorValidationError(
            f"{side}侧征象「{key}」概率非有限值：{value!r}",
            problem=ANCHOR_PROBLEM_NON_NUMERIC,
            side=side,
            offenders=(key,),
        )
    if not (0.0 <= number <= 1.0):
        raise AnchorValidationError(
            f"{side}侧征象「{key}」概率 {number} 越出 0-1",
            problem=ANCHOR_PROBLEM_OUT_OF_RANGE,
            side=side,
            offenders=(key,),
        )
    return number


def anchor_from_pairs(
    pairs: Iterable[tuple[object, object]],
    *,
    side: str = "",
) -> AnchorVector:
    """由 ``[(征象, 概率), ...]`` 构造锚点向量，检测**重复类**。

    映射类型（:class:`dict`）天然无法表达重复键，而结构化模型的逐项输出、
    人工补录的表格行都可能给出重复行——重复意味着「同一类给了两次概率」，
    取后覆盖前会静默丢数据，故单独判失败。
    """
    collected: dict[str, float] = {}
    duplicated: list[str] = []
    for key, value in pairs:
        name = str(key)
        if name in collected:
            if name not in duplicated:
                duplicated.append(name)
            continue
        collected[name] = _coerce_probability(value, key=name, side=side)

    if duplicated:
        raise AnchorValidationError(
            f"{side}侧概率锚点出现重复类：{'、'.join(duplicated)}",
            problem=ANCHOR_PROBLEM_DUPLICATE,
            side=side,
            offenders=tuple(duplicated),
        )

    # 先查未知征象再查缺类：未知键不是「18 类里少了一类」，指向的原因码要准。
    unknown = [key for key in collected if key not in FINDING_LABELS_ZH]
    if unknown:
        raise AnchorValidationError(
            f"{side}侧出现未知征象「{unknown[0]}」，不在 18 类规范锚点内",
            problem=ANCHOR_PROBLEM_UNKNOWN_FINDING,
            side=side,
            offenders=tuple(unknown),
        )
    absent = [key for key in FINDING_KEYS if key not in collected]
    if absent:
        raise AnchorValidationError(
            f"{side}侧概率向量缺少 {len(absent)} 类征象，锚点不完整",
            problem=ANCHOR_PROBLEM_INCOMPLETE,
            side=side,
            offenders=tuple(absent),
        )
    return AnchorVector(
        values=tuple(collected[key] for key in FINDING_KEYS), side=side
    )


def validate_anchor(raw: object, *, side: str = "") -> AnchorVector:
    """校验任意来源的一侧锚点，返回定长 :class:`AnchorVector`。

    接受的输入：``{征象: 概率}`` 映射、``[(征象, 概率), ...]`` 序列
    （含重复类检测）、已校验的 :class:`AnchorVector`（原样返回）。
    空、缺类、未知征象、越界概率一律抛 :class:`AnchorValidationError`，
    由调用方转成「无法判定」，**不在此处兜底填值**。
    """
    if isinstance(raw, AnchorVector):
        if len(raw) != ANCHOR_LENGTH:
            raise AnchorValidationError(
                f"{side or raw.side}侧概率向量长度为 {len(raw)}，应为 {ANCHOR_LENGTH}",
                problem=ANCHOR_PROBLEM_LENGTH,
                side=side or raw.side,
            )
        return raw
    if raw is None or isinstance(raw, (str, bytes)):
        raise AnchorValidationError(
            f"{side}侧概率向量缺失或类型不正确：{type(raw).__name__}",
            problem=ANCHOR_PROBLEM_MISSING_PRIOR,
            side=side,
        )
    if isinstance(raw, Mapping):
        items: Iterable[tuple[object, object]] = list(raw.items())
        if not items:
            raise AnchorValidationError(
                f"{side}侧概率向量为空，缺历史结论或概率锚点",
                problem=ANCHOR_PROBLEM_MISSING_PRIOR,
                side=side,
            )
    elif isinstance(raw, Sequence):
        pairs = list(raw)
        if not pairs:
            raise AnchorValidationError(
                f"{side}侧概率向量为空，缺历史结论或概率锚点",
                problem=ANCHOR_PROBLEM_MISSING_PRIOR,
                side=side,
            )
        for pair in pairs:
            if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence) or len(pair) != 2:
                raise AnchorValidationError(
                    f"{side}侧概率向量无法解析为「征象-概率」对：{pair!r}",
                    problem=ANCHOR_PROBLEM_NON_NUMERIC,
                    side=side,
                )
        items = [(pair[0], pair[1]) for pair in pairs]
    else:
        raise AnchorValidationError(
            f"{side}侧概率向量无法解析为映射或序列：{type(raw).__name__}",
            problem=ANCHOR_PROBLEM_NON_NUMERIC,
            side=side,
        )
    return anchor_from_pairs(items, side=side)


def anchor_delta(
    now: object,
    prior: object,
) -> tuple[float, ...]:
    """Δ = p_now − p_prior，按规范顺序返回定长差值元组（保留符号）。

    两侧任一锚点校验失败即抛出，**不拿缺类的一侧凑数**。
    """
    now_vector = validate_anchor(now, side="本次")
    prior_vector = validate_anchor(prior, side="历史")
    return tuple(
        round(a - b, 6) for a, b in zip(now_vector.values, prior_vector.values)
    )


def anchor_problem_options() -> tuple[str, ...]:
    """原因码枚举，供界面下拉与审计落库直接取用。"""
    return ANCHOR_PROBLEM_CODES


__all__ = [
    "ANCHOR_LENGTH",
    "ANCHOR_PROBLEM_CODES",
    "ANCHOR_PROBLEMS_TO_INDETERMINATE",
    "ANCHOR_PROBLEM_DUPLICATE",
    "ANCHOR_PROBLEM_INCOMPLETE",
    "ANCHOR_PROBLEM_LENGTH",
    "ANCHOR_PROBLEM_MISSING_PRIOR",
    "ANCHOR_PROBLEM_NON_NUMERIC",
    "ANCHOR_PROBLEM_OUT_OF_RANGE",
    "ANCHOR_PROBLEM_UNKNOWN_FINDING",
    "AnchorValidationError",
    "AnchorVector",
    "FINDING_BY_INDEX",
    "FINDING_DEFINITIONS",
    "FINDING_KEYS",
    "FINDING_LABELS_ZH",
    "FindingDefinition",
    "anchor_delta",
    "anchor_from_pairs",
    "anchor_problem_options",
    "finding_label",
    "validate_anchor",
]