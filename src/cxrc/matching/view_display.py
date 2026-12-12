"""② 模态与部位、③ 体位、⑤ 显示条件——以及并排渲染用的统一归一窗。

这三层与④几何的差别是：**它们不参与算数，但会被厂商字典的写法差异打穿**。
同一个「胸部正位片」，有的 PACS 写 ``ViewPosition="PA"``、有的写
``"P-A"``、有的写 ``"PA "`` 带尾空格，还有的把 ``BodyPartExamined``
留空。此时若直接比字符串，一次归档规范变更就会把**本来能配上的片子
全部打成「不可比」**，医师只会看到一堆红色驳回，于是绕过系统去人工比。

所以本模块把「同一个意思的不同写法」在**确定性层**先收敛（归一化 +
别名表），只把**真正无法判定的**留给原因码：

- 模态：``CR`` / ``DR`` / ``DIGITAL RADIOGRAPHY`` 都是投照平片 → 归一到
  ``DX``；``CT`` / ``MR`` 是别的成像方式，与平片**不可比** → 拒配。
- 部位：大小写与多空白归一；两侧都空 → 判「不足以判定」拒配
  （空 ≠ 空 不能当成「一致」，那是在替系统猜）。
- 体位：``PA``/``P-A``/``POSTEROANTERIOR`` 归一到 ``PA``；
  **站立 PA ↔ 卧床 AP 是交叉体位，不默认配对** → 拒配。
- 显示条件：两侧窗宽窗位偏差超容差 → 降级；同时**选定统一归一窗**
  （中心取均值、窗宽取较小者），让并排渲染落在同一灰阶刻度上。

统一窗为什么取较小窗宽：并排对比里一侧过曝、一侧欠曝，医师的眼睛
会被最亮/最暗的那张带偏；取两侧都覆盖得到的**较窄**窗宽，保证两张片子
的灰阶刻度一致、都不丢对比度。与 :func:`cxrc.dicomweb.wado.unify_window`
共用同一条规则（wado 侧转调本模块），判据与渲染**不允许各算各的**。

本模块只吃 :class:`~cxrc.matching.comparability.FrameMeta` 与
``SeriesCandidate`` 的**成像属性**，不含也不产出任何患者可识别字段。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - 仅类型用，避免与 comparability 循环导入
    from .comparability import FrameMeta

__all__ = [
    "BODY_PART_ALIASES",
    "MODALITY_ALIASES",
    "VIEW_ALIASES",
    "BodyPartStatus",
    "DisplayEvaluation",
    "DisplayStatus",
    "ModalityStatus",
    "UnifiedWindow",
    "ViewStatus",
    "ViewWindowEvaluation",
    "evaluate_display_condition",
    "evaluate_modality_body_part",
    "evaluate_view_position",
    "normalize_body_part",
    "normalize_modality",
    "normalize_view_position",
    "relative_deviation",
    "select_unified_window",
    "unify_window_params",
]

# ---------------------------------------------------------------------------
# 归一化：同一个意思的不同写法
# ---------------------------------------------------------------------------

_WHITESPACE = re.compile(r"\s+")
_SEPARATORS = re.compile(r"[\-_/.]+")


def _norm_token(raw: object) -> str:
    """大小写 + 首尾空白 + 连续内部空白归一；非字符串按空处理。"""
    text = "" if raw is None else str(raw)
    return _WHITESPACE.sub(" ", text.strip()).upper()


def _alias_lookup(token: str, aliases: dict[str, str]) -> str:
    """先按原 token 查表，再按「去掉分隔符」的紧凑形式查一次。"""
    if token in aliases:
        return aliases[token]
    compact = _SEPARATORS.sub("", token)
    return aliases.get(compact, token)


#: 体位别名 → 规范体位码。键同时含原样与紧凑两种写法。
VIEW_ALIASES: dict[str, str] = {
    "PA": "PA",
    "POSTEROANTERIOR": "PA",
    "AP": "AP",
    "ANTEROPOSTERIOR": "AP",
    "LAT": "LAT",
    "LATERAL": "LAT",
    "LLAT": "LLAT",
    "LEFT LATERAL": "LLAT",
    "RLAT": "RLAT",
    "RIGHT LATERAL": "RLAT",
    "OBL": "OBL",
    "OBLIQUE": "OBL",
    "DECUB": "DECUB",
    "AP SUPINE": "AP",
    "AP ERECT": "AP",
    "PA ERECT": "PA",
    "PA SUPINE": "PA",
}

#: 模态别名 → 规范模态。投照平片的 CR/DR/计算机 radiography 都归 DX。
MODALITY_ALIASES: dict[str, str] = {
    "CR": "DX",
    "DR": "DX",
    "DIGITAL RADIOGRAPHY": "DX",
    "DIGITAL X RAY": "DX",
    "X RAY": "DX",
    "RADIOGRAPHY": "DX",
    "DX": "DX",
    "CT": "CT",
    "MR": "MR",
    "MRI": "MR",
    "US": "US",
    "MG": "MG",
    "CR COMPUTED RADIOGRAPHY": "DX",
}

#: 部位别名 → 规范部位码。不同厂商对同一解剖区的写法差异集中在这里；
#: **只收同义写法**，不收「近似区域」（胸片与腹片不是同一部位）。
BODY_PART_ALIASES: dict[str, str] = {
    "CHEST": "CHEST",
    "THORAX": "CHEST",
    "CHEST PA": "CHEST",
    "LUNG": "CHEST",
    "LUNGS": "CHEST",
    "KNEE": "KNEE",
    "KNEE LEFT": "KNEE",
    "KNEE RIGHT": "KNEE",
    "ABDOMEN": "ABDOMEN",
    "PELVIS": "PELVIS",
}

#: 明确成对出现的**交叉体位**（放射意义上前后向不同，不可直接比）。
#: 站立 PA 与卧床 AP 的心影形态、膈位置本就不同，交叉比较会稳定地
#: 产出「心影增大」这类假变化，因此配对阶段直接拒配交人工指定。
CROSS_VIEW_PAIRS: frozenset[frozenset[str]] = frozenset(
    {frozenset({"PA", "AP"}), frozenset({"PA", "LATERAL"}), frozenset({"LLAT", "RLAT"})}
)

#: 正面体位（用于措辞：正面片之间的 PA↔AP 才叫「前后位交叉」）
FRONTAL_VIEWS: frozenset[str] = frozenset({"PA", "AP"})


def normalize_view_position(raw: object) -> str:
    """``ViewPosition`` 归一：空白/大小写/``P-A`` 写法 → 规范体位码。"""
    return _alias_lookup(_norm_token(raw), VIEW_ALIASES)


def normalize_modality(raw: object) -> str:
    """``Modality`` 归一：投照平片的多种写法 → ``DX``。"""
    return _alias_lookup(_norm_token(raw), MODALITY_ALIASES)


def normalize_body_part(raw: object) -> str:
    """``BodyPartExamined`` 归一：空白/大小写/同义词 → 规范部位码。"""
    return _alias_lookup(_norm_token(raw), BODY_PART_ALIASES)


# ---------------------------------------------------------------------------
# ② 模态与部位
# ---------------------------------------------------------------------------


class ModalityStatus(str, Enum):
    PASS = "PASS"
    MISMATCH = "MISMATCH"
    MISSING = "MISSING"


class BodyPartStatus(str, Enum):
    PASS = "PASS"
    MISMATCH = "MISMATCH"
    MISSING = "MISSING"


@dataclass(frozen=True)
class ModalityBodyPartEvaluation:
    """② 层结论：模态与部位各判一次，缺失与不一致分开记账。"""

    modality_status: ModalityStatus
    body_part_status: BodyPartStatus
    modality_prior: str
    modality_now: str
    body_part_prior: str
    body_part_now: str
    detail: str

    @property
    def passed(self) -> bool:
        return (
            self.modality_status is ModalityStatus.PASS
            and self.body_part_status is BodyPartStatus.PASS
        )

    @property
    def insufficient(self) -> bool:
        """不足以判定（字段缺失）。缺失与「不一致」不同义，不可混为一谈。"""
        return ModalityStatus.MISSING in (
            self.modality_status,
            self.body_part_status,
        ) or self.body_part_status is BodyPartStatus.MISSING


def evaluate_modality_body_part(prior, now) -> ModalityBodyPartEvaluation:
    """判定前后两次检查的模态与部位。

    归一后再比：``CR`` ↔ ``DR`` 是同一种成像方式（可比），
    ``THORAX`` ↔ ``CHEST`` 是同一部位（可比）；``CT`` ↔ ``DX`` 才是真
    不可比。**缺失按「不足以判定」处理**：空对空**不判通过**——
    把「两台设备都没填部位」当成「部位一致」，等于替系统做了一次无法
    追溯的猜测，猜错出的「变化」会被医师写进报告。
    """
    modality_prior = normalize_modality(getattr(prior, "modality", ""))
    modality_now = normalize_modality(getattr(now, "modality", ""))
    body_prior = normalize_body_part(getattr(prior, "body_part_examined", ""))
    body_now = normalize_body_part(getattr(now, "body_part_examined", ""))

    if not modality_prior or not modality_now:
        return ModalityBodyPartEvaluation(
            modality_status=ModalityStatus.MISSING,
            body_part_status=(
                BodyPartStatus.PASS
                if body_prior and body_now and body_prior == body_now
                else BodyPartStatus.MISSING
            ),
            modality_prior=modality_prior,
            modality_now=modality_now,
            body_part_prior=body_prior,
            body_part_now=body_now,
            detail="缺 Modality，不足以判定成像方式是否一致",
        )
    if modality_prior != modality_now:
        return ModalityBodyPartEvaluation(
            modality_status=ModalityStatus.MISMATCH,
            body_part_status=BodyPartStatus.PASS,
            modality_prior=modality_prior,
            modality_now=modality_now,
            body_part_prior=body_prior,
            body_part_now=body_now,
            detail=f"模态不一致（{modality_now} vs {modality_prior}）",
        )

    if not body_prior or not body_now:
        return ModalityBodyPartEvaluation(
            modality_status=ModalityStatus.PASS,
            body_part_status=BodyPartStatus.MISSING,
            modality_prior=modality_prior,
            modality_now=modality_now,
            body_part_prior=body_prior,
            body_part_now=body_now,
            detail="缺 BodyPartExamined，不足以判定部位一致",
        )
    if body_prior != body_now:
        return ModalityBodyPartEvaluation(
            modality_status=ModalityStatus.PASS,
            body_part_status=BodyPartStatus.MISMATCH,
            modality_prior=modality_prior,
            modality_now=modality_now,
            body_part_prior=body_prior,
            body_part_now=body_now,
            detail=f"部位不一致（{body_now} vs {body_prior}）",
        )
    return ModalityBodyPartEvaluation(
        modality_status=ModalityStatus.PASS,
        body_part_status=BodyPartStatus.PASS,
        modality_prior=modality_prior,
        modality_now=modality_now,
        body_part_prior=body_prior,
        body_part_now=body_now,
        detail=f"模态 {modality_now} / 部位 {body_now} 一致",
    )


# ---------------------------------------------------------------------------
# ③ 体位
# ---------------------------------------------------------------------------


class ViewStatus(str, Enum):
    PASS = "PASS"
    CROSS = "CROSS"
    MISSING = "MISSING"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class ViewWindowEvaluation:
    """③ 层结论（命名沿用旧字段 ``view``，此处指 ViewPosition 体位）。"""

    status: ViewStatus
    view_prior: str
    view_now: str
    detail: str

    @property
    def passed(self) -> bool:
        return self.status is ViewStatus.PASS

    @property
    def is_cross(self) -> bool:
        return self.status is ViewStatus.CROSS


def evaluate_view_position(prior, now) -> ViewWindowEvaluation:
    """判定体位是否同向；**交叉体位（PA↔AP）不默认配对**。"""
    view_prior = normalize_view_position(getattr(prior, "view_position", ""))
    view_now = normalize_view_position(getattr(now, "view_position", ""))
    if not view_prior or not view_now:
        missing_side = "历史侧" if not view_prior else "本次侧"
        return ViewWindowEvaluation(
            status=ViewStatus.MISSING,
            view_prior=view_prior,
            view_now=view_now,
            detail=f"{missing_side}缺 ViewPosition，不猜体位",
        )
    if view_prior == view_now:
        return ViewWindowEvaluation(
            status=ViewStatus.PASS,
            view_prior=view_prior,
            view_now=view_now,
            detail=f"同体位（{view_now}）",
        )

    cross = frozenset({view_prior, view_now})
    if cross in CROSS_VIEW_PAIRS:
        wording = (
            "前后位交叉（站立 PA ↔ 卧床 AP）"
            if cross <= FRONTAL_VIEWS
            else "侧位方向相反（左 ↔ 右）"
        )
        return ViewWindowEvaluation(
            status=ViewStatus.CROSS,
            view_prior=view_prior,
            view_now=view_now,
            detail=f"{wording}（{view_prior} ↔ {view_now}），不默认配对",
        )
    return ViewWindowEvaluation(
        status=ViewStatus.CROSS,
        view_prior=view_prior,
        view_now=view_now,
        detail=f"体位不同（{view_prior} ↔ {view_now}），不默认配对",
    )


# ---------------------------------------------------------------------------
# ⑤ 显示条件 + 统一归一窗
# ---------------------------------------------------------------------------


class DisplayStatus(str, Enum):
    PASS = "PASS"
    DEGRADE = "DEGRADE"


class WindowSource(str, Enum):
    #: 两侧都有窗参数：中心取均值、窗宽取较小者
    PAIRED = "paired"
    #: 只有一侧带窗参数：沿用该侧（层已降级，标注来源以便复核）
    ONE_SIDED = "one_sided"
    #: 两侧都缺：回退到调用方给的全量程窗
    FALLBACK = "fallback"


@dataclass(frozen=True)
class UnifiedWindow:
    """并排渲染用的统一归一窗。

    ``center`` / ``width`` 是**唯一**送给渲染层的参数；``source`` 说明它
    从哪来，审计台账据此判断「这张对比的灰阶刻度是不是两侧自带的」。
    """

    center: float
    width: float
    source: WindowSource
    prior_center: float | None = None
    prior_width: float | None = None
    now_center: float | None = None
    now_width: float | None = None

    @property
    def from_frames(self) -> bool:
        """是否用了两侧自带的窗参数（否 = 兜底窗，需在条目上标注）。"""
        return self.source is not WindowSource.FALLBACK

    @property
    def low(self) -> float:
        return self.center - self.width / 2.0

    @property
    def high(self) -> float:
        return self.center + self.width / 2.0

    def as_dict(self) -> dict[str, object]:
        return {
            "center": round(float(self.center), 2),
            "width": round(float(self.width), 2),
            "source": self.source.value,
        }


def unify_window_params(
    *,
    prior_center: float | None,
    prior_width: float | None,
    now_center: float | None,
    now_width: float | None,
    fallback_center: float = 0.0,
    fallback_width: float = 1.0,
) -> UnifiedWindow:
    """由两侧各自的窗参数选出**唯一**统一归一窗。

    规则（写死，调用方不猜）：

    1. 两侧都有有效窗宽 → 中心取两侧均值（缺中心的一侧不参与取均值，
       直接沿用另一侧中心）；窗宽取**较小者**，保证两侧灰阶都不被拉爆。
    2. 只有一侧有有效窗宽 → 沿用该侧，并标 ``one_sided``。
    3. 两侧都缺（窗宽 ≤ 0 视为缺）→ 用调用方给的全量程兜底窗，
       标 ``fallback``。

    与 :func:`cxrc.dicomweb.wado.unify_window` 同规则（后者转调本函数），
    保证「判据认为可比的那一帧」与「渲染时用的灰阶刻度」是同一组参数。
    """
    prior_ok = prior_width is not None and prior_width > 0
    now_ok = now_width is not None and now_width > 0

    if prior_ok and now_ok:
        centers = [c for c in (prior_center, now_center) if c is not None]
        center = sum(centers) / len(centers) if centers else 0.0
        return UnifiedWindow(
            center=center,
            width=min(float(prior_width), float(now_width)),  # type: ignore[arg-type]
            source=WindowSource.PAIRED,
            prior_center=prior_center,
            prior_width=prior_width,
            now_center=now_center,
            now_width=now_width,
        )
    if prior_ok:
        return UnifiedWindow(
            center=float(prior_center if prior_center is not None else 0.0),
            width=float(prior_width),  # type: ignore[arg-type]
            source=WindowSource.ONE_SIDED,
            prior_center=prior_center,
            prior_width=prior_width,
            now_center=now_center,
            now_width=now_width,
        )
    if now_ok:
        return UnifiedWindow(
            center=float(now_center if now_center is not None else 0.0),
            width=float(now_width),  # type: ignore[arg-type]
            source=WindowSource.ONE_SIDED,
            prior_center=prior_center,
            prior_width=prior_width,
            now_center=now_center,
            now_width=now_width,
        )
    width = float(fallback_width) if fallback_width > 0 else 1.0
    return UnifiedWindow(
        center=float(fallback_center),
        width=width,
        source=WindowSource.FALLBACK,
        prior_center=prior_center,
        prior_width=prior_width,
        now_center=now_center,
        now_width=now_width,
    )


def select_unified_window(
    prior: "FrameMeta",
    now: "FrameMeta",
    *,
    fallback_center: float = 0.0,
    fallback_width: float = 1.0,
) -> UnifiedWindow:
    """:func:`unify_window_params` 的 :class:`FrameMeta` 版本（主路径调用点）。"""
    return unify_window_params(
        prior_center=prior.window_center,
        prior_width=prior.window_width,
        now_center=now.window_center,
        now_width=now.window_width,
        fallback_center=fallback_center,
        fallback_width=fallback_width,
    )


@dataclass(frozen=True)
class DisplayEvaluation:
    """⑤ 层结论：判据 + 供并排渲染的统一窗（两者必须同源，故同返）。"""

    status: DisplayStatus
    window: UnifiedWindow
    width_dev: float = 0.0
    center_dev: float = 0.0
    detail: str = ""

    @property
    def worst_dev(self) -> float:
        return max(self.width_dev, self.center_dev)

    @property
    def passed(self) -> bool:
        return self.status is DisplayStatus.PASS


def evaluate_display_condition(
    prior: "FrameMeta",
    now: "FrameMeta",
    *,
    tolerance: float,
    fallback_center: float = 0.0,
    fallback_width: float = 1.0,
) -> DisplayEvaluation:
    """⑤ 显示条件层，并选定统一归一窗。

    两侧都没有窗参数 → **判通过**：两帧都不带窗，说明渲染会走同一个
    全量程兜底窗，灰阶刻度天然一致（``fallback``）。只有一侧带窗说明
    采集/归档链路不一致 → ``DISPLAY_CONDITION_UNMET`` 降级；两侧窗参数
    偏差超容差同样降级。

    降级而非拒配：窗宽窗位是**采集与后处理元数据**，缺了仍能辨认病灶，
    静默丢掉更糟——医师需要知道「这次比的是一张没归档窗参数的片子」。
    """
    window = select_unified_window(
        prior,
        now,
        fallback_center=fallback_center,
        fallback_width=fallback_width,
    )

    if window.source is WindowSource.FALLBACK:
        return DisplayEvaluation(
            status=DisplayStatus.PASS,
            window=window,
            detail="两侧均缺窗参数，由统一全量程兜底窗渲染",
        )
    if window.source is WindowSource.ONE_SIDED:
        return DisplayEvaluation(
            status=DisplayStatus.DEGRADE,
            window=window,
            detail="仅一侧带窗宽窗位，归一后灰阶不可复核",
        )

    width_dev = relative_deviation(float(window.now_width or 0.0), float(window.prior_width or 0.0))
    center_dev = 0.0
    if window.prior_center is not None and window.now_center is not None:
        center_dev = relative_deviation(float(window.now_center), float(window.prior_center))
    worst = max(width_dev, center_dev)
    if worst > tolerance:  # 等于容差仍通过（与④ 几何同一边界口径）
        return DisplayEvaluation(
            status=DisplayStatus.DEGRADE,
            window=window,
            width_dev=width_dev,
            center_dev=center_dev,
            detail=f"窗宽/窗位偏差 {worst:.4f} > 容差 {tolerance:.4f}",
        )
    return DisplayEvaluation(
        status=DisplayStatus.PASS,
        window=window,
        width_dev=width_dev,
        center_dev=center_dev,
        detail=f"窗宽/窗位偏差 {worst:.4f} ≤ 容差 {tolerance:.4f}",
    )


def relative_deviation(a: float, b: float) -> float:
    """``|a - b| / max(|a|, |b|)``——与④ 几何层同口径，避免两套偏差定义。

    分母为 0（两侧都是 0）时返回 0.0：两个相同的「空值」不是差异。
    """
    denom = max(abs(a), abs(b))
    if denom == 0:
        return 0.0
    return abs(a - b) / denom