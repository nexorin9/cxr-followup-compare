"""⑥ 时间窗层：检查日期解析与间隔上限判据。

六层判据里，只有这层会把「**查不到**」和「**查到了但不合格**」混成同一种
失败：日期缺失时如果按 0 天算，两张十年前的片子会被判成「刚复查完」。
所以本模块把日期解析、间隔计算、阈值比较拆开单独测，边界口径写死在
:func:`evaluate_interval` 里：

- **间隔天数恰好等于**上限 → 通过（``<=``），超过 → 标「间隔超限」降级。
  与④几何层同一取向：临界点归通过，越界一整天才降级，避免同一天因
  跨夏令时/闰年算术抖动而忽通过忽降级。
- **日期缺失或不可解析** → 返回**可枚举**的
  :class:`IntervalStatus`（``DATE_MISSING`` / ``DATE_INVALID``），**绝不**
  默认成 0 天。
- **日期精度不足**（只到月/只到年）→ 算出一个区间而不是一个数：
  取「最有利于通过」的下界与「最不利」的上界，两界都通过才判通过，
  两界都超限才判超限，**跨界**（下界通过、上界超限）判
  ``DATE_PRECISION_INSUFFICIENT``——这时无论怎么取都不确定，不猜。

解析口径（写死在这里，调用方不猜）：

=========================  ==============================================
输入                       处理
=========================  ==============================================
``20260301``               完整 DA，取到日
``20260301120000``         DT，取前 8 位（时间分量对日间隔无意义）
``202603`` / ``2026-03``   月精度，日期区间取该月首末日
``2026``                   年精度，日期区间取该年元旦至 12-31
``2026331``                **非补零**：YYYY + M + DD 拼写，按月/日长度回退
``2026-03-01``             带分隔符的等价写法
``""`` / ``None``          → ``DATE_MISSING``
``20261301`` / ``2026030`` → ``DATE_INVALID``（月 13、日 0）
=========================  ==============================================

间隔取**绝对值**：历史片与当前片的 DICOM 日期谁先谁后不保证，负间隔
多半是归档日期填错，用绝对值判超限并在明细里如实写出方向，不因符号
方向放过一条明显陈旧的比对。

本模块只吃 DICOM DA 字符串，不含任何患者可识别字段。
"""

from __future__ import annotations

import re
from calendar import monthrange
from dataclasses import dataclass
from datetime import date
from enum import Enum

__all__ = [
    "DEFAULT_MAX_INTERVAL_DAYS",
    "DatePrecision",
    "DateStatus",
    "IntervalEvaluation",
    "IntervalStatus",
    "ParsedStudyDate",
    "evaluate_interval",
    "interval_days",
    "parse_study_date",
]

#: 默认间隔上限（天）。设计上限，**不是**现场统计值；要按科室实测调走配置
#: ``COMPARE_MAX_INTERVAL_DAYS``，不在代码里改。
DEFAULT_MAX_INTERVAL_DAYS = 365

#: ``YYYY[MM[DD]]``，分隔符可选（``20260301`` / ``2026-03-01`` / ``2026 03 01``）。
#: 月日两组都允许 1–2 位，故用 ``\D?`` 吃一个分隔符而非严格定长。
_DA_PATTERN = re.compile(r"^(\d{4})(?:\D?(\d{1,2})(?:\D?(\d{1,2}))?)?")


class DatePrecision(str, Enum):
    """DA 取到了哪一级：决定间隔是「一个数」还是「一个区间」。"""

    DAY = "day"
    YEAR_MONTH = "year_month"
    YEAR = "year"


class DateStatus(str, Enum):
    """日期解析结果——**没有**「解析失败就当今天」这种出口。"""

    OK = "ok"
    MISSING = "missing"
    INVALID = "invalid"


class IntervalStatus(str, Enum):
    """时间窗层的可枚举判定结果。"""

    OK = "ok"
    EXCEEDED = "exceeded"
    DATE_MISSING = "date_missing"
    DATE_INVALID = "date_invalid"
    DATE_PRECISION_INSUFFICIENT = "date_precision_insufficient"


@dataclass(frozen=True)
class ParsedStudyDate:
    """一次日期解析的产物：取值 + 取到了哪一级 + 原串。"""

    value: date
    precision: DatePrecision
    raw: str
    status: DateStatus = DateStatus.OK

    @property
    def ok(self) -> bool:
        return self.status is DateStatus.OK

    @property
    def has_day(self) -> bool:
        return self.precision is DatePrecision.DAY

    def bounds(self) -> tuple[date, date]:
        """该字符串所代表的**最早/最晚**可能日期。

        日精度时两端相同；月精度取该月首末日；年精度取该年元旦至 12-31。
        """
        if self.precision is DatePrecision.DAY:
            return self.value, self.value
        if self.precision is DatePrecision.YEAR_MONTH:
            last = monthrange(self.value.year, self.value.month)[1]
            return self.value, date(self.value.year, self.value.month, last)
        return date(self.value.year, 1, 1), date(self.value.year, 12, 31)


def parse_study_date(raw: str | None) -> ParsedStudyDate:
    """把 DICOM DA（可带分隔符、非补零、可带 DT 时间分量）解析成日期。

    解析不出来时返回的 :class:`ParsedStudyDate` 里 ``status`` 为
    :attr:`DateStatus.MISSING`（空/空白）或 :attr:`DateStatus.INVALID`
    （有值但不是合法日期），``value`` 字段无意义——调用方应当先看
    ``status``/``ok``，不要直接取 ``value``。
    """
    text = (raw or "").strip()
    if not text:
        return ParsedStudyDate(value=date.min, precision=DatePrecision.YEAR, raw=text,
                               status=DateStatus.MISSING)

    matched = _DA_PATTERN.match(text)
    if matched is None:
        return ParsedStudyDate(value=date.min, precision=DatePrecision.YEAR, raw=text,
                               status=DateStatus.INVALID)
    year_raw, month_raw, day_raw = matched.group(1), matched.group(2), matched.group(3)

    if month_raw is None:
        return _build(year_raw, None, None, text, DatePrecision.YEAR)
    if day_raw is None:
        return _build(year_raw, month_raw, None, text, DatePrecision.YEAR_MONTH)

    # 非补零写法（如 2026331 = 2026-3-31）：先按定长拆，月不合法再按
    # 「1 位月 + 2 位日」重拆，两种都不合法才判 INVALID。
    for month_text, day_text in ((month_raw, day_raw), (month_raw[:1], month_raw[1:] + day_raw)):
        try:
            built = date(int(year_raw), int(month_text), int(day_text))
        except ValueError:
            continue
        return ParsedStudyDate(value=built, precision=DatePrecision.DAY, raw=text,
                               status=DateStatus.OK)
    return ParsedStudyDate(value=date.min, precision=DatePrecision.DAY, raw=text,
                           status=DateStatus.INVALID)


def _build(year_raw: str, month_raw: str | None, day_raw: str | None,
           text: str, precision: DatePrecision) -> ParsedStudyDate:
    """按已定的精度补齐缺省分量并校验；缺省**不猜**，月/日缺省即取当月/当年首日。"""
    year = int(year_raw)
    month = int(month_raw) if month_raw is not None else 1
    day = int(day_raw) if day_raw is not None else 1
    try:
        return ParsedStudyDate(value=date(year, month, day), precision=precision,
                               raw=text, status=DateStatus.OK)
    except ValueError:
        return ParsedStudyDate(value=date.min, precision=precision, raw=text,
                               status=DateStatus.INVALID)


def interval_days(prior_study_date: str | None, now_study_date: str | None) -> int | None:
    """两次检查的间隔天数（绝对值）；任一侧日期不可用时返回 ``None``。

    供候选排序复用，**不**做阈值比较——这里返回 ``None`` 只表示「算不出」，
    绝不折成 0。
    """
    prior = parse_study_date(prior_study_date)
    now = parse_study_date(now_study_date)
    if not prior.ok or not now.ok:
        return None
    return abs((now.value - prior.value).days)


@dataclass(frozen=True)
class IntervalEvaluation:
    """时间窗层的结论 + 支撑数据。

    ``days_min`` / ``days_max`` 是间隔的真实可能范围：两侧都是日精度时
    两者相等；出现低精度日期时它们不同，判定按「都通过」或「都超限」
    处理，跨界另报 ``DATE_PRECISION_INSUFFICIENT``。
    """

    status: IntervalStatus
    max_interval_days: int
    prior_date: ParsedStudyDate
    now_date: ParsedStudyDate
    days_min: int | None = None
    days_max: int | None = None
    detail: str = ""

    @property
    def passed(self) -> bool:
        return self.status is IntervalStatus.OK

    @property
    def days(self) -> int | None:
        """用于本次判定的天数；判定不了（跨界/日期不可用）时为 ``None``。"""
        if self.days_min is None or self.days_max is None:
            return None
        if self.status is IntervalStatus.EXCEEDED:
            return self.days_max
        if self.status is IntervalStatus.OK:
            return self.days_min
        return None

    def as_dict(self) -> dict[str, object]:
        return {
            "status": self.status.value,
            "passed": self.passed,
            "days": self.days,
            "days_min": self.days_min,
            "days_max": self.days_max,
            "max_interval_days": self.max_interval_days,
            "prior_precision": self.prior_date.precision.value,
            "now_precision": self.now_date.precision.value,
            "detail": self.detail,
        }


def evaluate_interval(
    prior_study_date: str | None,
    now_study_date: str | None,
    *,
    max_interval_days: int = DEFAULT_MAX_INTERVAL_DAYS,
) -> IntervalEvaluation:
    """⑥ 时间窗层判据。

    - 两侧日精度：间隔 **恰好等于**上限判通过，超过判 ``EXCEEDED``；
    - 任一侧缺失 → ``DATE_MISSING``；格式非法 → ``DATE_INVALID``；
    - 存在低精度日期 → 按可能区间判，跨界判 ``DATE_PRECISION_INSUFFICIENT``。

    三种「判不了」都不是失败以外的静默通过：它们都交给调用方转成降级，
    条目照出，交人工复核。
    """
    prior = parse_study_date(prior_study_date)
    now = parse_study_date(now_study_date)

    if prior.status is DateStatus.MISSING or now.status is DateStatus.MISSING:
        side = _side_text(prior, now)
        return IntervalEvaluation(
            status=IntervalStatus.DATE_MISSING,
            max_interval_days=max_interval_days,
            prior_date=prior,
            now_date=now,
            detail=f"{side} StudyDate 缺失，不猜时间窗",
        )
    if not prior.ok or not now.ok:
        side = _side_text(prior, now)
        return IntervalEvaluation(
            status=IntervalStatus.DATE_INVALID,
            max_interval_days=max_interval_days,
            prior_date=prior,
            now_date=now,
            detail=f"{side} StudyDate 无法解析为合法日期，不猜时间窗",
        )

    prior_low, prior_high = prior.bounds()
    now_low, now_high = now.bounds()
    days_min = abs((now_low - prior_high).days)
    days_max = abs((now_high - prior_low).days)
    coarse = not (prior.has_day and now.has_day)

    if days_max > max_interval_days and days_min > max_interval_days:
        return IntervalEvaluation(
            status=IntervalStatus.EXCEEDED,
            max_interval_days=max_interval_days,
            prior_date=prior,
            now_date=now,
            days_min=days_min,
            days_max=days_max,
            detail=f"间隔 ≥{days_min} 天 > 上限 {max_interval_days} 天",
        )
    if days_max <= max_interval_days:
        suffix = f"（含{_precision_text(prior, now)}，按最有利取法）" if coarse else ""
        return IntervalEvaluation(
            status=IntervalStatus.OK,
            max_interval_days=max_interval_days,
            prior_date=prior,
            now_date=now,
            days_min=days_min,
            days_max=days_max,
            detail=f"间隔 {days_min} 天 ≤ 上限 {max_interval_days} 天{suffix}",
        )
    return IntervalEvaluation(
        status=IntervalStatus.DATE_PRECISION_INSUFFICIENT,
        max_interval_days=max_interval_days,
        prior_date=prior,
        now_date=now,
        days_min=days_min,
        days_max=days_max,
        detail=(
            f"间隔介于 {days_min}~{days_max} 天，跨 {max_interval_days} 天上限，"
            f"日期精度不足以判定（{_precision_text(prior, now)}）"
        ),
    )


def _side_text(prior: ParsedStudyDate, now: ParsedStudyDate) -> str:
    """指出是哪一侧的日期不可用，便于回溯到具体那一张。"""
    bad = []
    if prior.status is not DateStatus.OK:
        bad.append("历史片")
    if now.status is not DateStatus.OK:
        bad.append("本次片")
    return "、".join(bad) if bad else ""


def _precision_text(prior: ParsedStudyDate, now: ParsedStudyDate) -> str:
    if prior.has_day and now.has_day:
        return "两侧日精度"
    parts = []
    if not prior.has_day:
        parts.append(f"历史片只到{_precision_label(prior.precision)}")
    if not now.has_day:
        parts.append(f"本次片只到{_precision_label(now.precision)}")
    return "，".join(parts)


def _precision_label(precision: DatePrecision) -> str:
    return "月" if precision is DatePrecision.YEAR_MONTH else "年"
