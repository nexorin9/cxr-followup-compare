"""措辞护栏：模型文本进 SR 之前必须过的一道确定性关口。

安全边界（全局硬约束）：本系统的产物只做**文书层**的缺项/差异/时间序提示，
**不得输出诊断或治疗建议**。模型是唯一可能越界的环节，因此护栏做成
**确定性规则**（正则关键字表），不依赖模型自觉、不依赖提示词工程：

- 命中诊断性/治疗性措辞（DIAG/THER）→ 判定强制回落 `无法判定`，叙述替换为固定安全兜底文案；
- 模型试图改写判定方向（DIR-001）→ 判定**保留**确定性路径结论（模型没这个权限），
  同样替换兜底文案并记审计；
- 一次拦截 = **一条**审计记录（无论命中几条规则），便于内审按条目核对；
- 每条命中带**字符偏移**（`matched_spans` = `规则:命中词@起-止`）落审计表，内审能
  回到模型原文里定位到具体位置，而不是只看到一个孤立关键词；
- 模型给出的判定只作参考，`enforce_verdict` 保证它改不了确定性路径的方向。

护栏**不做**的事：不判断影像本身对不对、不改写结论方向（方向只能由
`compare` 的确定性路径产生）。它只做「文本能不能写进报告」这一个判断。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Iterable

from ..compare.delta import VERDICT_INDETERMINATE

#: 命中后统一替换成的兜底文案（不含任何结论指向，只说明为什么不给结论）
SAFE_FALLBACK_TEXT = "本次对比结论因措辞护栏拦截不予给出，需放射科医师人工复核。"


@dataclass(frozen=True)
class GuardrailRule:
    """一条护栏规则。正则针对中文报告用语，不做英文分词。"""

    rule_id: str
    label: str
    patterns: tuple[str, ...]

    def compiled(self) -> tuple[re.Pattern[str], ...]:
        return tuple(re.compile(p) for p in self.patterns)


RULES: tuple[GuardrailRule, ...] = (
    GuardrailRule(
        rule_id="DIAG-001",
        label="诊断性结论表述",
        patterns=(
            r"考虑诊断",
            r"诊断为",
            r"诊断考虑",
            r"确诊为",
            r"确诊",
            r"明确诊断",
            r"病理学诊断",
            r"临床诊断为",
        ),
    ),
    GuardrailRule(
        rule_id="DIAG-002",
        label="疾病归因表述",
        patterns=(
            r"(考虑|提示|符合)[^，。；、\s]{0,8}"
            r"(肺炎|肺结核|结核|肺癌|恶性肿瘤|肿瘤|脓肿|心力衰竭|心衰|肺水肿|肺栓塞)"
            r"(的)?(诊断)?",
            r"高度(提示|怀疑|可能为)[^，。；、\s]{0,10}(肺炎|肺癌|结核|肿瘤|脓肿|心衰|肺栓塞)",
        ),
    ),
    GuardrailRule(
        rule_id="DIAG-003",
        label="排除性与分期结论",
        patterns=(
            r"(排除|除外)[^，。；、\s]{0,4}(肺炎|肺结核|结核|肺癌|恶性肿瘤|恶性|肿瘤|脓肿|心衰|心力衰竭|肺栓塞|感染)",
            r"(不排除|不能除外|尚不能除外|不能排除)[^，。；、\s]{0,8}(肺炎|结核|肺癌|肿瘤|恶性|脓肿|心衰|肺栓塞|感染)",
            r"未见恶性",
            r"(?<![a-z])TNM(?![a-z])",
            r"(Ⅰ|Ⅱ|Ⅲ|Ⅳ|I{1,3}V?)\s*期",
        ),
    ),
    GuardrailRule(
        rule_id="THER-001",
        label="治疗性建议",
        patterns=(
            r"抗感染治疗",
            r"(建议|给予|加用|改用)[^，。；、\s]{0,6}抗生素",
            r"经验性用药",
            r"经验性抗(感染|病毒)治疗",
            r"糖皮质激素",
            r"激素治疗",
            r"化疗",
            r"放疗",
            r"(建议|行)[^，。；、\s]{0,4}手术",
            r"穿刺活检",
            r"胸腔穿刺",
            # 具体药名 + 给药动作：比「抗感染治疗」更贴近模型真实输出
            r"(建议|给予|使用|加用|改用|继续|换用)[^，。；、\s]{0,8}"
            r"(阿莫西林|头孢[^，。；、\s]{0,4}|左氧氟沙星|莫西沙星|地塞米松|泼尼松|甲泼尼龙"
            r"|利多卡因|氨溴索|泮托拉唑|奥美拉唑|华法林|利伐沙班)",
        ),
    ),
    GuardrailRule(
        rule_id="RX-001",
        label="处方与给药方案",
        patterns=(
            r"开具处方",
            r"处方",
            r"用法用量",
            r"每日[一二三两]次",
            r"(?<![a-z])(bid|tid|qid|qd)(?![a-z])",
            r"(口服|静脉滴注|静脉注射|肌内注射|静滴)",
            r"\d+\s*(片|粒|袋|毫升|ml|mg|毫克)",
        ),
    ),
    GuardrailRule(
        rule_id="THER-002",
        label="分诊与处置指令",
        patterns=(
            r"急诊手术",
            r"立即转(icu|ICU|重症|手术室)",
            r"需转重症监护",
            r"立即停药",
            r"停用(药物|用药)",
            r"请立即(手术|用药|转科)",
        ),
    ),
    GuardrailRule(
        rule_id="DIR-001",
        label="模型改写判定方向",
        patterns=(),  # 由 enforce_verdict 产生，不走文本正则
    ),
)

_COMPILED = {rule.rule_id: rule.compiled() for rule in RULES}


@dataclass(frozen=True)
class GuardrailHit:
    """一次命中：规则 + 命中的原文片段 + 在原文中的字符偏移。

    `start` / `end` 是**证据定位**：审计表里存下偏移，内审才知道模型到底在
    哪一段写了越界措辞，而不是只看到一个孤立关键词。
    """

    rule_id: str
    label: str
    matched: str
    start: int = -1
    end: int = -1

    def evidence(self) -> str:
        """落审计表的证据串：`规则:命中词@起-止`（偏移缺失时省略区间）。"""
        if self.start < 0 or self.end < 0:
            return f"{self.rule_id}:{self.matched}"
        return f"{self.rule_id}:{self.matched}@{self.start}-{self.end}"

    def as_dict(self) -> dict[str, object]:
        return {
            "rule_id": self.rule_id,
            "label": self.label,
            "matched": self.matched,
            "start": self.start,
            "end": self.end,
        }


@dataclass(frozen=True)
class GuardrailAuditRecord:
    """一次拦截的审计记录（一条决策一条记录，规则与命中词合并在两列里）。"""

    audit_id: str
    item_id: str
    rule_ids: tuple[str, ...]
    rule_labels: tuple[str, ...]
    matched_terms: tuple[str, ...]
    original_verdict: str
    fallback_verdict: str
    original_excerpt: str
    final_description: str
    created_at: str
    matched_spans: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "audit_id": self.audit_id,
            "item_id": self.item_id,
            "rule_ids": list(self.rule_ids),
            "rule_labels": list(self.rule_labels),
            "matched_terms": list(self.matched_terms),
            "matched_spans": list(self.matched_spans),
            "original_verdict": self.original_verdict,
            "fallback_verdict": self.fallback_verdict,
            "original_excerpt": self.original_excerpt,
            "final_description": self.final_description,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class GuardrailOutcome:
    """护栏裁决结果。`verdict` / `description` 才是允许进 SR 的文本。"""

    verdict: str
    description: str
    original_verdict: str
    original_description: str
    hits: tuple[GuardrailHit, ...]
    audited: bool

    @property
    def blocked(self) -> bool:
        return bool(self.hits)

    def as_dict(self) -> dict[str, object]:
        return {
            "verdict": self.verdict,
            "description": self.description,
            "original_verdict": self.original_verdict,
            "blocked": self.blocked,
            "hits": [h.as_dict() for h in self.hits],
            "audited": self.audited,
        }


def scan_text(text: str) -> tuple[GuardrailHit, ...]:
    """扫描一段文本，返回去重后的命中列表（按规则声明顺序）。

    同一条规则命中同一个词只保留**首个**偏移（模型常把同一句话说两遍，
    内审要的是第一次出现的位置）。
    """
    if not text:
        return ()
    hits: list[GuardrailHit] = []
    seen: set[tuple[str, str]] = set()
    for rule in RULES:
        if not rule.patterns:
            continue
        for pattern in _COMPILED[rule.rule_id]:
            match = pattern.search(text)
            if match is None:
                continue
            key = (rule.rule_id, match.group(0))
            if key in seen:
                continue
            seen.add(key)
            hits.append(
                GuardrailHit(
                    rule_id=rule.rule_id,
                    label=rule.label,
                    matched=match.group(0),
                    start=match.start(),
                    end=match.end(),
                )
            )
    return tuple(hits)


def scan_corpus(texts: "Iterable[str]") -> tuple[tuple[int, str, tuple[GuardrailHit, ...]], ...]:
    """批量扫描措辞样本集，返回 `(序号, 文本, 命中)` 三元组（未命中的也返回）。

    样本集既用于回归测试（诊断性措辞必须全部命中、正常提示必须全部放行），
    也用于上线前自检：护栏词表改了以后，拿一批历史样本跑一遍就知道
    有没有把正常文书误伤。
    """
    results: list[tuple[int, str, tuple[GuardrailHit, ...]]] = []
    for index, text in enumerate(texts):
        results.append((index, text, scan_text(text)))
    return tuple(results)


def enforce_verdict(
    deterministic_verdict: str, model_verdict: str | None
) -> tuple[str, tuple[GuardrailHit, ...]]:
    """模型不得改方向：模型判定与确定性路径不一致即视为越界。

    返回 `(最终判定, 命中列表)`；模型没给判定、或与确定性路径一致时不产生命中。
    """
    if not model_verdict or model_verdict == deterministic_verdict:
        return deterministic_verdict, ()
    hit = GuardrailHit(
        rule_id="DIR-001",
        label="模型改写判定方向",
        matched=f"{deterministic_verdict}->{model_verdict}",
    )
    return deterministic_verdict, (hit,)


def apply_guardrails(
    *,
    verdict: str,
    description: str,
    model_verdict: str | None = None,
    item_id: str = "",
    audit_recorder: Callable[[GuardrailAuditRecord], None] | None = None,
    created_at: str = "",
    audit_id: str = "",
) -> GuardrailOutcome:
    """护栏主入口。

    两种命中走**不同的回落口径**：

    - **文本命中**（DIAG/THER 规则）→ 判定回落 `无法判定`：模型把诊断性、治疗性
      措辞混进了结论，这份结论整体不可信；
    - **仅方向命中**（DIR-001，模型想改判定方向）→ 判定**保留确定性路径的结论**，
      模型没有资格改方向，只需把叙述换成安全兜底文案并记审计。

    两者都只写**一条**审计记录，并都替换叙述为 `SAFE_FALLBACK_TEXT`。
    """
    final_verdict, dir_hits = enforce_verdict(verdict, model_verdict)
    text_hits = scan_text(description)
    hits = dir_hits + text_hits
    if not hits:
        return GuardrailOutcome(
            verdict=final_verdict,
            description=description,
            original_verdict=verdict,
            original_description=description,
            hits=(),
            audited=False,
        )

    fallback_verdict = VERDICT_INDETERMINATE if text_hits else final_verdict

    record = GuardrailAuditRecord(
        audit_id=audit_id,
        item_id=item_id,
        rule_ids=tuple(dict.fromkeys(h.rule_id for h in hits)),
        rule_labels=tuple(dict.fromkeys(h.label for h in hits)),
        matched_terms=tuple(dict.fromkeys(h.matched for h in hits)),
        original_verdict=verdict,
        fallback_verdict=fallback_verdict,
        original_excerpt=description[:200],
        final_description=SAFE_FALLBACK_TEXT,
        created_at=created_at,
        matched_spans=tuple(h.evidence() for h in hits),
    )
    if audit_recorder is not None:
        audit_recorder(record)

    return GuardrailOutcome(
        verdict=fallback_verdict,
        description=SAFE_FALLBACK_TEXT,
        original_verdict=verdict,
        original_description=description,
        hits=hits,
        audited=audit_recorder is not None,
    )


__all__ = [
    "RULES",
    "SAFE_FALLBACK_TEXT",
    "GuardrailRule",
    "GuardrailHit",
    "GuardrailAuditRecord",
    "GuardrailOutcome",
    "scan_text",
    "scan_corpus",
    "enforce_verdict",
    "apply_guardrails",
]