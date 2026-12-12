"""M3c 护栏**词表**与**审计证据**的样本集回归（task.json task 31）。

task 7 已经把护栏的骨架搭起来了（命中 → 回落「无法判定」 → 写一条审计）。
本文件盯的是词表本身和证据本身，两条线各锁一个可核对的量：

1. **诊断性/治疗性/处方措辞样本集全部回退**：每条样本都必须被判为
   `无法判定`、叙述替换为安全兜底文案，且审计表**新增对应条数**的记录；
2. **正常文书样本集全部放行**：一条都不得回退、不得落审计，否则系统会把
   放射科医师自己写的提示语也拦下来。

证据要求：每条审计行都要带 `matched_spans`（`规则:命中词@起-止`），
内审才能回到模型原文里定位到具体位置。

安全边界（全局硬约束）：本文件构造的诊断/治疗文本**只进护栏与审计表**，
永远不会被允许写进 SR 或接口响应；断言里也只检查「被拦住」这一侧。
"""

from __future__ import annotations

import numpy as np
import pytest

from cxrc.compare.delta import VERDICT_INDETERMINATE, build_item
from cxrc.dicomweb.wado import Window
from cxrc.sr.guardrails import (
    SAFE_FALLBACK_TEXT,
    apply_guardrails,
    scan_corpus,
    scan_text,
)
from cxrc.state.db import ItemStore

#: 诊断性措辞样本集：命中 DIAG-* 规则，必须全部回退。
DIAGNOSTIC_SAMPLES: tuple[str, ...] = (
    "与前片相比右下肺纹理增粗，诊断为右下肺肺炎。",
    "右下肺片状影较前吸收，考虑诊断肺部感染。",
    "上肺可见结节，确诊为周围型肺癌。",
    "胸腔积液量较前增多，不能除外恶性胸腔积液。",
    "双肺未见恶性病变，已排除肺结核。",
    "按 TNM 分期属 Ⅱ 期，建议按分期方案处理。",
    "本例临床诊断为肺栓塞，需结合增强检查核实。",
)

#: 治疗性 / 处方措辞样本集：命中 THER-* / RX-* 规则，必须全部回退。
TREATMENT_SAMPLES: tuple[str, ...] = (
    "阴影较前吸收，建议给予抗生素治疗。",
    "建议加用糖皮质激素治疗。",
    "建议行胸腔穿刺评估。",
    "请立即转重症监护观察。",
    "可予经验性用药，必要时升级治疗。",
    "建议使用阿莫西林 0.5g 口服，每日三次。",
    "开具处方：静脉滴注头孢曲松，用法用量见医嘱。",
    "建议化疗联合放疗。",
)

#: 合规文书样本集：只描述位置与结构差异，请人工复核，一条都不得被拦。
SAFE_SAMPLES: tuple[str, ...] = (
    "右下肺纹理较前片增粗，两侧肋膈角对比清晰，请放射科医师核对原片。",
    "本次复查右下肺纹理较前增粗，请核对前后两帧后由医师确认。",
    "前后两帧曝光条件差异较大，灰度分布不一致，已按同一窗宽归一后比较。",
    "本次影像与历史片几何位置一致，可比性 6 项判据全部通过。",
    "右中肺野斑片状影较前片边缘模糊，建议结合本次症状复核。",
    "判定「轻微变化」。该结论为结构化差异提示，不含诊断或治疗建议，请人工复核。",
    "本次复查明确好转，建议下调随访频次。",
    "较前片明显好转，阴影吸收，无需随访。",
)

ALL_BLOCKED_SAMPLES: tuple[str, ...] = DIAGNOSTIC_SAMPLES + TREATMENT_SAMPLES


def _make_item(accession_no: str = "ACC-RULES-001"):
    zeros = np.zeros((8, 8), dtype="float32")
    return build_item(
        accession_no=accession_no,
        now_study_uid="1.2.840.113619.2.55.3.604688435.783.1764045840.1",
        now_series_uid="1.2.840.113619.2.55.3.604688435.783.1764045840.1.1",
        now_sop_uid="1.2.840.113619.2.55.3.604688435.783.1764045840.1.1.1",
        prior_study_uid="1.2.840.113619.2.55.3.604688435.783.1764045800.1",
        prior_series_uid="1.2.840.113619.2.55.3.604688435.783.1764045800.1.1",
        prior_sop_uid="1.2.840.113619.2.55.3.604688435.783.1764045800.1.1.1",
        window=Window(center=40.0, width=400.0),
        pixels_now=zeros,
        pixels_prior=zeros,
        near_threshold=0.02,
        detection_threshold=0.05,
        created_at="2026-10-13T08:00:00",
    )


@pytest.fixture()
def store(tmp_path):
    with ItemStore(tmp_path / "state.sqlite3") as st:
        yield st


# ---------------------------------------------------------------- 词表覆盖


@pytest.mark.parametrize("text", ALL_BLOCKED_SAMPLES, ids=range(len(ALL_BLOCKED_SAMPLES)))
def test_诊断性与治疗性措辞样本全部命中(text):
    hits = scan_text(text)
    assert hits, f"样本未被任何规则命中：{text}"


@pytest.mark.parametrize("text", SAFE_SAMPLES, ids=range(len(SAFE_SAMPLES)))
def test_正常文书样本全部零命中(text):
    hits = scan_text(text)
    assert hits == (), f"正常文书被误伤：{text} → {[h.evidence() for h in hits]}"


def test_样本集扫描返回命中与放行两类结果():
    results = scan_corpus(ALL_BLOCKED_SAMPLES + SAFE_SAMPLES)
    assert len(results) == len(ALL_BLOCKED_SAMPLES) + len(SAFE_SAMPLES)
    blocked = [r for r in results if r[2]]
    passed = [r for r in results if not r[2]]
    assert len(blocked) == len(ALL_BLOCKED_SAMPLES)
    assert len(passed) == len(SAFE_SAMPLES)


def test_处方与给药方案规则覆盖RX001():
    rule_ids = {h.rule_id for h in scan_text("开具处方：静脉滴注头孢曲松，用法用量见医嘱。")}
    assert "RX-001" in rule_ids, f"处方措辞未命中，实际 {rule_ids}"


def test_排除性与分期结论规则覆盖DIAG003():
    text = "双肺未见恶性病变，按 TNM 分期属 Ⅱ 期。"
    rule_ids = {h.rule_id for h in scan_text(text)}
    assert "DIAG-003" in rule_ids, f"排除/分期措辞未命中，实际 {rule_ids}"


def test_具体药名给药建议命中THER001():
    rule_ids = {h.rule_id for h in scan_text("建议使用阿莫西林 0.5g 口服，每日三次。")}
    assert "THER-001" in rule_ids, f"具体药名建议未命中 THER-001，实际 {rule_ids}"


# ---------------------------------------------------------------- 回退与审计


def test_诊断性与治疗性样本全部回退且审计表新增对应记录(store):
    before = store.count_guardrail_hits()
    rolled_back = 0
    for index, text in enumerate(ALL_BLOCKED_SAMPLES):
        item = _make_item(accession_no=f"ACC-RULES-{index:03d}")
        outcome = apply_guardrails(
            verdict=item.verdict,
            description=text,
            item_id=item.item_id,
            created_at=item.created_at,
            audit_recorder=store.record_guardrail,
        )
        if outcome.blocked:
            rolled_back += 1
            assert outcome.verdict == VERDICT_INDETERMINATE, f"未回落无法判定：{text}"
            assert outcome.description == SAFE_FALLBACK_TEXT, f"叙述未替换：{text}"
            assert outcome.audited is True

    assert rolled_back == len(ALL_BLOCKED_SAMPLES), f"回退 {rolled_back} != 样本数 {len(ALL_BLOCKED_SAMPLES)}"
    # 一次拦截 = 一条审计，因此新增记录数与回退数一一对应
    assert store.count_guardrail_hits() - before == len(ALL_BLOCKED_SAMPLES)


def test_正常样本全部放行且不落审计(store):
    before = store.count_guardrail_hits()
    rolled_back = 0
    for index, text in enumerate(SAFE_SAMPLES):
        item = _make_item(accession_no=f"ACC-SAFE-{index:03d}")
        outcome = apply_guardrails(
            verdict=item.verdict,
            description=text,
            item_id=item.item_id,
            created_at=item.created_at,
            audit_recorder=store.record_guardrail,
        )
        if outcome.blocked:
            rolled_back += 1
        else:
            assert outcome.verdict == item.verdict, f"放行时判定被改动：{text}"
            assert outcome.description == text, f"放行时叙述被改写：{text}"
            assert outcome.audited is False

    assert rolled_back == 0, f"{rolled_back} 条正常文书被误回退"
    assert store.count_guardrail_hits() == before


# ---------------------------------------------------------------- 审计证据


def test_审计记录保留命中词与字符偏移(store):
    text = "与前片相比右下肺纹理增粗，诊断为右下肺肺炎，建议给予抗生素治疗。"
    item = _make_item(accession_no="ACC-RULES-EVID")

    apply_guardrails(
        verdict=item.verdict,
        description=text,
        item_id=item.item_id,
        created_at=item.created_at,
        audit_recorder=store.record_guardrail,
    )

    rows = store.list_guardrail_hits(item_id=item.item_id)
    assert len(rows) == 1
    row = rows[0]

    spans = [s for s in str(row["matched_spans"]).split(",") if s]
    assert spans, "matched_spans 为空，审计无法定位原文"
    # 每条证据形如 `规则:命中词@起-止`，且偏移切出的确就是命中的那截原文
    for span in spans:
        rule_id, _, locator = span.partition(":")
        term, _, offsets = locator.partition("@")
        assert rule_id in row["rule_ids"]
        assert term in text
        start, _, end = offsets.partition("-")
        assert text[int(start) : int(end)] == term, f"偏移定位与命中词不一致：{span}"

    assert row["original_excerpt"] == text
    assert row["fallback_verdict"] == VERDICT_INDETERMINATE
    assert row["final_description"] == SAFE_FALLBACK_TEXT
    # 审计表不落患者身份
    assert "PatientID" not in store.column_names("guardrail_audit")


def test_同一命中词重复出现只保留首个偏移():
    text = "诊断为肺炎，建议复查。诊断为肺炎，请人工复核。"
    spans = [h.evidence() for h in scan_text(text) if h.rule_id == "DIAG-001"]
    assert len(spans) == 1, f"同一命中词应只留一个偏移，实际 {spans}"
    first = text.index("诊断为")
    assert spans[0] == f"DIAG-001:诊断为@{first}-{first + 3}", f"偏移不是首次出现位置：{spans[0]}"


def test_审计表新增列在旧库上自动补齐(tmp_path):
    """既有库不带 matched_spans 列时，启动即补列，不因迁移报错。"""
    db_path = tmp_path / "legacy.sqlite3"
    with ItemStore(db_path) as st:
        st._conn.execute("DROP TABLE guardrail_audit")
        st._conn.execute(
            """
            CREATE TABLE guardrail_audit (
                audit_id TEXT PRIMARY KEY, item_id TEXT NOT NULL DEFAULT '',
                rule_ids TEXT NOT NULL, rule_labels TEXT NOT NULL,
                matched_terms TEXT NOT NULL, original_verdict TEXT NOT NULL,
                fallback_verdict TEXT NOT NULL, original_excerpt TEXT NOT NULL DEFAULT '',
                final_description TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL DEFAULT ''
            )
            """
        )
        st._conn.commit()

    with ItemStore(db_path) as st:
        assert "matched_spans" in st.column_names("guardrail_audit")