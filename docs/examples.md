# 输出样例（实测）

本文件里的每一段都是**真实运行产物**，不是手写的示意。复现命令写在每节末尾。

---

## 1. 差异条目（`cxrc.compare.delta.build_item` 真实输出）

```json
{
  "条目id": "fbba3381-1b3d-5b36-8ea6-fc14fe129191",
  "检查号": "DEMO-ACC-NOW",
  "本次序列": "1.2.826.0.1.3680043.10.100.2.20260101.42",
  "历史序列": "1.2.826.0.1.3680043.10.100.2.20260101.0",
  "判定": "无明显变化",
  "差异强度": 0.011858,
  "状态": "待医师确认",
  "描述": "与历史胸片相比：变化像素占比 …，归一化差异强度 …（阈值 轻微=0.05 明确=0.2），判定「无明显变化」。该结论为结构化差异提示，不含诊断或治疗建议，须放射科医师核对前后两帧后确认。"
}
```

注意：条目里**没有** `PatientID`。身份只在内存里的 `EntityHandle` 参与四键绑定。

## 2. 五值判定

| 判定 | 触发条件（Δ = p_本次 − p_历史） |
|------|------|
| 明确变化 | Δ ≥ 检测阈值 且 Δ > 0 |
| 明确回退 | Δ ≤ −检测阈值 |
| 轻微变化 | 轻微阈值 ≤ Δ < 检测阈值 且 Δ > 0 |
| 轻微回退 | −检测阈值 < Δ ≤ −轻微阈值 |
| 无明显变化 | \|Δ\| < 轻微阈值 |
| **无法判定** | 触发下列任一原因码，按优先级合并 |

阈值可由环境变量 `COMPARE_NEAR_THRESHOLD` / `COMPARE_DETECTION_THRESHOLD` /
`COMPARE_GREY_BAND` / `COMPARE_GREY_BAND_RATIO` 覆盖；默认值是设计取值，不是现场统计值。

## 3. 五类「无法判定」触发（合并优先级自上而下）

| 原因码 | 含义 |
|--------|------|
| `MISSING_PRIOR_ANCHOR` | 缺历史结论或概率锚点 |
| `MODEL_UNAVAILABLE` | 模型不可达或结构化校验失败 |
| `GEOMETRY_OUT_OF_TOLERANCE` | 几何越界但条目仍产出 |
| `DISPLAY_CONDITION_UNMET` | 显示条件不满足 |
| `GRAY_ZONE` | 概率落在检测阈值灰区 |

「无法判定」不是免责：它表示这条路径**拿不出可核对的方向**。

## 4. 审计台账真实导出片段

格式标识 `cxrc-audit-ledger/1`。下面对应一次「条目建立 → 工具链绑定」的最小链条，
字段取自 `tests/test_audit_ledger.py` 场景，`ItemStore` 与 `AuditLedger` 均为真实实现：

```json
{
  "schema": "cxrc-audit-ledger/1",
  "accession_no": "EX-SAMPLE-0421",
  "exported_at": "2026-01-02T11:30:12+08:00",
  "exported_by": "内审",
  "item_count": 1,
  "event_count": 2,
  "items": [
    {
      "item_id": "2d5f1c0b-bb41-5e72-8a89-7e577dd84e7f",
      "verdict": "无明显变化",
      "status": "待医师确认",
      "delta_score": 0.022978,
      "changed_pixel_ratio": 0.097656,
      "summary": "与历史胸片相比：变化像素占比 9.77%，归一化差异强度 0.0230（阈值 轻微=0.05 明确=0.2）……",
      "now_series_uid": "1.2.826.0.1.3680043.10.100.2.20260101.42",
      "prior_series_uid": "1.2.826.0.1.3680043.10.100.2.20260101.0",
      "now_study_uid": "1.2.826.0.1.3680043.10.100.2.20260101",
      "prior_study_uid": "1.2.826.0.1.3680043.10.100.2.20260101.0"
    }
  ],
  "timeline": [
    { "seq": 1, "at": "2026-01-02T10:00:00+08:00", "segment": "item",        "actor": "系统" },
    { "seq": 2, "at": "2026-01-02T10:00:05+08:00", "segment": "tool_chain",  "actor": "系统" }
  ]
}
```

### 字段与分段

| 顶层字段 | 含义 |
|----------|------|
| `schema` | 格式标识，内审拿到文件先看它 |
| `accession_no` | 按检查号聚合的唯一入口 |
| `exported_by` / `exported_at` | 导出人与导出时刻（可显式传入以保证可复现） |
| `item_count` / `event_count` | 条目数与时间线事件数 |
| `items` | 条目级快照（判定、状态、Δ、变化像素占比、摘要、四条 UID） |
| `timeline` | 八段合并后的时间线，`seq` 连号、按时间非递减（乱序写入也能重排） |
| `segments` | 原始分段，键固定为八段 |

`segments` 的八段固定为：`item` / `transition` / `tool_chain` / `model_call` /
`confirmation` / `guardrail` / `writeback` / `writeback_failure`。

明细字段是**白名单**逐字段挑出来的，不是 `SELECT *` 整行搬运；落盘前再对成品文本
做一次身份键扫描，命中即拒写。库里硬塞一个身份列时，导出直接抛异常、不落盘。

### 复现

```bash
pytest tests/test_audit_ledger.py -q
```

`test_export_is_reproducible` 会把同一份库导两次并逐字节比对。

## 5. CLI 真实输出（`healthcheck --json`）

```json
{
  "status": "ready",
  "service": { "name": "放射科胸片前后对比质控", "version": "0.1.0", "uptime_seconds": null },
  "database": { "ready": true, "schema_version": 5, "item_count": 0,
                "table_count": 9, "writable": true, "error": null },
  "outbound": {
    "pacs_dicomweb_read":  { "label": "PACS 影像读取",         "configured": true },
    "pacs_dicomweb_write": { "label": "PACS 结构化报告写回",  "configured": true },
    "emr_followup_doc":    { "label": "EMR 随访文档",         "configured": true },
    "model": { "label": "模型网关", "configured": true,
               "model_name": "hospital-vlm", "timeout_seconds": 30.0, "max_retries": 3 }
  },
  "missing_env": [],
  "invalid_env": []
}
```

四个出站面逐个回报「是否已配置凭据」，**不回显任何凭据明文**；模型面只回报
主机名与模型名。缺变量时 `status` 变为未就绪并在 `missing_env` 里一次性列全。

## 6. 规模与对照报告

| 报告 | 内容 |
|------|------|
| `tests/reports/pairing_scale_report.md` | 300 条序列、450 个历史候选的配对结果、原因码分布、耗时分位、两次运行指纹一致 |
| `docs/baseline_comparison.md` | 与「单次模型直出描述」基线的可复现对照（方向错误率、可复算率、逐类样例） |