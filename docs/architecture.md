# 架构、状态机与目录职责

本文是 README 的下钻层：README 只留一屏能看懂的主路径图与顶层目录，本文件给
**逐模块职责**、**状态机**与**审计链分段**的完整视图。

## 1. 运行主路径

```
复查随访队列（到片事件）
  └─ M1 跨时段召回 + 六层可比性判据  → 选中一次历史序列（或 NO_PRIOR）
       └─ WADO-RS 取两帧 → 窗宽窗位归一 → 缩略图缓存（原始帧不落盘）
            └─ M2 两节点状态图：可用工具 → 结构化概率向量
                 └─ M3 Δ = p_本次 − p_历史 → 五值判定 / 「无法判定」原因码
                      └─ 条目落库（状态：待医师确认）
                           ├─ 医师逐条认可 / 改写 / 否掉（确认门禁）
                           ├─ 已确认条目 → DICOM SR TID 1500 → STOW-RS 写回 PACS
                           └─ 已确认条目 → EMR 随访文档 POST（幂等键）
                                └─ 审计台账八段落盘
```

M2 的条件边决定「工具可用则走推理节点，不可用则走确定性节点」。两条路径产出**同一
结构**的条目，差别只在 `tool_chain` 段是否有调用记录——这也是常驻服务默认路径下调用
链为空的原因。

## 2. 五态生命周期

| 当前态 | 允许迁移到 | 拒绝的典型非法跃迁 |
|--------|-----------|--------------------|
| 待配对 | 已推理 / 推理失败 | 待配对 → 已回写（绕过确认门禁） |
| 已推理 | 待医师确认 | 已推理 → 已回写（未经确认） |
| 待医师确认 | 已回写 / 已驳回 | 待医师确认 → 待配对（状态回退） |
| 推理失败 | 待配对（重试） | 推理失败 → 已回写 |
| 已回写 / 已驳回 | 终态 | 任何出边 |

幂等键 = `StudyInstanceUID + SeriesInstanceUID + 工具版本`。同键重复推理、重复写回，
含 8 线程并发，**只产生一次出站调用**。

## 3. 审计台账八段

| 分段 | 记录什么 | 何时写 |
|------|----------|--------|
| `item` | 条目建立时的快照（判定、状态、Δ、变化像素占比、四条 UID） | 条目落库 |
| `transition` | 状态跃迁（from / to / reason） | 每次状态推进 |
| `tool_chain` | 工具调用 id、工具名、次数、耗时、链指纹 | 推理节点结束 |
| `model_call` | 模型名、协议、端点主机、状态、错误类别、尝试次数、耗时、token、**掩码**密钥 | 每次模型调用 |
| `confirmation` | 医师动作、改写前后摘要、原因 | 逐条确认 |
| `guardrail` | 措辞护栏命中规则与回落结果 | 护栏触发 |
| `writeback` | STOW-RS 响应码、消息、接收时间 | PACS 写回 |
| `writeback_failure` | 失败类别与条目回退到的状态 | 写回失败 |

明细字段是**白名单**逐字段挑选，不是 `SELECT *` 整行搬运。落盘前对成品文本再扫一次
身份键，命中即拒写（库里硬塞一个身份列时，导出抛异常且不落盘）。同一份库两次导出
逐字节一致，由 `tests/test_audit_ledger.py::test_export_is_reproducible` 守住。

## 4. 完整目录职责

```
cxr-followup-compare/
├── src/cxrc/
│   ├── config.py             # 环境变量读取与启动校验（缺凭据即一次列全并失败）
│   ├── mainpath.py           # 端到端主路径编排：召回→配对→取帧→判定→落库
│   ├── queue.py              # 复查随访队列拉取与去重
│   ├── cli.py                # 运维通道：healthcheck / recompute / dry-run
│   ├── matching/             # M1 跨时段配对与可比性六层判据
│   │   ├── identity.py       #   四键身份绑定（EMPI↔检查号↔Study↔Series），歧义即拒
│   │   ├── comparability.py  #   六层判据编排：前 3 层 REJECT，后 3 层 DEGRADE
│   │   ├── geometry.py       #   几何相对偏差与容差比较
│   │   ├── interval.py       #   两次检查间隔天数窗口
│   │   ├── view_display.py   #   模态部位体位与显示条件核对
│   │   ├── selection.py      #   择优键排序，落选候选仍给原因码
│   │   └── scale_bench.py    #   300 条规模基准与结果指纹
│   ├── agent/                # M2 多工具协同推理编排
│   │   ├── graph.py          #   两节点状态图与条件边
│   │   ├── tools.py          #   五个工具的惰性工厂与注册表
│   │   ├── toolcall_log.py   #   调用留痕与可复现指纹
│   │   ├── structured.py     #   结构化 JSON 解析（不 eval）
│   │   ├── contracts.py      #   工具入参/出参契约
│   │   ├── availability.py   #   工具可用性探测与降级
│   │   ├── faults.py         #   工具级故障隔离
│   │   ├── binding.py        #   条目与调用链绑定
│   │   ├── consistency.py    #   主路径与基线一致性对账
│   │   └── baseline_compare.py # 与「单次模型直出」基线的可复现对照
│   ├── compare/              # M3 概率差值与判定
│   │   ├── anchor.py         #   18 条 finding 概率锚点向量
│   │   ├── delta.py          #   Δ 计算、五值判定与条目装配
│   │   ├── entry.py          #   条目结构与幂等键
│   │   └── indeterminate.py  #   五类「无法判定」触发与优先级合并
│   ├── sr/                   # DICOM SR 编码与措辞护栏
│   │   ├── tid1500.py        #   TID 1500 Measurement Report 编码
│   │   ├── model.py          #   Comprehensive SR 数据模型
│   │   └── guardrails.py     #   诊断/治疗措辞规则护栏与命中审计
│   ├── dicomweb/             # 出站读写真实协议
│   │   ├── qido.py           #   QIDO-RS 序列召回、分页、StudyDate 倒序
│   │   ├── wado.py           #   WADO-RS 取帧与窗宽窗位归一
│   │   ├── stow.py           #   STOW-RS multipart/related 写回
│   │   ├── receipt.py        #   响应码与回执解析、幂等命中识别
│   │   ├── thumbs.py         #   缩略图缓存（原始帧不落盘）
│   │   ├── client.py         #   共享 HTTP 客户端（凭据仅从环境变量取）
│   │   └── errors.py         #   协议错误分类
│   ├── state/                # 状态与留痕
│   │   ├── db.py             #   SQLite 库表，无 PatientID 列
│   │   ├── lifecycle.py      #   五态生命周期与非法跃迁拒绝
│   │   ├── idempotency.py    #   幂等键与重复提交拦截
│   │   ├── concurrency.py    #   并发写与出站单次性
│   │   ├── confirmation.py   #   确认门禁与改写/驳回留痕
│   │   ├── guard.py          #   状态守卫
│   │   └── audit.py          #   八段审计台账、白名单明细与导出
│   ├── server/               # 常驻服务
│   │   ├── app.py            #   FastAPI 应用与路由
│   │   ├── sse.py            #   SSE 逐条推送
│   │   ├── journal.py        #   断线续传事件日志（Last-Event-ID）
│   │   ├── health.py         #   /healthz 就绪与出站面自检
│   │   └── ui/               #   原生 HTML/CSS/JS 三栏单页
│   ├── gateway/              # 模型接入
│   │   ├── model.py          #   单一 ModelGateway（OpenAI-compatible，无厂商 SDK）
│   │   └── degrade.py        #   超时退避、错误分类与不可达降级
│   └── writeback/            # 出站写回
│       ├── payload.py        #   写回报文装配（仅已确认条目）
│       └── followup.py       #   EMR 随访文档 POST 与幂等重放
├── tests/                    # 单元、契约、端到端（协议替身只在这一层）
│   ├── conftest.py           #   夹具与替身装配
│   ├── dicomweb_stub.py      #   DICOMweb HTTP 替身
│   ├── emr_followup_stub.py  #   随访文档替身
│   ├── model_stub.py         #   模型协议替身
│   ├── protocol_stub.py      #   协议层公共替身基类
│   └── reports/              #   规模基准报告（由测试生成）
├── tools/
│   ├── capture_screenshots.py # 采集 docs/screenshots/ 实测截图（真实运行，非设计稿）
│   └── make_sample_dicom.py   # 生成 data/samples/ 下的最小脱敏样例
├── data/samples/             # 脱敏 DICOM 样例（前后片）
├── docs/                     # 本文件与概念卡、实测截图、输出样例、对照报告
├── logs/                     # 工具调用留痕与运行日志（运行时生成，非源码）
├── requirements.txt          # 依赖清单
├── qrcode.jpg                # 关注区块配图
└── README.md                 # 产品说明
```

## 5. 凭据与身份边界

| 数据 | 允许出现的位置 | 禁止出现的位置 |
|------|----------------|----------------|
| PACS / EMR / 模型凭据 | 进程环境变量、HTTP 请求头 | 数据库、日志、导出物、README |
| 模型密钥前缀（掩码） | 审计台账 `model_call.api_key_masked` | 台账、截图、命令行明文 |
| `PatientID` / EMPI | 进程内存中的实体绑定句柄 | 数据库列、SR 内容、报文、日志、导出 |

凭据只在 `config.py` 读取一次后交给共享 HTTP 客户端；业务层不接触凭据字符串。
