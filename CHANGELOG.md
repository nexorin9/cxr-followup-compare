# 变更日志

本文件由沌构机（ChaosForge）在每轮交付时自动生成与维护，**不需要人工编辑**。条目按交付顺序排列，面向「这个项目现在能做什么」。版本块最新的在最上方。

## [0.1.0] - 2026-10-13

**本轮目标**：复查胸片归档后，系统自动到 PACS 找到同一患者同一部位上一次**可比**胸片，逐条给出「哪几处变了、变了多少、依据是哪一帧」的结构化差异条目；医师逐条认可 / 改写 / 否掉后提交，结论生成 DICOM SR 写回 PACS，并把确认后的对比片段推给随访记录

| 给谁用 | 什么时候用 |
|--------|------------|
| 放射科医师 | 本次复查胸片归档、准备写报告且需要与历史片比较 |

### 跑通主干

- **创建项目子目录与 README 完整骨架**
  建立 cxr-followup-compare/ 项目子目录、.gitignore、依赖清单、docs/concepts 与 docs/screenshots，并 Write 中文 README 完整章节骨架（产品名：放射科胸片前后对比质控系统），末尾含 License 与关注区块
  - 证据：test -f cxr-followup-compare/qrcode.jpg 通过；grep -c '^## ' README.md = 13（≥10）、grep -c '^### ' README.md = 18（≥8）、grep -c '^|' README.md = 50（≥5）、grep -c '^```' README.md = 20（≥8）、wc -c README.md = 18…

### 新增能力

- **配置加载与启动校验（缺凭据即失败）**
  src/cxrc/config.py：从环境变量读取全部凭据位与阈值，缺任一必需变量则启动即失败并逐条列出缺失项，不硬编码、不从 CLI 参数收凭据
  - 证据：python -m pytest tests/test_config.py -q → 12 passed（日志 logs/task2-config-test.log）；test_missing_three_vars_lists_all_three_at_once 断言缺 PACS_STOW_AUTH_TOKEN/EMR_FOLLOWUP_DOC_TOKEN/MODEL_API_KEY 时 Con…
- **打通最窄端到端主路径（召回→配对→取帧→1 条差异条目落 SQLite）**
  前 3 个任务必须端到端可跑：用测试协议替身跑通 QIDO-RS 召回 → 四键配对 → WADO-RS 取帧与窗宽窗位归一 → 产出 1 条最简差异条目并落 SQLite 后打印。这是融合后产品主路径的骨架，源产品能力映射见 spec.md 产品主路径核验
  - 证据：python -m pytest tests/test_mainpath_end_to_end.py -q → 3 passed；python -m pytest tests/ -q → 15 passed。一次命令跑通 QIDO-RS 召回→四键配对→WADO-RS 取帧→统一窗→1 条差异条目落 SQLite 并打印，实际输出行：条目行 = {"条目id": "fbba3381-1b3d-5…
- **M1 可比性六层判据（含边界与降级）**
  matching/comparability.py：身份、模态与部位、体位、几何容差、显示条件、时间窗六层判据，全过才配对；越界出条目但标「不可比-已降级」，歧义即拒配对。核心差异化模块之一
  - 证据：pytest tests/test_comparability.py -q → 24 passed（logs/task4-comparability-test.log）；全量回归 tests/ → 39 passed（logs/task4-full-regression.log）。要点：(1) 六层判据 judge_identity/judge_modality_body_part/judge_…
- **M2 多工具协同推理编排与条件边（选择性启用 + 留痕可复算）**
  agent/graph.py + tools.py + toolcall_log.py：自写轻量状态图（配对→推理→条件边→编码），工具按需惰性加载，工具缺失/超时/乱序返回不阻断整批；每次工具调用落 ToolCallLog 并可算指纹复算。核心差异化模块之一
  - 证据：python -m pytest tests/test_agent_graph.py -q → 6 passed（日志 ../logs/task5-agent-graph.log）。三条断言均已验证：(1) test_disabled_quant_tool_still_lands_item_without_flipping_direction 用 DicomwebStub + 真实 run_ma…
- **M3 概率差值 Δ 与五值判定 + 五类「无法判定」触发器**
  compare/delta.py + indeterminate.py：18 类概率向量 → Δ → 五值判定，方向由确定性代码定，模型只写描述文本且无改方向权限；五类无法判定触发器（灰区/显示条件不满足/几何越界/模型不可达/缺历史结论）。核心差异化模块之一
  - 证据：python -m pytest tests/test_verdict.py -q → 34 passed（logs/task6-verdict-test.log）；全量回归 python -m pytest -q → 79 passed（logs/task6-full-regression.log）。三条断言均已验证：(1) 五值判定五档各有断言——test_five_verdicts_eac…
- **M3b DICOM SR TID 1500 编码与诊断性措辞护栏**
  sr/tid1500.py + guardrails.py：把确认后的条目编码为 Comprehensive SR（1.2.840.10008.5.1.4.1.1.88.33、TID 1500、DCID 7021）；模型产出诊断性/治疗性措辞时确定性过滤回退为「无法判定」并记审计
  - 证据：pytest tests/test_guardrails.py -q → 10 passed（logs/task7-guardrails-test.log）；全量 pytest tests -q → 89 passed（logs/task7-full-regression.log）。含诊断/治疗措辞的模型样例经 apply_guardrails 后 outcome.verdict=无法判定、de…
- **M4 STOW-RS 写回与全响应语义**
  dicomweb/stow.py + errors.py：POST /studies/{StudyInstanceUID}，multipart/related; type="application/dicom"；200/202 入账、400 显式报错不改源数据、409 幂等不重发、401/403 显式报错并把条目退回待确认、5xx 显式失败。落生产硬要求
  - 证据：pytest tests/test_stow_contract.py -q → 18 passed（日志 logs/task8-stow-contract.log）；其中 test_response_contract 参数化 7 例覆盖 200/202/400/409/401/403/5xx，逐例断言结果码、条目状态迁移与服务端实收出站次数（200/202/409→已回写 1 次；400/401…
- **M5 五态生命周期、幂等键与 SQLite 存储**
  state/lifecycle.py + idempotency.py + db.py：待配对→已推理→待医师确认→已回写/已驳回/推理失败，非法跃迁被拒；幂等键 = StudyInstanceUID + SeriesInstanceUID + 工具版本，重复推理只产生 1 次 STOW-RS
  - 证据：python -m pytest tests/test_lifecycle.py -q → 16 passed（含 test_illegal_transition_is_rejected_and_changes_nothing：待配对→已回写 抛 IllegalTransition 且状态/跃迁日志/台账均无写入；test_duplicate_writeback_sends_exactly_on…
- **M7 单一 OpenAI-compatible ModelGateway**
  gateway/model.py：唯一模型网关，配置 base_url/api_key/model/timeout；结构化请求与响应校验、超时、指数退避重试 3 次、可审计调用元数据（usage/duration/status）；不可达时退回确定性工具结论且状态不自行推进。协议替身只放 tests/
  - 证据：python -m pytest tests/test_model_gateway.py -q → 14 passed；因触及共享模型网关与 SQLite 表结构，跑全量 python -m pytest -q → 137 passed（日志 ../logs/task10-model-gateway.log）。逐步证据：(1) 正常结构化响应——test_structured_response_…
- **M6 常驻服务骨架与 SSE 逐条推送端点**
  server/app.py + sse.py：FastAPI 常驻服务装配，text/event-stream 逐条把推理条目推给浏览器；单进程常驻，凭据只经配置层注入。本条只做服务与事件流，三栏单页见 id 43、SSE 断点续接见 id 44、健康检查见 id 45、CLI 运维通道见 id 46
  - 证据：pytest tests/test_sse.py -q → 6 passed（日志 logs/task11-sse-test.log）；test_stream_pushes_each_item_before_done 断言事件序列恰为 item,item,item,done（id 1..4 单调）且 done={emitted:3,failed:0,total:3}；test_service_l…
- **M5 医师逐条确认门禁：未确认条目不入写回报文**
  state 门禁：逐条确认/改写/否掉三个动作推进状态，且只有已确认条目允许进入 SR 与写回报文；未确认条目被排除在报文之外。本条只做确认门禁与报文断言，随访文档 POST 见 id 41、审计台账见 id 42
  - 证据：pytest tests/test_confirmation_gate.py -q → 12 passed（日志 logs/task12-confirmation-gate.log）；全量 pytest -q → 155 passed（日志 logs/task12-full-regression.log）。关键断言：test_payload_holds_exactly_the_two_confi…
- **M1 身份四键实体绑定与歧义拒配**
  matching/identity.py：EMPI ↔ 检查号 ↔ StudyInstanceUID ↔ SeriesInstanceUID 四键一致才视为同一实体的前后片；多解歧义即返回 AMBIGUOUS 并拒绝配对，绝不错配（宁缺毋错）。PatientID 只在内存中用于绑定，不进返回对象、不落库、不进日志。核心差异化模块 M1
  - 证据：python -m pytest tests/test_identity.py -q → 26 passed（日志 logs/task13-identity-test.log）：test_four_keys_consistent_pairs_ok 四键全一致配对成功；test_any_key_problem_rejected_with_code 10 组参数分别命中 EMPI_MISSING/E…
- **M1 QIDO-RS 历史序列召回（分页 / 查询 / 排序 / 超时）**
  dicomweb/qido.py：向 PACS 发 QIDO-RS 查询召回同一 Study 的历史序列候选，按 StudyDate 倒序、支持 limit/offset 分页与上限保护；超时与 4xx/5xx 映射为可枚举错误码，不静默返回空列表冒充「没有历史片」。核心差异化模块 M1
  - 证据：python -m pytest tests/test_qido.py -q → 20 passed。test_max_pages_caps_unbounded_fetch 断言替身**服务端**记录的 QIDO 出站请求数 == 页数上限 max_pages=2（< DEFAULT_MAX_PAGES=10）且 SeriesPage.truncated is True，未取全显式上报而非静默；…
- **M1 候选序列择优配对（打分与最近优先）**
  对召回的多个候选逐个跑六层可比性判据，多候选同时可比时按「可比层数 → 时间更近 → 几何偏差更小」确定性择优；无任何可比候选返回 NO_PRIOR 而不是退而配错。核心差异化模块 M1
  - 证据：python -m pytest tests/test_pairing.py -q → 15 passed（日志 logs/task15-pytest-pairing.log）；test_three_candidates_pick_the_only_fully_comparable_series 断言 selected_series_uid == '1.2.3.ok'（唯一完全可比序列，stat…
- **M1 几何容差精确计算与三点临界**
  由 ImagePositionPatient / PixelSpacing / Rows / Columns 计算中心偏移与像素间距的相对偏差，与 COMPARE_GEOMETRY_TOLERANCE（默认 0.10，设计上限而非现场统计值）比较：恰等于阈值判通过、超过判降级但条目仍产出并标「不可比-已降级」。核心差异化模块 M1
  - 证据：python -m pytest tests/test_geometry.py -q → 15 passed（日志 ../logs/task16-geometry-test.log）。三点临界用例 test_three_point_boundary_0999_1000_1001 以 base=10000、rows=9001/9000/8999 构造出相对偏差 0.0999/0.1000/0.10…
- **M1 显示条件可比、体位与部位判据**
  可比性六层的第②③⑤层落地：Modality + BodyPartExamined 一致性、ViewPosition 同体位配对（PA↔PA、AP↔AP，交叉体位不默认配对）、窗宽窗位显示条件可比并选定统一归一参数。核心差异化模块 M1
  - 证据：pytest tests/test_view_display.py -q → 41 passed（日志 logs/task17-view-display-tests.log）：test_same_view_position_pairs_pa_to_pa 断言同体位判通过（PASS），test_pa_to_ap_is_cross_viewposition / test_left_right_lat…
- **M1 时间窗判据与间隔超限**
  由两次 StudyDate 计算间隔天数，超过 COMPARE_MAX_INTERVAL_DAYS（默认 365）标 INTERVAL_EXCEEDED 并在条目上标「间隔超限」；日期缺失或格式非法按不足以判定处理，不当作间隔 0 天。核心差异化模块 M1
  - 证据：python -m pytest tests/test_interval.py -q → 20 passed（日志 logs/task18-test-interval.log）；断言：evaluate_interval('20250301','20260301',max_interval_days=365).status is IntervalStatus.OK 且 days==365，'202…
- **M1 真实规模批量配对与复算验收（深度口径 c）**
  用 300 条序列规模的脱敏批量（含刻意不可比组）跑全量配对，验证真实规模下的正确性与性能：两次运行结果指纹一致、拒配原因码分布符合预期集合、P95 单条配对耗时 < 50ms。这是核心深度预算的「真实规模输入可测验收」口径。核心差异化模块 M1
  - 证据：pytest tests/test_pairing_scale.py -q → 9 passed（0.86s）；全量 pytest -q → 301 passed（292 旧 + 9 新）。300 条合成脱敏批量跑真实路径（bind_four_keys → select_prior）：条目级原因码 Counter 与预期集合逐一相等 {PAIRED_CLEAN:120, INTERVAL_EXC…
- **M2 工具契约与注册表**
  agent/tools.py 前置：定义对比工具的入参 schema 与返回值 schema，并用注册表登记 DICOM 取帧、几何量测、分类锚点、窗宽归一、随访片段五类工具；未知工具名拒绝注册，入参不合 schema 拒绝调用。核心差异化模块 M2
  - 证据：pytest tests/test_tool_registry.py -q → 25 passed：登记工具计数 == 5 且 enabled_names() 顺序 == TOOL_ORDER；未知工具名登记被拒返回 E_TOOL_UNKNOWN；缺字段调用返回 E_ARG_MISSING 且工厂未被加载；类型不符 E_ARG_TYPE（bool 不当作数字）、越权字段 E_ARG_UNEXPE…
- **M2 惰性工具工厂与选择性启用**
  沿用源产品的选择性工具初始化思路：工具按需惰性实例化，未启用或加载失败（如无 GPU/无本地权重导致分类工具不可用）的工具只在该条目上标记「无定量锚点」，不阻断整批推理。核心差异化模块 M2
  - 证据：pytest tests/test_lazy_tools.py -q 7 passed（连带 test_agent_graph.py + test_tool_registry.py 共 38 passed，logs/task21-lazy-tools-test.log）；全量回归 333 passed（logs/task21-full-regression.log）。断言：禁用 quant_an…
- **M2 条件边双分支与终止条件**
  实现两节点状态图（配对节点 → 推理节点）与条件边：仍有待办工具则回到推理节点继续，否则进入编码节点；加最大迭代上限防死循环，超限标推理失败而不是无限重跑。核心差异化模块 M2
  - 证据：`python -m pytest tests/test_graph_edges.py -q` → 8 passed（有/无后续工具两分支各命中 1 次：edge_counts 含 to_reason=1 与 to_encode=1，见 tests/test_graph_edges.py::test_branch_with_pending_calls_returns_to_reason_then…
- **M2 工具超时 / 异常 / 乱序返回不阻断整批**
  单工具超时或抛异常只影响该条目（标「工具不可用」），其余条目照常产出；工具返回乱序时按 tool_call_id 归位而非按下标；异常日志脱敏不泄露 PatientID 与凭据。核心差异化模块 M2
  - 证据：pytest tests/test_tool_faults.py -q → 8 passed（超时/异常/乱序/批次隔离/脱敏/幂等）；注入 slow_quant 超时 0.05s 时 window_normalize 与 quant_anchor 仍 status=ok、条目照常产出且 summary 追加「工具不可用」；倒序 delivery_order 投递后 output.tool_ca…
- **M2 ToolCallLog 落盘与调用链指纹复算**
  每次工具调用落 ToolCallLog(timestamp, tool_call_id, name, args, content) 到 logs/tool_calls_*.json；指纹由规范化 args + content 计算得出，同一幂等键重跑得到同一指纹，使结论可复算。核心差异化模块 M2
  - 证据：pytest tests/test_toolcall_log.py -q → 16 passed（新增 tests/test_toolcall_log.py）；全量 pytest -q → 365 passed（Task 23 基线 349 + 16），日志 logs/task24-pytest-full.log。断言可核对点：test_同一幂等键两次运行指纹相同 断言两次运行 fingerpr…
- **M2 结构化 JSON 解析替代 eval（注入面改写）**
  源产品用 eval 解析工具返回，是注入面；融合后改为结构化 JSON 解析，非法 JSON 走安全回退路径。测试锁定「工具返回中出现 Python 字面量或代码片段时不执行」。核心差异化模块 M2
  - 证据：新增 src/cxrc/agent/structured.py 统一结构化解析入口（parse_text/parse_object/parse_array/parse_tool_result，仅 json.loads，永不抛异常，错误码 E_PARSE_EMPTY/E_PARSE_TOO_LONG/E_PARSE_JSON/E_PARSE_SHAPE），并接入 graph.py 锚点回读、gat…
- **M2 条目↔调用链强绑定与展开字段**
  每条差异条目绑定其工具调用记录 id 列表，提供展开接口返回「调了哪个工具、入参是什么、依据哪次检查哪一帧、概率多少」，供界面展开与质控复算。核心差异化模块 M2
  - 证据：新增 src/cxrc/agent/binding.py（ItemBinding / bind_run / expand_item / expand_from_store）与 state/db.py 的 item_tool_binding 表（9 列，无身份列）；GraphRun 增 binding 字段与 expand()，run_batch 落库绑定；新增 GET /api/items/{i…
- **M2 与「单次 LLM 直出描述」基线做可复现对照（深度口径 b）**
  以「读入两帧后单次 LLM 直出描述」为基线方案，与本多工具协同编排在同一批量样例上对照：条目一致率、方向错误率、结论可复算率；结果落 docs/baseline_comparison.md 并由测试复跑验证。这是核心深度预算的「与基线/既有做法可复现对照」口径。核心差异化模块 M2
  - 证据：python -m pytest tests/test_baseline_compare.py -q → 11 passed（含 test_三项指标可由测试重新计算并与文件比对、test_条目一致率数字与复算一致、test_重渲染与落盘文件逐字节相同）；全量 python -m pytest tests/ -q → 417 passed。docs/baseline_comparison.md 已…
- **M3 概率锚点字典与向量结构**
  compare/anchor：定义 18 类 finding → probability 的锚点向量结构与校验（定长、取值域、缺类处理），为空或缺类时按「缺概率锚点」进入无法判定路径。核心差异化模块 M3
  - 证据：python -m pytest tests/test_anchor.py -q → 35 passed（合法定长 18 向量通过；空/None、缺类、重复类、越界概率、非数值、未知征象各判失败并给出 ANCHOR_PROBLEM_CODES 内可枚举原因码，空/缺类用例经 missing_anchor_outcome 判「无法判定」、status=待医师确认、writeback_allowed…
- **M3 五值判定阈值可配与灰区边界**
  五值判定（明确变化 / 轻微变化 / 无明显变化 / 轻微回退 / 明确回退）阈值可配；Δ 落在检测阈值灰区一律判「无法判定」；方向由确定性代码判定，模型文本无权翻转。核心差异化模块 M3
  - 证据：python -m pytest tests/test_verdict_threshold.py -q → 51 passed（日志 logs/task29-verdict-threshold.log）：阈值链 COMPARE_NEAR_THRESHOLD/COMPARE_DETECTION_THRESHOLD/COMPARE_GREY_BAND/COMPARE_GREY_BAND_RATIO…
- **M3 模型不可达 / 超时 / 结构化校验失败的降级路径**
  复用 ModelGateway 的失败信号，走确定性工具结论 + 「待人工补写」路径；状态停在待确认，不得自行推进到已回写，也不得覆盖已有结论。核心差异化模块 M3
  - 证据：python -m pytest tests/test_degrade.py -q → 14 passed（日志 logs/task30-degrade-test.log）；全量 python -m pytest -q → 517 passed（日志 logs/task30-full-regression.log）。断网（ConnectError，有界重试 3 次）/ 超时（ModelStub…
- **M3 诊断性措辞护栏规则与审计记录**
  sr/guardrails.py：对模型产出的差异描述做确定性措辞过滤，命中诊断或治疗建议措辞即回退为「无法判定」并写审计；正常描述放行。护栏为确定性规则，不依赖模型自觉。核心差异化模块 M3
  - 证据：pytest tests/test_guardrails_rules.py tests/test_guardrails.py -q → 42 passed（新增 32 例：15 条诊断/治疗/处方措辞样本全部回退为「无法判定」且审计表新增 15 条记录、8 条正常文书零回退零落库、matched_spans 偏移切出的原文与命中词逐条一致）；全量回归 python -m pytest -q →…
- **M3 SR 内容模型与 DCID 7021 校验**
  sr/tid1500.py：建模测量报告的测量组、观察项、发现项与参照帧引用，Concept Code 取 DCID 7021、模板分组 BCID 100、SOP Class 1.2.840.10008.5.1.4.1.1.88.33；非法概念编码在校验层拒绝。核心差异化模块 M3
  - 证据：python -m pytest tests/test_sr_model.py -q → 21 passed（日志 logs/task32-sr-model-test.log）；python -m pytest -q → 570 passed，Task 31 基线 549 无回归（日志 logs/task32-full-regression.log）。test_encoded_report_co…
- **M4 QIDO-RS / WADO-RS 出站客户端（凭据位 / 超时 / 重试）**
  实现真实 DICOMweb 出站客户端：认证头仅从环境变量读取、连接与读取超时可控、5xx 按退避重试 3 次、401/403 不重试；正式 URL 与字段规范落到代码，替身只用于测试数据层
  - 证据：pytest tests/test_dicomweb_client.py -q 22 passed（日志 logs/task33-dicomweb-client-test.log）；全量回归 592 passed（logs/task33-full-regression.log）。要点：test_server_error_retries_exactly_three_times_then_raise…
- **M4 WADO 取帧与窗宽窗位归一（原始帧不落盘）**
  取两帧后按 RescaleSlope/Intercept 与统一窗宽窗位归一，供并排显示与后续量化；原始 DICOM 帧只在内存中处理，不落盘，仅允许落缩略图缓存
  - 证据：python -m pytest tests/test_windowing.py -q → 9 passed（logs/task34-windowing-test.log）。test_same_window_params_normalize_within_1_percent：两帧经真实 WADO-RS HTTP 取回后按统一窗(1200/2000)渲染，_rel_diff(均值) 与 _rel_…
- **M4 STOW-RS 报文构建与七类响应契约测试**
  构建 multipart/related; type="application/dicom" 报文投到 POST /studies/{StudyInstanceUID}；对 200/202/400/409/401/403/5xx 七类响应分别落确定行为（入账 / 显式报错不重发 / 幂等不重发 / 权限不足退回待确认 / 可重试后显式报错）
  - 证据：pytest tests/test_stow_contract.py -q → 47 passed（日志 logs/task35-stow-contract.log）：契约表 RESPONSE_CONTRACT 恰好 7 行且仅 server_error 可重试；test_every_contract_row_matches_spec 对七类各跑一次真实 HTTP 出站，断言 result_co…
- **M4 幂等命中 409 不重发与权限不足禁止重试**
  写回前按幂等键（StudyInstanceUID + SeriesInstanceUID + 工具版本）查台账：已入账直接返回原回执且不出站；401/403 显式报错并把条目退回待确认，任何情况下不得重试到「成功」
  - 证据：pytest tests/test_idempotent_stow.py tests/test_lifecycle.py tests/test_stow_contract.py -q → 73 passed；全量 pytest -q → 640 passed（日志 logs/task36-idempotent-stow.log、logs/task36-full-regression.log）。四…
- **M5 医师确认 / 改写 / 驳回三动作与门禁**
  条目状态机上的三动作：认可（沿用结论）、改写（医师自填描述，保留原文留痕）、驳回（不写回并记录理由）；未确认条目不进入写回报文，确认动作记录确认人与时间
  - 证据：pytest tests/test_confirm_gate.py -q → 15 passed（tests/test_confirm_gate.py 新建）；相关回归 pytest tests/test_confirm_gate.py tests/test_confirmation_gate.py tests/test_lifecycle.py tests/test_idempotent_st…
- **M5 SQLite schema（无 PatientID）、迁移与索引**
  落库表：条目、状态迁移记录、工具调用链索引、确认记录、写回回执、审计；schema 全表无 PatientID 列，按检查号与状态建索引，提供向前迁移机制
  - 证据：pytest tests/test_schema.py -q → 8 passed（含 test_no_patient_identity_column_in_any_table 全表 PRAGMA table_info 扫描、test_migration_is_idempotent 连跑两次迁移后 _structure/_indexes/schema_versions 三项快照全等且 appli…
- **M5 幂等键与并发重放（8 线程同键只写回一次）**
  同一幂等键的重复推理与重复写回在并发下只产生一次出站调用；并发写同一 SQLite 不出现 database is locked；用线程池复现并断言出站桩计数恰为 1
  - 证据：python -m pytest tests/test_concurrency.py -q → 6 passed（日志 logs/task39-concurrency.log），其中 test_eight_threads_same_key_send_exactly_one_outbound：8 线程栅栏同时触发，服务端计数 len(stub.received)==1，1 个 sent=True…
- **M5 非法状态跃迁拒绝与失败回退**
  状态机只允许合法跃迁（如 待配对→已回写 必须拒绝）；写回失败时条目退回待确认并保留失败原因，不得静默改数据或把失败当成功
  - 证据：pytest tests/test_state_guard.py -q 11 passed（非法跃迁返回可枚举原因码 REJECT_* 且状态不变；STOW 400 后条目为待确认并保留响应码 400，跨 store.close() 重开仍在）；全量回归 python -m pytest tests -q 680 passed（日志 logs/task40-full-regression.log…
- **M8 随访文档 HTTP POST 写回（第二真实写回面）**
  确认后的对比片段按 HTTP POST 写随访记录，携带幂等键与确认信息；token 仅从环境变量读；失败按 4xx/5xx 分流并与 STOW 失败语义一致，不静默吞掉
  - 证据：pytest tests/test_followup_post.py -q → 26 passed（邻接回归 test_stow_contract.py + test_idempotent_stow.py + test_guardrails.py 67 passed）。关键断言：test_success_receipt_landed_in_ledger[200/201/202] 回执行落 wri…
- **M8 审计台账按检查号查询**
  质控医按检查号查询该次复查的完整链条：条目、状态迁移、工具调用记录、确认人与时间、写回回执、失败原因；查询结果与导出均不含 PatientID
  - 证据：python -m pytest tests/test_audit_ledger.py -q → 11 passed（按检查号只捞到本次复查的 item_id；SEGMENT_ORDER 八段 item/transition/tool_chain/model_call/confirmation/guardrail/writeback/writeback_failure 均有记录；timeline…
- **M6 三栏单页一屏（无构建链）**
  原生 JS 三栏：左栏本次与历史片并排依据、中栏逐条流式到达的差异条目、右栏展开的工具调用链与复算信息；不引入构建链，静态资源由服务端直出
  - 证据：pytest tests/test_ui_page.py tests/test_sse.py -q → 17 passed（日志 logs/task43-ui-test.log）：GET / 返回 200 且页面含 pane-left/pane-mid/pane-right 三栏容器与 item-list/tool-chain/frame-now/frame-prior/recompute-in…
- **M6 SSE 断线续接与 done / error 语义**
  条目以 SSE 逐条推送；断线后按 Last-Event-ID 从上次序号续接，不丢不重；正常结束发 done，异常发 error 且不伪造 done；一次推理至少收到 3 条 item 后才收到 done
  - 证据：pytest tests/test_sse.py -q → 13 passed（日志 logs/task44-sse-test.log）：test_stream_pushes_each_item_before_done 断言 item×3 后跟 done 且游标单调；test_disconnect_then_resume_keeps_every_event_exactly_once 用 clie…
- **M6 健康检查与常驻进程**
  GET /healthz 返回服务、数据库、出站配置（仅布尔与版本，不回显凭据）的就绪状态；缺必需环境变量时启动即失败并逐条列出缺失项；服务可长期常驻不崩溃
  - 证据：pytest tests/test_healthz.py -q → 17 passed（就绪 200 / 缺变量 503 且 missing_env 逐条点名 / 响应体凭据值零命中）；全量 pytest -q → 752 passed（日志 logs/task45-full-regression.log）；真起进程 curl http://127.0.0.1:8741/healthz → ht…
- **M6 CLI 运维通道（healthcheck / recompute / dry-run）**
  CLI 仅作运维与排障：健康检查、按幂等键离线重算、dry-run 只读演练（不写回）；与 GUI 等价能力但定位为运维通道，不作为日常入口
  - 证据：pytest tests/test_cli.py -q → 19 passed（日志 logs/task46-cli-test.log）。逐条可核对：①零出站写调用——四个出站面（含 PACS STOW 与 EMR 随访两个**写**面）全指向起着的本地替身，dry-run 跑完后服务端计数 dicom.received == [] 且 emr.received == []，断言看的是服务端收到…
- **M6 缩略缓存 LRU 上限与队列按检查号去重**
  缩略帧缓存设可配上限并在超限时按 LRU 淘汰；工作队列按检查号去重，同一检查号重复入队只跑一次并复用结果
  - 证据：pytest tests/test_cache_queue.py -q → 11 passed（回归 pytest tests/test_windowing.py tests/test_sse.py tests/test_mainpath_end_to_end.py -q → 25 passed）。实测：写 18 张/上限 6 → 目录条数 == 6 且存活恰为最后写入的 6 张、report.…
- **M7 调用元数据落库与敏感信息脱敏**
  每次模型调用记录 model / usage / duration / status / 幂等键 / 端点主机名（不含路径与密钥），api_key 与 PatientID 一律脱敏不入库、不入日志、不入回执
  - 证据：pytest tests/test_call_meta.py -q → 12 passed（日志 logs/task48-call-meta.log）：五条路径 ok/schema_missing/http_503/timeout/401 各调用一次后 count_model_calls()==5，逐行 status 与 attempts 匹配，且服务端记录的出站次数 == attempts 之…
- **M7 OpenAI-compatible 协议兼容性与端点可替换**
  固化单一 OpenAI-compatible 协议面：结构化请求与响应、超时与错误语义、重试、可替换端点；业务层不引入任何厂商 SDK，仅改环境变量 base_url 即可切换院内部署或云端端点
  - 证据：pytest tests/test_gateway_protocol.py -q => 17 passed（日志 logs/task49-gateway-protocol.log）；窄回归 pytest tests/test_gateway_protocol.py tests/test_model_gateway.py -q => 31 passed。四类响应语义各 1 例：test_seman…
- **M3 五类「无法判定」触发的统一判定入口与优先级**
  spec 列的五类触发（灰区概率 / 显示条件不满足 / 几何越界已降级 / 模型不可达 / 缺历史结论或概率锚点）收敛为单一判定入口，多触发并存时按安全性优先合并（任一触发即判无法判定），并把触发原因码落到条目上供界面显示。核心差异化模块 M3
  - 证据：pytest tests/test_indeterminate_entry.py -q → 21 passed（五类触发各 1 例均断言 verdict=无法判定 且只带自己那一个原因码；test_dual_triggers_merged_by_priority / test_three_triggers_merge_and_order 断言并存触发合并后原因码顺序等于 REASON_CODE_…
- **M2 条目级一致性校验：概率向量 / 描述文本 / 判定结果对账**
  每条结论落库前做三方对账：概率向量维度与判定类别一致、描述文本引用的 finding 在锚点字典内、文本方向与代码判定方向不冲突；任一不符即降级为无法判定并留痕。核心差异化模块 M2
  - 证据：pytest tests/test_consistency_reconcile.py -q → 20 passed。三类不符用例（test_reconcile_failure_does_not_advance_item_status[dimension/unknown_finding/direction]）均 verdict==无法判定、description==RECONCILE_FALLBA…
- **采集真实运行截图到 docs/screenshots/**
  启动真实服务并采集真实运行证据：一屏界面含并排双帧与流式条目、条目展开的调用链、SSE 事件流或 CLI 运维输出；截图须为真实运行渲染，禁止用设计稿或概念图冒充
  - 证据：ls docs/screenshots/ 输出 3 个 png（01-one-screen.png 471790B、02-item-expand.png 472165B、03-cli-ops.png 484905B，均 2026-10-13 06:22–06:23）；grep -c 'docs/screenshots/' README.md = 5（3 张各 1 处「实测证据」图注 + 截图说明…
- **README 补全与丰度自检**
  把 Task 1 骨架中的全部「（Phase 4 后续 task 补齐）」占位填实：配置表、命令/端点表、错误与降级表、验收与自检表、完整目录树注释；清除全部占位符并跑丰度基数自检
  - 证据：cxr-followup-compare/README.md：346 行（≤350）；grep -c '^## ' = 13（≥10）；grep -c '^### ' = 19（≥8）；grep -c '^|' = 65（≥5）；grep -c '^```' = 14（≥8）；wc -c = 24002（≥5000）；grep -c 'Phase 4 后续 task 补齐' = 0；README…

### 收尾与发布

- **发布前清理**
  删除运行时数据、日志、缓存、构建产物与临时文件，使项目子目录可直接发布；保留源码、README、README_EN、LICENSE、docs/concepts/、docs/screenshots/ 与最小可复现样例数据
  - 证据：清理：删 .pytest_cache/、12 处 __pycache__/（含 128 个 *.pyc）、空 logs/；`find . -name '__pycache__' -o -name '.pytest_cache' -o -name '*.log' -o -name '*.pyc'` 返回空，项目顶层只剩 .gitignore/README.md/qrcode.jpg/require…

### 交付证据

| 项 | 值 |
|----|----|
| 版本 | 0.1.0 |
| 轮次 | R004 |
| 任务完成 | 54/54 |
| 交付状态 | 全部完成 |
| 发布 | 未发布 |
