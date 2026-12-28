# 项目执行计划

| 项目 | 内容 |
| --- | --- |
| 项目 | 基于单目深度与姿态识别的智能值守告警系统 |
| 版本 | project-plan v1.1 |
| 计划日期 | 2026-12-28 |
| 执行周期 | 20 个相对工作日，D1–D20 |
| 阶段基线 | [RPD](../spec/rpd.md) 的 M0–M6 |
| 关联资料 | [路线图](roadmap.md)、[技术栈调研](../spec/tech-stack.md)、[运行手册](runbook.md) |

## 1. 项目章程

### 1.1 目标

在单台 Windows 笔记本、Docker Desktop Linux 容器和 RTX 5060 Laptop 8GB 约束下，交付一套可以离线复现的智能值守告警系统。系统以本地摄像头或 MP4 作为输入，通过 RTSP、MQTT、HTTP 和 WebSocket 完成感知、传输、识别、告警、处置和反馈闭环。算法部分交付四类姿态时序分类、单目相对深度标定、双阈值滞回和可复算实验。工程部分交付多容器编排、持久化、失败恢复、中文控制台和虚拟形象播报组件适配。

### 1.2 范围边界

本期以单个固定机位 cam01、单名主要目标和一个本地值守员为验收边界。输入支持笔记本摄像头和本地 MP4，输出包括正常、弯腰或蹲下、倒地、禁区停留四类状态，近距作为独立属性。系统必须在无摄像头时通过固定回放完成相同链路验证。

多人交叠、目标交换、云端集群、身份识别、米级绝对测距、跨机位标定和多角色权限不进入本期交付。浏览器视频预览只作为可选扩展，VLC 的 RTSP 监看路径始终保留。

### 1.3 硬约束

- 单机目标显存为 8GB，在线抽帧目标为 5–10 FPS，显存峰值目标不超过 7168 MiB。
- 源码压缩包不超过 500,000,000 字节。模型权重、原始视频、数据库、抓拍、缓存、虚拟环境和编译产物单独保存。
- 控制链必须使用 RTSP、MQTT、HTTP 和 WebSocket。告警事件采用唯一 event_id，重复投递不得产生重复告警或重复自动反馈。
- SQLite 使用 WAL 和命名卷持久化。配置写入带 config_version，冲突返回 409。
- 数据、模型、许可、实验和故障结果都要有证据路径。目标指标和实测指标分开记录，未测项目写 N/A 和原因。

### 1.4 成功条件

项目在 M6 结束时具备一条从输入到反馈的真实链路，按照 AC-001 至 AC-013 逐项核验。系统能由干净环境启动，能在摄像头断开时使用固定回放，能解释推理降级和反馈失败，能复算训练、标定、延迟、资源、误报和消融数据。benchmark、test、tracelog 使用同一 run_id 形成可追踪证据。课程报告正文至少 20 页，并交付两位成员独立心得、自评和真人配音演示视频。

## 2. 执行原则

1. 先冻结接口和证据口径，再并行开发。接口、标签顺序、模型输入、标定参数和阈值变更都必须登记。
2. 每个工作包设置主责和复核人。主责交付可运行产物，复核人执行命令、检查证据并签收。
3. 先做可复现降级路径，再接入真实组件。feedback-service 适配器可以支撑控制链，真实中文语音和虚拟形象动作必须在 M4 单独验收。
4. 任何阶段都不把计划目标写成实测结果。阶段完成需要产物、复算命令、证据目录和复核记录四项齐全。
5. 发现阻塞后先采用已登记的替代路径，保留原始失败日志并在下一次评审决定是否恢复主路线。
6. benchmark 冻结测量矩阵，test 固定执行命令和期望，tracelog 关联关键链路。三者共用 run_id、版本和证据路径，任何一项缺失都不能签收阶段。

## 3. 工作分解结构

| 工作包 | 内容 | 主责 | 复核 | 前置 | 输出物 | 验收方法 |
| --- | --- | --- | --- | --- | --- | --- |
| WP-01 | 需求、RPD、技术选型和模型清单 | A+B | 双方 | 题目与硬件约束 | RPD、tech-stack、model-manifest、路线图 | 需求编号连续，来源、许可和待测边界清楚 |
| WP-02 | Compose、网络和配置 | B | A | WP-01 | Compose、GPU 覆盖、环境模板、健康检查 | 默认和 GPU 配置解析，静态地址与卷可见 |
| WP-03 | RTSP 输入和回放 | A | B | WP-02 | FFmpeg 推流脚本、输入清单、VLC 记录 | 摄像头与 MP4 可切换，双 TCP 读者至少 10 分钟 |
| WP-04 | 数据授权、标注和特征 | A | B | WP-03 | 授权索引、标签表、拆分清单、特征缓存 | 四类样本齐备，按人员或会话拆分无交集 |
| WP-05 | 姿态分类训练与导出 | A | B | WP-04 | 训练脚本、曲线、混淆矩阵、ONNX、哈希 | PyTorch 与 ORT 标签一致，模型清单更新 |
| WP-06 | 单目深度与机位标定 | A | B | WP-03、WP-05 | 动态 ONNX、预处理核验、远中近锚点、标定版本 | ROI、p50 或 p75、分数方向和双阈值可复算 |
| WP-07 | 视觉服务和状态机 | A | B | WP-05、WP-06、WP-02 | RTSP 抽帧、融合判断、状态轨迹、抓拍、心跳、MQTT | M3 逐帧轨迹与配置采用版本通过 |
| WP-08 | 控制 API、MQTT、SQLite 和反馈 | B | A | WP-02 | 事件校验、幂等、配置事务、统计、反馈日志 | 旧版本拒绝、重复消息去重、失败可对账 |
| WP-09 | Web 控制台和处置流程 | B | A | WP-08 | 页面、同源反代、WS 重连、筛选、确认和冲突恢复 | 键盘可操作，实时提醒、断线补偿和响应式布局通过 |
| WP-10 | Benchmark、test、tracelog、联调和资源测试 | A+B | 交叉 | WP-07、WP-08、WP-09 | 冻结 benchmark matrix、test manifest、命令执行器、JSONL tracelog、故障时间线、30 分钟资源采样 | AC-001 至 AC-013 和 KPI-001 至 KPI-011 有结果、N/A 原因或复测安排，事件链可对账 |
| WP-11 | 课程报告和演示材料 | B 主 | A | WP-10 分阶段输入 | 六章报告、图表、旁白视频、讲解稿 | 正文不少于 20 页，两人心得和自评独立成节 |
| WP-12 | 干净复现和发布包 | A+B | 双方 | WP-10、WP-11 | 源码包、依赖清单、授权清单、发布说明 | 新目录可复现，包大小和排除项核对通过 |

## 4. 双人责任矩阵

| 交付领域 | 成员 A | 成员 B | 交叉复核要求 |
| --- | --- | --- | --- |
| 数据与许可 | 主责授权索引、标签、拆分和删除期限 | 复核文件路径、哈希和许可字段 | 训练前共同冻结测试清单 |
| 模型训练 | 主责关键点特征、1D-CNN、导出和指标 | 复核脚本可运行、格式和版本 | 导出前后抽样比对 |
| 深度标定 | 主责 ROI、锚点、阈值和消融 | 复核输入尺寸、分数方向和版本 | 远中近样本各至少 30 个 |
| 视频源与视觉 | 主责 FFmpeg、抽帧、状态机、抓拍和心跳 | 复核事件契约、容器日志和资源 | M3 共同签收逐帧轨迹 |
| 容器和网络 | 复核静态地址、挂载和 GPU 需求 | 主责 Compose、Nginx、健康检查和环境 | 启动前共同检查端口与子网 |
| 控制和数据库 | 复核事件字段、状态语义和测试数据 | 主责 MQTT、FastAPI、SQLite、WS 和配置事务 | 并发配置与重复消息共同演练 |
| 前端和反馈 | 复核页面状态与告警文案 | 主责控制台、反馈服务、语音和动画适配 | 故障反馈必须保留失败证据 |
| 实验和报告 | 主责算法、资源和消融图表 | 主责工程、协议、故障和演示剪辑 | 双方逐条映射 AC 与 KPI |
| Benchmark、test、tracelog | 主责输入矩阵、模型和状态机 benchmark、结果解释 | 主责命令执行、Compose/MQTT/API 测试、JSONL 链路记录和证据索引 | 每个 run_id 由双方按原命令复核，事件可从 frame_id 追到 event_id、SQLite、WS 或 feedback |
| 发布 | 共同签署干净复现、源码包和已知缺口 | 共同签署依赖、许可、视频和报告 | 任何未测项写明 N/A 原因 |

## 5. 二十个工作日节奏

| 工作日 | 阶段 | A 的日产出 | B 的日产出 | 当日检查点 |
| --- | --- | --- | --- | --- |
| D1 | M0 | 复核 RPD、目标和模型许可 | 初始化 Compose、网络和环境模板 | 项目章程和接口边界确认 |
| D2 | M0 | 验证 RTSP 双读和输入脚本，复核 benchmark matrix | 完成 API、MQTT、SQLite、控制台 smoke，运行 test manifest 并生成 bootstrap tracelog | M0 gate，记录当前缺口和首个 run_id |
| D3 | M1 | 建立四类素材索引和授权记录 | 复核推流、VLC、端口与子网隔离 | 输入清单第一版 |
| D4 | M1 | 完成标签区间和片段边界 | 加入回放日志与错误提示 | 片段不串窗检查 |
| D5 | M1 | 冻结测试集、benchmark matrix 和拆分规则 | 复核 AC-002、test manifest 和输入 tracelog | M1 gate |
| D6 | M2 | 实现关键点特征缓存 | 预留模型卷、健康字段和版本显示 | 训练输入形状冻结 |
| D7 | M2 | 训练基线和 1D-CNN 初版 | 加入 ORT 运行核验脚本 | 标签和导出检查 |
| D8 | M2、M3、M4 | 训练调参并开始深度锚点采样 | 并行完成反馈日志和统计接口 | M3、M4 接口字段冻结 |
| D9 | M2、M3、M4 | 完成 ONNX 导出、深度预处理和标定 | 接入配置版本显示与反馈降级 | ORT 与标定初测 |
| D10 | M2 | 产出曲线、矩阵和标定摘要，运行模型 benchmark | 复核模型清单、挂载、test 结果和推理 tracelog | M2 gate |
| D11 | M3、M4 | 接入真实 RTSP 和状态机 | 联调心跳、MQTT、抓拍接口和反馈 | 真实事件第一条可追踪 |
| D12 | M3、M4 | 完成状态轨迹、冷却和解除，核对 frame/event tracelog | 完成统计、抓拍读取和留存清理，核对反馈 test 与结果索引 | M3、M4 gate |
| D13 | M5 | 复核真实状态和误报样本 | 完成看板、筛选、确认和冲突恢复 | 处置流程走通 |
| D14 | M5 | 提供故障片段和阈值边界 | 编写推流、Broker、反馈故障脚本 | 故障时间线格式冻结 |
| D15 | M5 | 复核撤防和重新布防 | 联调 WS 断线轮询和历史补查 | 撤防拦截通过 |
| D16 | M5 | 复核抓拍和事件对账 | 完成故障恢复记录和页面提示 | AC-006 至 AC-009 预审 |
| D17 | M5 | 复核全部 AC 证据、故障 benchmark 和链路 tracelog | 整理 beta 发布说明、test manifest 和失败对账 | M5 gate |
| D18 | M6 | 运行资源、延迟和消融 benchmark | 采集控制链、页面和故障视频，执行必需 test | 指标矩阵和 test manifest 冻结 |
| D19 | M6 | 复算指标并标注 N/A | 完成报告、旁白和源码包清单 | 报告初审和干净复现 |
| D20 | M6 | 复核实验与算法章节、benchmark 结果和 N/A 原因 | 复核工程章节、视频、tracelog 索引和发布说明 | M6 gate，双方签收 AC-013 |

### 5.1 每日执行规则

每天开始前确认当日输入和前置工作包，结束前保存命令、日志、摘要和阻塞项。阻塞超过一个工作日时，主责人启动已登记的降级路径并通知复核人。只有在前置产物和验收门槛都满足后，工作包才进入下一阶段。

### 5.2 Benchmark、test、tracelog 执行节奏

每个阶段先冻结 `benchmark_manifest` 和 `test_manifest`，再执行命令。执行器保存工作目录、shell、环境摘要、Git 提交、返回码和标准输出路径。关键事件统一写入 `artifacts/<run_id>/tracelog/`，使用 `frame_id`、`event_id`、`config_version` 和 `model_version` 进行关联。

| 时点 | 必做动作 | 产物 |
| --- | --- | --- |
| 阶段开始 | 复制上一阶段矩阵，登记输入、配置、模型和阈值版本 | `benchmarks/benchmark_manifest.json`、`tests/test_manifest.json` |
| 每次运行 | 通过统一命令入口执行，不手工改写结果 | `commands/`、`results.jsonl`、`tracelog/events.jsonl` |
| 阶段复核 | 主责和复核人使用同一命令检查返回码、期望和实际 | `review.md`、失败原因或 N/A 说明 |
| 阶段结束 | 锁定结果摘要，更新 KPI、AC 和路线图状态 | `summary.md`、`index.json`、变更记录链接 |

仓库中的 `scripts/run_benchmark.py` 负责命令级重复执行、耗时 P50/P95 和标准输出归档。`scripts/tracelog.py` 负责 JSONL 写入与校验。视觉、模型和资源采集器在后续工作包中复用同一格式。

## 6. 里程碑评审

| 评审点 | 时间 | 参加者 | 必看内容 | 通过条件 |
| --- | --- | --- | --- | --- |
| R0 | D2 | A+B | 工程骨架、接口、配置和当前缺口 | M0 证据齐全，视觉 ready=false 明确可见，三类 schema 可校验 |
| R1 | D5 | A+B | 输入清单、授权、标签、benchmark matrix 和双读回放 | AC-002 通过，测试集和必需 test 冻结 |
| R2 | D10 | A+B | 训练、导出、深度标定、模型 benchmark 和资源初测 | AC-003、AC-004 证据可复算，结果与 tracelog 可关联 |
| R3 | D12 | A+B | 真实视觉、状态机、反馈、抓拍和逐帧链路 | M3、M4 证据可追踪，失败可降级，test 结果完整 |
| R4 | D17 | A+B | 页面处置、故障演练、数据持久化和故障 benchmark | AC-006 至 AC-009 通过或有明确 N/A，恢复链路可对账 |
| R5 | D20 | A+B | 资源、消融、报告、视频、benchmark/test/tracelog 索引和干净复现 | AC-010 至 AC-013、KPI-009–011 和发布包签收 |

## 7. 变更控制

### 7.1 必须登记的变更

API 或 MQTT schema、事件字段、标签顺序、模型输入尺寸、预处理归一化、深度标定、阈值、状态机计数、容器地址、端口、存储期限和反馈状态枚举的变化都要登记。改动前写变更编号、提出人、原因、影响范围、回滚方式和受影响的 AC 或 KPI。

### 7.2 变更步骤

1. 在 [变更记录模板](change-log.md) 中填写编号和拟议内容，并把每次变更的证据链接到 artifacts/<run_id>/。
2. 主责人更新受影响的 RPD、技术调研、接口、运行手册或模型清单。
3. 复核人检查向后兼容性、配置版本和失败路径。
4. 重新运行受影响的 smoke、契约、模型、标定或故障测试。
5. 将新证据放入独立 run_id，并在 roadmap 和发布说明中更新状态。

配置写入始终携带当前 config_version。并发写入遇到 409 时，页面重新读取当前值，由操作者决定是否重试。视觉端只采用成功读取的完整版本，旧事件不得覆盖较新配置。

## 8. 证据归档

每次运行创建 artifacts/<run_id>/，目录至少包含以下内容。

| 目录 | 内容 |
| --- | --- |
| inputs | 输入文件清单、片段时间表、许可、哈希和设备信息 |
| config | 环境变量、Compose 解析摘要、模型与标定版本 |
| events | MQTT 原始载荷、状态机逐帧轨迹、数据库导出和对账 |
| benchmarks | 冻结矩阵、输入/配置/模型版本、results.csv、summary.md、目标与实测值 |
| tests | test_manifest、results.jsonl、命令、工作目录、shell、返回码、期望/实际、复核记录 |
| tracelog | JSONL、schema、index，以及 frame_id、event_id、config_version、model_version 的链路记录 |
| resources | CPU、内存、GPU、显存、FPS、延迟和容器状态 |
| metrics | 分类指标、FPR、召回、抖动、漏报、消融和统计脚本输出 |
| logs | 服务日志、故障时间线、恢复结果和反馈失败原因 |
| screenshots | 控制台、VLC、健康接口、任务管理器和关键错误画面 |
| commands | 精确命令、工作目录、shell、版本和返回码 |
| versions | Git 提交、镜像摘要、Python 依赖、模型哈希和系统信息 |

证据文件只放在本地 artifacts 或课程交付包中，不进入源码提交。源码包必须通过 .gitignore 排除模型权重、原始视频、数据库、抓拍、缓存、虚拟环境和编译产物。每项 AC、KPI 和工作包在签收表中记录至少一个证据路径和复算命令。

## 9. Windows 执行约定

运行手册中的命令如果使用 Git Bash 语法，PowerShell 执行时用等价写法。环境变量示例如下。

~~~powershell
$env:COMPOSE_PROJECT_NAME = 'depthops-review'
$env:RTSP_HOST_PORT = '18554'
$env:MQTT_HOST_PORT = '11883'
$env:CONTROL_API_HOST_PORT = '18000'
$env:VISION_HOST_PORT = '18001'
$env:WEB_PORT = '18081'
$env:GUARD_PREFIX = '172.28.43'
Test-NetConnection 127.0.0.1 -Port 18554
Test-NetConnection 127.0.0.1 -Port 11883
Test-NetConnection 127.0.0.1 -Port 18000
Test-NetConnection 127.0.0.1 -Port 18001
Test-NetConnection 127.0.0.1 -Port 18081
docker network ls
~~~

基础栈与 GPU 栈二选一。基础栈用于先验收控制链和 CPU 降级路径。

~~~powershell
docker compose config --quiet
docker compose up -d --build --wait
# 测试完成后停止基础栈
docker compose down
~~~

GPU 栈用于目标机上的 CUDA/ORT 验证。不要在基础栈仍运行时执行这一段。

~~~powershell
docker compose -f docker-compose.yml -f compose.gpu.yml config --quiet
docker compose -f docker-compose.yml -f compose.gpu.yml up -d --build --wait
# 测试完成后停止 GPU 栈
docker compose -f docker-compose.yml -f compose.gpu.yml down
~~~

验证完成后清理本次 PowerShell 会话中的变量。

~~~powershell
Remove-Item Env:COMPOSE_PROJECT_NAME, Env:RTSP_HOST_PORT, Env:MQTT_HOST_PORT, Env:CONTROL_API_HOST_PORT, Env:VISION_HOST_PORT, Env:WEB_PORT, Env:GUARD_PREFIX -ErrorAction SilentlyContinue
~~~

执行前先检查端口和子网是否空闲。已有 depthops-init 测试栈运行时，不执行会停止或删除它的命令。新验证项目必须设置独立的 COMPOSE_PROJECT_NAME、RTSP_HOST_PORT、MQTT_HOST_PORT、CONTROL_API_HOST_PORT、VISION_HOST_PORT、WEB_PORT 和 GUARD_PREFIX。验证结束后使用同一组变量执行 docker compose down，保留需要的命名卷并记录清理结果。

feedback-service 适配器只用于开发联调和真实反馈不可用时的故障降级。M4 和 M6 的最终课程发布仍必须核对虚拟形象动作与中文语音，未接入时将 FR-017 标为未达并保留原因与证据。

## 10. 风险登记

| 风险 | 预警信号 | 预防 | 降级 | 主责 | 复核 |
| --- | --- | --- | --- | --- | --- |
| GPU 与 ORT 兼容失败 | CUDA provider 不可用或模型加载报错 | 固定版本和启动日志 | CPU 推理、降低分辨率并单列性能 | A | B |
| 权重下载或许可失败 | SHA 不符或许可证缺失 | 模型清单和缓存核验 | 已核验备用模型，禁止未授权权重 | A | B |
| 数据缺类或授权不全 | 某类无片段或授权字段为空 | 先做索引和类别计数 | 缺失项写 N/A，工程验证使用已授权子集 | A | B |
| 端口或子网冲突 | Compose 网络或端口创建失败 | 启动前探测和隔离全部宿主端口变量 | 改 RTSP_HOST_PORT、MQTT_HOST_PORT、CONTROL_API_HOST_PORT、VISION_HOST_PORT、WEB_PORT 或 GUARD_PREFIX | B | A |
| 回放跨段串窗 | 时间戳回退后仍连续报警 | 片段重置和状态窗口清空 | 每段独立推流 | A | B |
| 配置竞争或重复投递 | 409、旧版本事件或重复告警 | 事务校验和唯一键 | 拒绝旧消息并记录原因 | B | A |
| 反馈不可用 | HTTP 超时或本地语音失败 | 超时、有限重试和失败日志 | feedback-service 适配器 | B | A |
| Benchmark 矩阵漂移或证据断链 | 输入、配置、模型版本未登记，事件无法关联 | 阶段开始冻结 manifest，统一 run_id 和 tracelog schema | 标记 N/A，保留断点和原始日志，禁止将该轮标成通过 | A+B | 双方 |
| 报告和长跑时间不足 | 证据缺失或章节空缺 | D17 冻结清单，D18 只做实测 | 先完成 AC 和证据，未测项写 N/A | A+B | 双方 |

## 11. Definition of Done

一个工作包只有同时满足以下条件才算完成。

- 交付物位于约定路径，能够通过正常入口运行或复算。
- 关联的 AC、KPI 或实验问题已经执行，并记录通过、失败或 N/A 原因。
- 输入、配置、版本、命令、日志和结果已经归档到独立 run_id。
- 主责人完成自检，复核人按同一命令复核并记录结果。
- 变更已经同步到 RPD、接口、运行手册、路线图或模型清单中的适用文档。
- 已知缺口、降级路径和回滚方式写入阶段发布说明。
- benchmark、test、tracelog 三类产物使用同一 run_id，字段完整，结果和失败原因可被复核。
- 关键事件能从输入帧或测试用例追到 event_id、SQLite、WS/feedback，或明确记录失败断点。

## 12. 发布前检查清单

### 技术检查

- [ ] 默认 Compose 和 GPU 覆盖文件解析通过。
- [ ] 端口、子网、项目名和命名卷已核对，未影响已有测试栈。
- [ ] 六容器健康状态、静态地址、MQTT 主题、RTSP TCP 和 WebSocket 均有证据。
- [ ] 视觉模型、深度模型、标定文件、输入尺寸、标签顺序和 SHA-256 已登记。
- [ ] 状态机轨迹包含撤防、升级、持续、解除、冷却和新告警候选。
- [ ] 抓拍、反馈、数据库和配置重启后保持一致，失败路径有原因码或日志。
- [ ] 30 分钟资源记录、延迟、FPR、召回、抖动和消融结果可复算。
- [ ] benchmark matrix 已冻结，所有必需用例均有目标、实测值、分母、状态和复测记录。
- [ ] test manifest 已冻结，每条必需测试均有命令、工作目录、shell、返回码、期望/实际、责任人和复核人。
- [ ] tracelog schema 和索引已归档，关键链路能够按 frame_id、event_id、config_version 和 model_version 对账。

### 课程交付检查

- [ ] 报告正文不少于 20 页，六章内容和参考资料完整。
- [ ] 第三章包含技术、维护、经济、隐私、许可和环境可持续性比较。
- [ ] 第六章单列技术能力、非技术能力、成员 A 心得与自评、成员 B 心得与自评。
- [ ] 真人配音演示按启动、回放、告警、处置、撤防、重启顺序录制。
- [ ] 源码包小于 500,000,000 字节，模型、原始视频、数据库和缓存未进入源码包。
- [ ] 依赖、镜像、模型许可、数据授权和离线复现说明齐全。
- [ ] 发布说明列出 commit 或 tag、证据目录、已知缺口和复现命令。

## 13. 交付清单

最终交付由以下文件和旁路材料组成。

1. 源码仓库和单个原子初始化提交。
2. RPD、技术栈调研、模型清单、路线图、项目计划、架构、接口和运行手册。
3. Compose 文件、环境模板、服务源码、推流脚本、测试脚本、benchmark runner、tracelog 校验器和健康检查。
4. 冻结的 benchmark matrix、test manifest、tracelog schema、执行命令和阶段结果索引。
5. 训练、导出、标定、实验和复算脚本，以及独立模型和数据许可清单。
6. 课程报告源文件和导出文件、演示视频、讲解稿、个人心得和自评。
7. 最终 artifacts 目录索引、AC/KPI 签收表、故障时间线、资源记录和已知缺口。

项目结束时回到 [路线图](roadmap.md) 更新阶段状态，回到 [RPD](../spec/rpd.md) 的发布检查更新证据链接，再执行完整校验和一次原子提交或明确的版本提交。

## 项目与仓库规范

项目章程、贡献流程和 GitHub 仓库治理规则统一维护在 [PROJECT.md](../PROJECT.md)、[CONTRIBUTING.md](../CONTRIBUTING.md) 和 [repository-governance.md](repository-governance.md)。这些文件补充分支、提交、PR、Issue、评审、版本、发布、责任人和 CI 规则。
