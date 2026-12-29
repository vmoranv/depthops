# 项目变更记录

本文件记录影响接口、模型、标定、状态机、部署或验收口径的变更。每条记录使用递增编号，例如 CHG-001。实验产生的日志、图表和截图放在 artifacts/<run_id>/，本文件只保留摘要和链接。

## 记录模板

| 字段 | 内容 |
| --- | --- |
| 变更编号 | CHG-xxx |
| 提出日期和人员 | YYYY-MM-DD，姓名 |
| 主责与复核 | 成员 A 或成员 B，复核人 |
| 影响对象 | RPD、API、MQTT、模型、标定、Compose、前端或运行手册 |
| 变更原因 | 触发问题、实验结论或课程要求 |
| 变更内容 | 修改前后行为和配置 |
| 兼容性影响 | 受影响的调用方、数据或历史记录 |
| 回滚方式 | 可恢复到的提交、配置或模型版本 |
| 受影响的 AC/KPI | 需要重跑的验收或指标 |
| 复测命令和证据 | 命令、返回码、artifacts/<run_id>/ 相对路径 |
| 状态 | proposed、accepted、verified 或 rejected |
| 签收日期 | YYYY-MM-DD |

## 当前记录

| 变更编号 | 日期 | 摘要 | 影响对象 | 复测证据 | 状态 |
| --- | --- | --- | --- | --- | --- |
| CHG-001 | 2026-12-28 | 初始化六容器工程骨架，补充 M0–M6 路线图和项目执行计划 | Compose、文档、控制链 | 待归档到 artifacts/<run_id>/ | accepted |
| CHG-002 | 2026-12-28 | 宿主 RTSP、MQTT、控制 API、视觉和 Web 端口全部参数化，支持隔离项目并行验证 | Compose、环境模板、推流与 smoke 脚本 | 待归档到 artifacts/<run_id>/ | accepted |
| CHG-003 | 2026-12-28 | 增加 benchmark、test、tracelog 基建，统一 run_id、环境与实验元数据、测试跳过记录、证据目录和关键事件链路 | RPD、路线图、项目计划、脚本和测试入口 | 待归档到 artifacts/<run_id>/{benchmarks,tests,tracelog}/ | accepted |
| CHG-004 | 2026-12-29 | A 数据/训练/标定流水线与输入回放工具：数据索引、输入清单、特征提取、训练导出、深度标定、模型基准、片段推流与 A 冻结矩阵 | RPD、模型清单、运行手册、benchmark 与测试入口、脚本 | artifacts/role-a-unit-20261229/tests/、artifacts/role-a-synthetic/ | accepted |
| CHG-005 | 2026-12-29 | 视觉运行时接入与无模型降级：特征、深度、状态机、配置缓存、抓拍、RTSP 采集、推理、MQTT 发布和后台线程 | 视觉服务、运行手册、架构、测试清单 | artifacts/role-a-unit-20261229/tests/、artifacts/role-a-synthetic/benchmarks/pose-synthetic.json | accepted |

### CHG-004 A 数据/训练/标定流水线与输入回放工具

| 字段 | 内容 |
| --- | --- |
| 变更编号 | CHG-004 |
| 提出日期和人员 | 2026-12-29，成员 A |
| 主责与复核 | 成员 A，复核人 B（尚未签收） |
| 影响对象 | `scripts/dataset.py`、`scripts/input_manifest.py`、`scripts/extract_features.py`、`scripts/train_pose.py`、`scripts/calibrate_depth.py`、`scripts/model_benchmark.py`、`scripts/push_video.py`、`benchmarks/frozen_matrix.json`、运行手册、测试清单 |
| 变更原因 | 落实 RPD FR-004 至 FR-008、FR-020 的数据、特征、训练、导出、标定和复跑入口，并补齐 A 主责冻结用例与可回放输入工具 |
| 变更内容 | 新增分组数据索引校验/切分/哈希；新增授权输入清单构建/校验；新增 102 维关键点特征缓存；新增 1D-CNN 与 MLP 训练、早停、指标输出和 opset 17 ONNX 导出校验；新增深度预处理、ROI 打分、锚点标定和标定文件校验；新增 ONNX Runtime 模型 P50/P95 基准；`push_video.py` 新增 `--once` 和 `--segments`；冻结 6 条 A 主责用例，全部保持 pending/measured null |
| 兼容性影响 | 新增脚本和测试不改变现有 API/MQTT 契约；`push_video.py` 原有 `--file` 循环和 `--camera` 行为保持默认不变；`tests/test_manifest.json` 在既有 `unit-tracelog` 后追加 A 主责单元测试，不删除原条目 |
| 回滚方式 | 回退到 CHG-003 对应提交并移除新增脚本、`benchmarks/frozen_matrix.json` 及 A 主责测试条目；真实模型清单和数据库无变更 |
| 受影响的 AC/KPI | AC-002、AC-003、AC-004、AC-005、AC-010、AC-013；KPI-007、KPI-009、KPI-010 |
| 复测命令和证据 | `python -m unittest discover -s tests -p "test_*.py" -v`（85 项通过）；`python scripts/run_tests.py --manifest tests/test_manifest.json --run-id role-a-unit-20261229`（10/10 PASS）；`python scripts/train_pose.py --synthetic-smoke --epochs 2 --export-onnx --output-dir artifacts/role-a-synthetic/models/pose`（合成 smoke，导出最大绝对误差 3.3527612686157227e-08，标签一致率 1.0）；`python scripts/model_benchmark.py --model artifacts/role-a-synthetic/models/pose/pose.onnx --kind pose --runs 10 --output artifacts/role-a-synthetic/benchmarks/pose-synthetic.json`（合成小模型 CPU P95 0.0214 ms）。证据路径：`artifacts/role-a-unit-20261229/tests/`、`artifacts/role-a-synthetic/models/pose/`、`artifacts/role-a-synthetic/benchmarks/pose-synthetic.json` |
| 状态 | accepted |
| 签收日期 | 待复核人 B 签收 |

### CHG-005 视觉运行时接入与无模型降级

| 字段 | 内容 |
| --- | --- |
| 变更编号 | CHG-005 |
| 提出日期和人员 | 2026-12-29，成员 A |
| 主责与复核 | 成员 A，复核人 B（尚未签收） |
| 影响对象 | `services/vision-service/src/{features,depth,state_machine,config_client,snapshot,capture,inference,publisher,pipeline,main}.py`、视觉容器依赖、运行手册、架构、测试清单 |
| 变更原因 | 落实 RPD FR-003 至 FR-010、FR-012、FR-016、FR-018，把特征、深度、状态机、抓拍、配置同步、MQTT 发布和后台线程接入视觉服务，同时保证缺少模型时明确降级 |
| 变更内容 | 视觉服务启动时检查四个模型文件和四个运行依赖；缺失时保持 `bootstrap-stub`、`ready=false` 并返回 `degraded_reason`，模型齐全时启动 RTSP 采集、推理、状态机、抓拍和 MQTT 发布线程；配置 2 秒轮询、6 秒过期，版本变化清空判定历史；状态机实现双阈值、连续计数、升级、解除、冷却和撤防/过期清空；抓拍采用临时文件加原子改名，失败仍发布事件并记录原因 |
| 兼容性影响 | `/health`、`/healthz`、`/metrics`、`/api/state` 字段保持向后兼容，无模型时继续返回 `ready=false`；MQTT 事件和心跳字段按 RPD 契约输出；不修改控制 API 数据库写入逻辑，控制事务仍由成员 B 负责 |
| 回滚方式 | 回退 `services/vision-service/src/main.py` 至 CHG-003 的 stub 实现，移除新增运行时模块和依赖变更；保留 `models/` 只读挂载与现有 Compose 配置 |
| 受影响的 AC/KPI | AC-002、AC-005、AC-006、AC-009、AC-010、AC-013；KPI-001、KPI-002、KPI-003、KPI-004、KPI-005、KPI-006、KPI-010、KPI-011 |
| 复测命令和证据 | `python -m unittest discover -s tests -p "test_*.py" -v`（85 项通过）；`python scripts/run_tests.py --manifest tests/test_manifest.json --run-id role-a-unit-20261229`（10/10 PASS）；`ruff check .`（通过）。证据路径：`artifacts/role-a-unit-20261229/tests/`、`artifacts/role-a-unit-20261229/tracelog/events.jsonl` |
| 状态 | accepted |
| 签收日期 | 待复核人 B 签收 |
