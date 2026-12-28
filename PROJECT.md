# 项目章程

## 项目身份

项目名称为《基于单目深度与姿态识别的智能值守告警系统》。项目面向实验室、机房和小型值守间的单机安全值守场景，在 Windows 笔记本、Docker Desktop Linux 引擎和 RTX 5060 Laptop 8GB 约束下完成可复现的感知、传输、识别、告警与反馈闭环。

系统采用感、传、知、控四层架构。摄像头或本地 MP4 通过 FFmpeg 推送到 MediaMTX，RTSP 负责视频分发，视觉服务负责姿态与单目深度推理，MQTT 传递结构化事件，控制 API 使用 SQLite 持久化，Web 控制台负责处置，反馈播报服务负责虚拟形象状态和语音反馈。

## 项目边界

- 当前固定单机位 cam01，支持笔记本摄像头和本地 MP4 回放。
- 目标行为类别为 normal、bend、fall、intrusion。
- 视觉推理采用姿态特征时序分类与相对单目深度近距判定的双支路设计。
- 源码包不包含模型权重、原始视频、数据库、抓拍图、运行产物和本地环境文件。
- 运行、实验和课程报告证据统一写入 artifacts/<run_id>/，由 benchmark、test 和 tracelog 共享关联字段。
- 真实模型、现场标定、抓拍和虚拟形象动作接入按 roadmap 的 M1–M6 阶段推进。M0 的 bootstrap-stub 状态不代表真实视觉能力已经完成。

## 规范来源

需求、验收标准和指标以 RPD 为最高依据。服务边界与接口以架构文档和 API 契约为依据，阶段门槛以 roadmap 和 project plan 为依据，GitHub 协作规则以仓库治理规范和 CONTRIBUTING 为依据。

冲突处理遵循需求优先、接口优先、证据可追溯和变更可回滚的顺序。需要改变 RPD、接口、模型、阈值、数据划分或证据格式时，先登记 docs/change-log.md，再提交代码和复测证据。

## 工程入口

在仓库根目录执行以下检查：

~~~bash
python -m compileall -q services scripts tests tracelog
python -m unittest discover -s tests -p "test_*.py"
ruff check .
ruff format --check .
node --check services/web-console/console.js
docker compose config --quiet
docker compose -f docker-compose.yml -f compose.gpu.yml config --quiet
~~~

运行时操作见 docs/runbook.md。完整 benchmark、test 和 tracelog 入口见 benchmarks/README.md、tests/README.md 和 tracelog/README.md。

## 交付门槛

一个阶段只有在对应 AC/KPI、代码或文档变更、命令、实际结果、复核人和 artifacts/<run_id>/ 证据都可追溯时才能标记完成。分母为零、样本缺失或指标未定义时可以使用 N/A，但必须写明原因和补测安排。

M0–M6 的最终交付包括可启动的 Compose 工程、模型与数据清单、测试与 benchmark 结果、tracelog 关联、课程报告、演示视频、许可证说明和双人复核记录。

## 协作入口

- 贡献指南：CONTRIBUTING.md
- GitHub 仓库治理：docs/repository-governance.md
- 项目执行计划：docs/project-plan.md
- 变更记录：docs/change-log.md
