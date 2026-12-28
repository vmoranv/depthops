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
