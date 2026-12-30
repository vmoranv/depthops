# 基于单目深度与姿态识别的智能值守告警系统

面向实验室、机房和小型值守间的双人课程设计，目标硬件为单机 RTX 5060 Laptop 8GB。需求、算法、告警规则、13 条验收（AC-001 至 AC-013）、人员分工和六章报告安排见 [完整 RPD](spec/rpd.md)。

## 当前可运行范围

- 使用 FFmpeg 将本地循环 MP4 或 Windows 摄像头推送至 MediaMTX，通过 RTSP/TCP 分发。
- 从 Mosquitto 接收结构化事件，FastAPI 校验布防与配置版本，SQLite 幂等入库，通过 WebSocket 通知页面并调用反馈适配器。
- 在中文控制台布撤防、修改双阈值、筛选与翻页、确认告警。反馈适配器可查询最近一次指令。

当前已具备公开数据训练的四分类 ONNX 姿态头、Depth Anything V2 二维相对深度支路和 GPU RTSP/MQTT/SQLite/反馈联调。视觉服务在模型齐全时进入 `inference`，缺少现场标定时保留姿态与禁区支路并报告 `calibration_missing`。四分类测试宏 F1 为 0.4533，ONNX 标签一致率为 1.0。原 5.2 FPS 资源轮次达到 4.9028 FPS，低于 5 FPS 下限。随后以 6 FPS 配置完成 1800 秒复验，实测 5.5667 FPS，六容器零重启，事件无丢失，矩阵状态以 `benchmarks/frozen_matrix.json` 为准。现场远中近标定、真实摄像头切换和完整 intrusion 阳性仍是发布前门槛。

## 首次启动

需要 Docker Desktop Linux 容器与 Compose。检查脚本使用本机 Python 3.12+ 标准库。首次构建需要访问镜像仓库和 Python 包索引。

~~~bash
docker compose up -d --build --wait
docker compose port web-console 80
python scripts/smoke_test.py
~~~

浏览器打开第二条命令打印的地址。默认 [127.0.0.1:8080](http://127.0.0.1:8080)。本次本机联调因 8080 被占用，使用了 [127.0.0.1:18080](http://127.0.0.1:18080)。端口和子网可按[配置模板](.env.example)调整。直接访问 [API 文档](http://127.0.0.1:8000/docs) 和 [视觉健康状态](http://127.0.0.1:8001/health)。

在测试环境保持布防，执行以下命令可发送两次同一模拟事件，预期新增一条 HIGH 告警并触发反馈。

~~~bash
python scripts/smoke_test.py --publish
~~~

如有本地 MP4，安装 FFmpeg 后执行 `python scripts/push_video.py --file data/videos/sample.mp4`，在 VLC 通过 TCP 打开 `rtsp://127.0.0.1:8554/live`。停止服务执行 `docker compose down`，命名卷保留。

## 项目资料

| 文件 | 用途 |
| --- | --- |
| [需求与产品设计规格](spec/rpd.md) | 范围、验收口径、状态转移、实验方案、分工和报告映射 |
| [技术栈调研与选型](spec/tech-stack.md) | 多方案比较、来源、兼容性与本机验证范围 |
| [模型清单](spec/model-manifest.yaml) · [放置说明](models/README.md) | 上游来源、版本、SHA-256、张量形状与待训练项 |
| [架构](docs/architecture.md) · [接口契约](docs/api.md) | 容器关系、数据一致性、HTTP、WS 与 MQTT 示例 |
| [运行手册](docs/runbook.md) | 摄像头、回放、离线复现、GPU 与故障恢复 |
| [项目路线图](docs/roadmap.md) | M0–M6 阶段目标、证据门槛、依赖和发布节奏 |
| [项目执行计划](docs/project-plan.md) | 工作分解、20 个工作日安排、风险、变更和发布清单 |
| [项目变更记录](docs/change-log.md) | 影响契约、模型、标定和部署的变更编号与复测证据 |
| [Benchmark 基建](benchmarks/README.md) | 冻结测量矩阵、命令重复执行和 P50/P95 汇总 |
| [测试基建](tests/README.md) | 单元、契约、集成、回放、故障和长跑测试入口 |
| [Trace Log 基建](tracelog/README.md) | JSONL 事件格式、run_id 关联和链路校验 |

## 项目与仓库规范

- [项目章程](PROJECT.md) 说明项目边界、规范来源、工程入口和交付门槛。
- [贡献指南](CONTRIBUTING.md) 说明分支、提交、校验、证据和 Pull Request 要求。
- [GitHub 仓库治理](docs/repository-governance.md) 说明 Issue、PR、评审、标签、版本和发布规则。
- [安全与隐私](SECURITY.md) 说明敏感文件、漏洞报告和受控内网边界。
- [LICENSE](LICENSE) 说明源码的 MIT 许可证，模型、数据和第三方依赖仍按各自来源记录。
