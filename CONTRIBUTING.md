# 贡献指南

感谢参与《基于单目深度与姿态识别的智能值守告警系统》。项目的需求、接口和阶段门槛分别由 spec/rpd.md、docs/api.md 和 docs/roadmap.md 维护。

## 开发环境

- Windows 端使用 Docker Desktop Linux 引擎。
- Python 3.12 或 3.13，Node.js 20+，Docker Compose v2。
- 视觉模型、原始视频、数据库和抓拍文件保存在项目外部或被 .gitignore 排除的位置。
- 第一次运行前复制 .env.example 为本地 .env，不要提交 .env。

## 分支与提交

默认分支为 master。日常修改从最新 master 创建分支，使用以下前缀：

- feat/ 新功能
- fix/ 缺陷修复
- docs/ 文档和课程报告
- exp/ 数据、模型和实验
- test/ 测试与验证
- benchmark/ 性能和资源测量
- chore/ 工具、依赖和仓库维护

提交标题使用 Conventional Commits，例如 feat(vision): add temporal pose classifier、test(control): cover duplicate event delivery。正文说明影响范围、验证命令和关联的 AC/KPI。一个提交应保持单一目的，生成物和临时调试文件不得进入提交。

## 修改要求

- 需求、接口、阈值、模型、数据划分或证据字段变化时同步更新 RPD、API、roadmap、project plan 或 change log。
- 新增行为必须保留现有调用方依赖的接口和数据兼容性，必要时提供迁移或回滚说明。
- benchmark、test 和 tracelog 使用同一个 run_id，并关联 test_id、frame_id、event_id、config_version 和 model_version。
- 失败、跳过和 N/A 必须记录原因。测试通过不能替代真实运行态证据。
- 修改模型或数据时记录来源、版本、SHA-256、许可证、输入哈希和执行后端。

## 本地校验

首次克隆后安装 pre-commit 钩子；提交前会自动执行空白、JSON/YAML、大文件、密钥、ruff 与前端 JS 语法检查：

~~~bash
python -m pip install -r requirements.txt
pre-commit install
pre-commit run --all-files
~~~

提交前至少执行：

~~~bash
npm ci --prefix services/web-console
npm run check --prefix services/web-console
npm run build --prefix services/web-console
python -m compileall -q services scripts tests tracelog
python -m unittest discover -s tests -p "test_*.py"
ruff check .
ruff format --check .
node --check services/web-console/console.js
docker compose config --quiet
docker compose -f docker-compose.yml -f compose.gpu.yml config --quiet
git diff --check
~~~

需要运行阶段验证时，按 docs/runbook.md 启动隔离 Compose 项目，并将结果写入 artifacts/<run_id>/。Docker runtime smoke 受宿主 Docker 引擎影响，CI 只做静态 Compose 解析，运行态结果需要在项目证据中单独归档。

## 文件边界

禁止提交以下内容：.env 和密钥、模型权重、原始视频、数据库文件、抓拍图片、artifacts/、缓存、编译产物和包含个人信息的日志。源码许可证以根目录 LICENSE 为准，模型与数据上游许可证写入 spec/model-manifest.yaml 或对应实验记录。MIT 许可不自动覆盖第三方模型、数据、字体、依赖或用户提供的素材。

## Pull Request

Pull Request 应说明目的、范围、AC/KPI、兼容性、回滚方式、校验命令、实际结果、run_id 和证据路径。界面、告警反馈或运行状态变化应附截图、日志或复现实验说明。涉及模型、数据和外部依赖时附来源和许可证信息。

提交前确认：

- [ ] 变更范围与 RPD、roadmap 或 project plan 已同步
- [ ] 本地检查已执行并填写实际结果
- [ ] benchmark/test/tracelog 证据已关联，或说明为什么当前阶段不适用
- [ ] 没有提交密钥、权重、原始视频、数据库或运行产物
- [ ] 已指定复核人，并说明兼容性和回滚方案

仓库治理、标签、合并和发布规则见 docs/repository-governance.md。
