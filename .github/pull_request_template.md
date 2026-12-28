## 变更目的

<!-- 说明问题、目标和用户可见结果。 -->

## 变更范围

- 影响模块：
- 关联 Issue：
- 关联 AC/KPI：
- 是否涉及 RPD、API、roadmap、project plan 或 change log：

## 验证证据

| 命令或实验 | 实际结果 | run_id / 证据路径 |
| --- | --- | --- |
|  |  |  |

## 兼容性与回滚

- 数据、接口、配置或模型兼容性：
- 回滚提交、配置或模型版本：
- 失败、跳过或 N/A 原因：

## 模型、数据和隐私

- [ ] 未提交 .env、密钥、权重、原始视频、数据库、抓拍图或 artifacts/
- [ ] 模型、数据和外部依赖的来源与许可证已记录
- [ ] 日志和截图已脱敏

## 检查清单

- [ ] python -m compileall -q services scripts tests tracelog
- [ ] python -m unittest discover -s tests -p "test_*.py"
- [ ] ruff check .
- [ ] ruff format --check .
- [ ] node --check services/web-console/console.js
- [ ] docker compose config --quiet
- [ ] docker compose -f docker-compose.yml -f compose.gpu.yml config --quiet
- [ ] git diff --check
- [ ] 已指定复核人
