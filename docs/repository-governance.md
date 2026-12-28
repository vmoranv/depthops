# GitHub 仓库治理规范

## 目的

本文件定义项目在 GitHub 上的分支、提交、评审、Issue、发布和证据规则。它与项目章程、贡献指南、RPD 和项目执行计划一起构成项目级规范。

## 仓库结构

| 路径 | 责任 |
| --- | --- |
| spec/ | 需求、技术选型和模型清单 |
| services/ | 容器服务和运行时实现 |
| scripts/ | 推流、smoke、benchmark、test 和 tracelog 工具 |
| tests/ | 自动化测试清单和测试实现 |
| benchmarks/ | benchmark 说明和指标口径 |
| tracelog/ | 事件日志 schema 和使用说明 |
| docs/ | 架构、API、运行手册、路线图、计划和变更记录 |
| .github/ | CI、Issue/PR 模板和代码责任人 |

## 分支和提交

master 是默认分支。功能、缺陷、文档、实验、测试、benchmark 和维护工作使用 feat/、fix/、docs/、exp/、test/、benchmark/、chore/ 前缀的短分支。默认采用 Pull Request 合并，保护分支禁止直接推送和强制推送。

提交标题采用 Conventional Commits。推荐类型包括 feat、fix、docs、test、benchmark、refactor、ci 和 chore。涉及需求、接口、模型、阈值或证据格式的提交应同时更新对应文档和 docs/change-log.md。

## Pull Request 和评审

- PR 必须填写 .github/pull_request_template.md。
- 至少一名复核人确认代码、文档、实验口径和证据路径。
- CI 必须通过。Docker runtime smoke 由于依赖宿主引擎，作为项目证据运行，不作为 GitHub CI 的硬依赖。
- 合并前检查 git diff --check、敏感文件边界、接口兼容性、回滚路径和许可证记录。
- 默认使用 squash merge，合并后的标题继续遵守 Conventional Commits。

## Issue 与标签

Issue 模板区分缺陷、功能请求和实验记录。建议使用以下标签：

- 类型：type:bug、type:feature、type:docs、type:experiment
- 范围：area:vision、area:control、area:infra、area:web、area:benchmark
- 优先级：priority:P0、priority:P1、priority:P2
- 状态：status:blocked

实验 Issue 必须包含数据集、模型版本、配置版本、指标定义、分母、执行命令和 run_id。缺少样本或分母为零时记录 N/A 原因和后续补测安排。

## 版本和发布

版本使用 vMAJOR.MINOR.PATCH tag。当前课程工程可从 v0.1.0 开始，M0、M3、M5 和 M6 可在对应证据齐备后发布预览版本或课程交付版本。Release notes 至少包含：

- commit 和 tag
- 运行命令与环境
- artifacts/<run_id>/ 证据路径
- 依赖、模型和数据许可证
- 已知缺口、失败项和 N/A 原因

发布前检查 project plan 的发布清单，并确认工作区干净。模型权重、原始视频、数据库、抓拍和运行产物继续保留在仓库之外。

## CI 和责任人

.github/workflows/ci.yml 执行 Python 编译、单元测试、Ruff、Web 控制台语法、Compose 配置和 JSON schema 校验。.github/CODEOWNERS 记录当前仓库所有者和目录复核责任，团队成员确定后应补充对应 GitHub 账号。

## 许可证

源码使用根目录 LICENSE 中的 MIT 许可证。模型、数据集、字体、依赖和用户提供的素材继续遵循各自的上游许可证与使用条件，不能因为源码采用 MIT 就自动获得相同授权。

## 变更和例外

需要改变分支、提交、证据、标签、发布或权限规则时，先提交治理文档变更并记录 docs/change-log.md。临时例外必须写明范围、负责人、到期时间、复核方式和回滚路径，不得用口头约定替代仓库记录。
