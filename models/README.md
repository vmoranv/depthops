# 模型目录

Compose 将此目录只读挂载到 `vision-service` 的 `/models`。M0 仅提供探活、指标和状态接口。实际接入按 [RPD 第 8 节](../spec/rpd.md) 实施。

1. 按[模型清单](../spec/model-manifest.yaml)的 `source` 和 `file` 取得姿态任务文件、社区导出的相对深度动态 ONNX。核对文件长度与 SHA-256。清单中的预训练校验值来自本次读取的文件。
2. 用项目数据训练 `pose_temporal_head.onnx`，记录数据版本、权重摘要、许可、类序、采样频率和验证结果。清单中 `null` 表示待实测或待登记。
3. 给实际机位创建区域和标定记录，绑定镜头、分辨率、ROI 算法和模型版本。权重与标定分开交付。

在仓库根目录用 Git Bash 核对已准备的文件。

~~~bash
sha256sum models/pose_landmarker_lite.task models/depth_anything_v2_vits_dynamic.onnx
~~~
