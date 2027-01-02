# 模型目录

Compose 将此目录只读挂载到 `vision-service` 的 `/models`。M0 仅提供探活、指标和状态接口。实际接入按 [RPD 第 8 节](../spec/rpd.md) 实施。

1. 按[模型清单](../spec/model-manifest.yaml)的 `source` 和 `file` 从外部或本地 artifacts 取得姿态任务文件、社区导出的相对深度动态 ONNX。模型文件被 `.gitignore` 排除，干净检出只包含本说明文件。核对文件长度与 SHA-256，清单中的校验值来自已验证的外部文件。
2. `pose_temporal_head.onnx` 已由 OF-Syn、GMDCSA24 和 URFall 混合数据训练，训练产物作为外部 artifact 注入此目录。清单记录其数据摘要、权重摘要、类序、采样频率和验证结果。混合来源的授权条款按各数据源分别核对。
3. 给实际机位创建区域和标定记录，绑定镜头、分辨率、ROI 算法和模型版本。权重与标定分开交付。

4. 现场标定仍需按实际机位创建。公开 TUM 标定文件只用于独立验证，不应直接作为摄像头生产配置。

在仓库根目录用 Git Bash 核对已准备的文件。

~~~bash
sha256sum models/pose_landmarker_lite.task models/depth_anything_v2_vits_dynamic.onnx models/pose_temporal_head.onnx
~~~
