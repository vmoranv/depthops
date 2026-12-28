# 本机运行与复核手册

以下命令默认在仓库根目录的 Git Bash 执行。Windows PowerShell 的等价写法见第 2 节。准备 Docker Desktop 的 WSL2 Linux 引擎和支持 `up --wait` 的 Compose。检查与推流脚本只用 Python 标准库，建议 Python 3.12 或 3.13。视频测试另需 PATH 中的 FFmpeg、ffprobe 和可选的 VLC。

## 1. 启动

首次构建需要获取基础镜像和 Python 包。仓库已有默认值。新机器可按 [.env.example](../.env.example) 创建本地 `.env`，已有配置按需编辑。8080 冲突时写入 `WEB_PORT=18080`，子网冲突时可用 `GUARD_PREFIX=172.28.42` 生成 `172.28.42.0/24`，先确认拟用网段空闲。

~~~bash
docker compose config --quiet
docker compose up -d --build --wait
docker compose ps
docker compose port web-console 80
python scripts/smoke_test.py
python -m unittest discover -s tests -p "test_*.py" -v
~~~

预期六个容器 healthy。按 `docker compose port` 打印的地址访问控制台，例如 [本机 18080](http://127.0.0.1:18080) 或 [模板默认 8080](http://127.0.0.1:8080)。`/api/health` 中 `mqtt_connected=true`。视觉探针返回 `bootstrap-stub`，处理帧数为 0。仅模拟联调时无需下载模型。并行项目必须同时设置 RTSP_HOST_PORT、MQTT_HOST_PORT、CONTROL_API_HOST_PORT、VISION_HOST_PORT、WEB_PORT 和 GUARD_PREFIX。

## 2. 验证告警和反馈

打开控制台后，在已布防的本地测试环境执行下列命令。`--publish` 将同一模拟倒地事件以 QoS 1 发送两次，留下一条带 `smoke-` 设备前缀的真实数据库记录，并触发一次反馈。脚本从 Compose 获取 Web 端口，调用 Broker 镜像中的命令行客户端。

~~~bash
python scripts/smoke_test.py --publish
python scripts/run_benchmark.py --name smoke --stage M0 --repeat 3 -- python scripts/smoke_test.py
docker compose exec -T control-api python -c 'from urllib.request import urlopen; print(urlopen("http://feedback-service:9000/api/feedback/state").read().decode())'
~~~

核对同一 `event_id`、HIGH 提醒和适配器 ALERT。点击确认，重启控制服务再刷新，确认记录仍为已处理。撤防后脚本会主动退出。要验证消费者端撤防拦截，可在撤防时通过 Broker 重投[事件示例](api.md)，将示例版本替换为最新值，再检查没有新增记录。

若需要隔离实验数据，保留当前项目运行并在新的 PowerShell 终端设置独立项目名、全部宿主端口和 Docker 子网。RTSP、MQTT、控制 API、视觉 API 和 Web 端口都要一起设置，不能只修改 WEB_PORT。启动前确认端口与网段空闲，结束后使用同一组变量执行停止命令。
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
docker compose config --quiet
docker compose up -d --build --wait
python scripts/smoke_test.py
docker compose down
Remove-Item Env:COMPOSE_PROJECT_NAME, Env:RTSP_HOST_PORT, Env:MQTT_HOST_PORT, Env:CONTROL_API_HOST_PORT, Env:VISION_HOST_PORT, Env:WEB_PORT, Env:GUARD_PREFIX -ErrorAction SilentlyContinue
~~~

## 3. RTSP 文件回放或摄像头

将授权 MP4 放在 `data/videos/sample.mp4`。在单独的终端选择一种输入，Ctrl+C 停止发布。换源后复用 `live`。`VISION_INPUT_MODE` 用于标注来源，可设为 `file` 或 `camera`。

~~~bash
python scripts/push_video.py --file data/videos/sample.mp4
~~~

Windows 摄像头使用 DirectShow，先列设备，再将示例名称替换为实际名称。FFmpeg 列设备后退出属于正常行为。

~~~bash
ffmpeg -hide_banner -list_devices true -f dshow -i dummy
python scripts/push_video.py --camera "Integrated Camera"
~~~

另开终端检查 H.264 视频。默认项目让 VLC 打开 `rtsp://127.0.0.1:8554/live` 并启用 RTSP over TCP。隔离项目使用 RTSP_HOST_PORT 对应的宿主端口，例如 `rtsp://127.0.0.1:18554/live`。容器内订阅者始终使用 `rtsp://media-server:8554/live`。当前测试覆盖推流和分发，M3 才由视觉服务消费流并产生识别事件。

~~~bash
ffprobe -v error -rtsp_transport tcp -show_entries stream=codec_name,width,height -of json rtsp://127.0.0.1:8554/live
docker compose logs --since 2m media-server
~~~

## 4. GPU 和离线复现

宿主 NVIDIA 驱动与 WSL2 GPU 可用后，用相同项目名应用 GPU 覆盖配置，检查运行中容器。

~~~bash
docker compose -f docker-compose.yml -f compose.gpu.yml config --quiet
docker compose -f docker-compose.yml -f compose.gpu.yml up -d --build --wait
docker compose exec -T vision-service nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
~~~

恢复基础配置可重新执行 `docker compose up -d --wait`。GPU 设备可见后，M2 还需安装匹配的 ORT 及运行库、记录实际 provider 和模型性能。模型位置见[准备说明](../models/README.md)。

离线演示前先在线构建同名项目，保留本机镜像，准备本地视频和独立模型包。在缓存完整的机器执行 `docker compose up -d --no-build --pull never --wait`。跨机器时需另行携带对应架构与项目名的镜像归档。模型、镜像和测试录像均独立于源码压缩包。

## 5. 故障排查与停止

| 现象 | 检查和恢复 |
| --- | --- |
| Docker 连接失败 | `docker version` 核对 Server，切换 Docker Desktop 到 Linux 容器并启动 WSL2 引擎 |
| 网络或端口冲突 | 查 `docker compose ps` 和本机占用，按第 1 节修改 `.env`。改网段前先执行 `docker compose down` |
| 配置修改未生效 | `.env` 中的阈值只在首次建库写入。运行中通过控制台或 API 修改，409 时重读配置 |
| 设备列表为空 | 查看视觉模式、主题前缀和心跳。M0 没有生产端，模拟事件只生成告警记录 |
| 无告警 | 核对布防、配置版本、事件 UUID、设备与 topic、`mqtt_connected` 和 `docker compose logs --since 2m control-api` |
| 反馈不可用 | 默认检查 `feedback-service`。真实宿主服务使用 `FEEDBACK_URL=http://host.docker.internal:9000` 并重建控制容器。失败保留告警和反馈日志 |
| RTSP 无法播放 | 检查文件路径、FFmpeg 是否在运行、TCP 传输和 `live` 路径。媒体健康探针可在无人推流时通过 |

~~~bash
docker compose logs --since 2m
docker compose down
~~~

常规停止保留数据库、抓拍和 Broker 命名卷。重启时使用原项目名和相同卷配置。
