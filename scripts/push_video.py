"""Publish a local loop or a Windows camera to the guard RTSP path."""

import argparse
import os
import shutil
import subprocess
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="将本地视频或 Windows 摄像头推送至 RTSP"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", type=Path, help="循环回放的视频文件")
    source.add_argument("--camera", help="DirectShow 视频设备名")
    rtsp_port = os.environ.get("RTSP_HOST_PORT", "8554")
    parser.add_argument("--url", default=f"rtsp://127.0.0.1:{rtsp_port}/live")
    args = parser.parse_args()

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        parser.error("请将 FFmpeg 加入 PATH")
    if args.file is not None:
        if not args.file.is_file():
            parser.error(f"文件不存在 {args.file}")
        source_args = ["-re", "-stream_loop", "-1", "-i", str(args.file.resolve())]
    else:
        source_args = ["-f", "dshow", "-i", f"video={args.camera}"]

    command = [ffmpeg, "-hide_banner", "-loglevel", "warning", *source_args]
    command += ["-map", "0:v:0", "-an", "-c:v", "libx264", "-preset", "veryfast"]
    command += ["-pix_fmt", "yuv420p", "-tune", "zerolatency", "-g", "30"]
    command += ["-f", "rtsp", "-rtsp_transport", "tcp", args.url]
    try:
        return subprocess.run(command).returncode
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
