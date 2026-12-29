"""Publish a local loop, a Windows camera or eval segments to the guard RTSP path."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path


def build_ffmpeg_command(
    *, ffmpeg, url, file=None, camera=None, segments=None, once=False
):
    if sum(value is not None for value in (file, camera, segments)) != 1:
        raise ValueError("file、camera、segments 必须且只能指定一个")
    if segments is not None:
        if isinstance(segments, (str, Path)) or not segments:
            raise ValueError("segments 必须是非空路径数组")
        return [
            build_ffmpeg_command(ffmpeg=ffmpeg, url=url, file=Path(segment), once=True)
            for segment in segments
        ]
    if file is not None:
        source_args = ["-re"]
        if not once:
            source_args += ["-stream_loop", "-1"]
        source_args += ["-i", str(Path(file).resolve())]
    else:
        source_args = ["-f", "dshow", "-i", f"video={camera}"]
    command = [ffmpeg, "-hide_banner", "-loglevel", "warning", *source_args]
    command += ["-map", "0:v:0", "-an", "-c:v", "libx264", "-preset", "veryfast"]
    command += ["-pix_fmt", "yuv420p", "-tune", "zerolatency", "-g", "30"]
    command += ["-f", "rtsp", "-rtsp_transport", "tcp", url]
    return command


def load_segments(path: Path) -> list[str]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取片段清单 {path}: {exc}") from exc
    if isinstance(value, dict):
        value = value.get("segments")
    if not isinstance(value, list) or not value:
        raise ValueError('片段清单必须是非空 JSON 数组或 {"segments": [...]}')
    if not all(isinstance(item, str) and item for item in value):
        raise ValueError("片段清单元素必须是非空字符串路径")
    return value


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="将本地视频、Windows 摄像头或评测片段推送至 RTSP"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", type=Path, help="循环回放的视频文件")
    source.add_argument("--camera", help="DirectShow 视频设备名")
    source.add_argument("--segments", type=Path, help="按顺序各推一次的片段 JSON")
    parser.add_argument("--once", action="store_true", help="--file 只推送一次不循环")
    rtsp_port = os.environ.get("RTSP_HOST_PORT", "8554")
    parser.add_argument("--url", default=f"rtsp://127.0.0.1:{rtsp_port}/live")
    args = parser.parse_args(argv)

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        parser.error("请将 FFmpeg 加入 PATH")
    if args.segments is not None:
        try:
            segments = load_segments(args.segments)
        except ValueError as exc:
            parser.error(str(exc))
        commands = build_ffmpeg_command(ffmpeg=ffmpeg, url=args.url, segments=segments)
        failed = False
        for index, command in enumerate(commands):
            print(f"segment_start {index} {segments[index]}", flush=True)
            try:
                returncode = subprocess.run(command).returncode
            except KeyboardInterrupt:
                return 130
            print(f"segment_end {index} {returncode}", flush=True)
            failed = failed or returncode != 0
        return 1 if failed else 0
    if args.file is not None:
        if not args.file.is_file():
            parser.error(f"文件不存在 {args.file}")
    command = build_ffmpeg_command(
        ffmpeg=ffmpeg,
        url=args.url,
        file=args.file,
        camera=args.camera,
        once=args.once,
    )
    try:
        return subprocess.run(command).returncode
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
