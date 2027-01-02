"""Prepare the non-commercial URFD camera-0 binary baseline. See docs/runbook.md."""

from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.dataset import sha256_file
from scripts.extract_features import WINDOW_SIZE, extract_video, save_npz


def extract_rgb(video, model, fps, cache):
    # The university's preview pairs depth (left) with synchronized RGB (right).
    with tempfile.TemporaryDirectory() as tmp:
        rgb = Path(tmp) / "rgb.mkv"
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-i",
                str(video),
                "-vf",
                "crop=iw/2:ih:iw/2:0",
                "-c:v",
                "ffv1",
                str(rgb),
            ],
            check=True,
        )
        result = extract_video(rgb, model, fps=fps)
        save_npz(result, cache)


def labeled_windows(cache, name, sync, labels, fps):
    with np.load(cache) as data:
        indices = data["frame_indices"]
        features = data["features"]
    windows = []
    for i in range(WINDOW_SIZE - 1, len(indices)):
        end = int(indices[i])
        start = i + 1 - WINDOW_SIZE
        if indices[start] != end - WINDOW_SIZE + 1 or indices[start] % 4:
            continue
        # All camera-0 previews are 30 FPS. CSV identifiers are one-based.
        frame = end * (30 // fps) + 1
        label = labels.get((name, frame))
        if frame not in sync or label not in (-1, 1):
            continue
        target = int(name.startswith("fall-") and label == 1)
        windows.append((features[start : i + 1], target, frame, sync[frame]))
    return windows


def split_recordings(records):
    rng = random.Random(42)
    splits = {"train": [], "val": [], "test": []}
    for positive in (True, False):
        groups = [
            (name, windows)
            for name, windows in records
            if windows and any(item[1] for item in windows) == positive
        ]
        if len(groups) < 3:
            raise ValueError("need at least three recordings per stratum")
        rng.shuffle(groups)
        hold = max(1, round(len(groups) * 0.15))
        splits["val"].extend(groups[:hold])
        splits["test"].extend(groups[hold : 2 * hold])
        splits["train"].extend(groups[2 * hold :])
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--model", type=Path, default=Path("models/pose_landmarker_lite.task")
    )
    parser.add_argument("--fps", type=int, choices=(5, 10), required=True)
    args = parser.parse_args()
    root, fps = args.root, args.fps
    raw = root / "raw"
    features = root / ("features" if fps == 5 else "features10")
    output = root / f"{fps}fps"
    output.mkdir(parents=True, exist_ok=True)
    labels = {}
    hashes = {}
    for kind in ("falls", "adls"):
        path = raw / f"urfall-cam0-{kind}.csv"
        hashes[path.name] = sha256_file(path)
        with path.open() as stream:
            for name, frame, label, *_ in csv.reader(stream):
                labels[name, int(frame)] = int(label)
    records = []
    names = [f"adl-{i:02}" for i in range(1, 41)] + [
        f"fall-{i:02}" for i in range(1, 31)
    ]
    for name in names:
        video = raw / f"{name}-cam0.mp4"
        timing = raw / f"{name}-data.csv"
        hashes[video.name] = sha256_file(video)
        hashes[timing.name] = sha256_file(timing)
        with timing.open() as stream:
            sync = {int(row[0]): int(row[1]) for row in csv.reader(stream)}
        cache = features / f"{name}.npz"
        extract_rgb(video, args.model, fps, cache)
        records.append((name, labeled_windows(cache, name, sync, labels, fps)))

    arrays = {}
    manifest = {
        "fps": fps,
        "seed": 42,
        "stride": 4,
        "excluded": [name for name, windows in records if not windows],
        "sha256": hashes,
        "model_sha256": sha256_file(args.model),
    }
    for split, groups in split_recordings(records).items():
        items = [item for _, windows in groups for item in windows]
        arrays[split + "_x"] = np.stack([item[0] for item in items])
        arrays[split + "_y"] = np.array([item[1] for item in items])
        manifest[split] = {
            name: [
                {"label": y, "frame": frame, "time_ms": time_ms}
                for _, y, frame, time_ms in windows
            ]
            for name, windows in groups
        }
        print(split, len(groups), np.bincount(arrays[split + "_y"], minlength=2))
    (output / "split.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    np.savez(output / "dataset.npz", **arrays)


if __name__ == "__main__":
    main()
