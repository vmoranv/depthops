"""Build a binary pose dataset from OmniFall OF-Syn or cross-subject GMDCSA24."""

import argparse
import csv
import hashlib
import json
import random
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.dataset import sha256_file
from scripts.extract_features import WINDOW_SIZE, extract_video

SPLITS = ("train", "val", "test")


def load_annotations(root, staged=False):
    splits = {}
    subjects = {}
    split_dir = root / ("splits/cs/gmdcsa24" if staged else "splits/syn/random")
    labels = root / ("labels/GMDCSA24.csv" if staged else "labels/of-syn.csv")
    for split in SPLITS:
        split_path = split_dir / f"{split}.csv"
        with split_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                key = row["path"]
                if key in splits:
                    raise ValueError(f"duplicate recording: {key}")
                if staged and subjects.setdefault(key.split("/")[0], split) != split:
                    raise ValueError(f"subject appears in multiple splits: {key}")
                splits[key] = split
    segments = defaultdict(list)
    with labels.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            start, end = float(row["start"]), float(row["end"])
            label = int(row["label"])
            if not 0 <= start <= end < float("inf") or label not in range(16):
                raise ValueError(f"invalid segment: {row}")
            # OF-Syn includes empty annotations at the end of four videos.
            if start == end:
                continue
            segments[row["path"]].append((start, end, label))
    if splits.keys() != segments.keys():
        raise ValueError("split and segment paths disagree")
    return splits, segments


def sample_paths(splits, segments, limit):
    groups = defaultdict(list)
    for key, split in splits.items():
        event = any(label in (1, 2) for _, _, label in segments[key])
        groups[split, event].append(key)
    rng = random.Random(42)
    selected = []
    for (split, _), keys in groups.items():
        rng.shuffle(keys)
        size = limit if split == "train" else max(1, limit // 4)
        selected.extend(keys[:size] if limit else keys)
    return selected


def labeled_windows(cache, segments):
    # Use the final sampled frame as the online classification target.
    indices = cache["frame_indices"]
    for end in range(WINDOW_SIZE - 1, len(indices), 4):
        start = end + 1 - WINDOW_SIZE
        if indices[end] - indices[start] != WINDOW_SIZE - 1:
            continue
        timestamp = float(cache["times_sec"][end])
        labels = [label for a, b, label in segments if a <= timestamp < b]
        if len(labels) != 1 or labels[0] == 9:
            continue
        yield cache["features"][start : end + 1], int(labels[0] in (1, 2)), timestamp


def extract_member(archive, member, model, cache_dir):
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "clip.mp4"
        decoded = Path(tmp) / "clip.mkv"
        with archive.extractfile(member) as stream, source.open("wb") as target:
            shutil.copyfileobj(stream, target)
        # Cache by content so changing the model or replacing a clip invalidates it.
        cache_key = f"640px-5fps-v1:{sha256_file(source)}:{sha256_file(model)}"
        digest = hashlib.sha256(cache_key.encode()).hexdigest()
        cache = cache_dir / f"{digest}.npz"
        if cache.exists():
            with np.load(cache, allow_pickle=False) as data:
                return dict(data)
        # OpenCV builds on Windows may lack an AV1 decoder.
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-i",
                str(source),
                "-an",
                "-vf",
                "scale=640:-2",
                "-c:v",
                "ffv1",
                str(decoded),
            ],
            check=True,
        )
        result = extract_video(decoded, model, fps=5)
        arrays = {
            key: result[key] for key in ("features", "times_sec", "frame_indices")
        }
        cache_dir.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=cache_dir) as stage:
            path = Path(stage) / cache.name
            np.savez_compressed(path, **arrays)
            path.replace(cache)
        return arrays


def pose_clips(args, selected, splits):
    if args.gmdcsa24:
        clips = {
            path.relative_to(args.gmdcsa24)
            .with_suffix("")
            .as_posix()
            .replace(" ", "_"): path
            for path in args.gmdcsa24.glob("Subject */*/*.mp4")
        }
        if clips.keys() != splits.keys():
            raise ValueError("GMDCSA24 video and split paths disagree")
        for key in selected:
            yield key, extract_video(clips[key], args.model, fps=5)
        return
    archive_path = args.archive or args.root / "data_files/omnifall-synthetic_av1.tar"
    with tarfile.open(archive_path, "r:") as archive:
        members = {}
        for member in archive:
            if member.isfile() and member.name.endswith(".mp4"):
                key = member.name.removeprefix("./").removesuffix(".mp4")
                if key in members:
                    raise ValueError(f"duplicate clip: {key}")
                members[key] = member
        if members.keys() != splits.keys():
            raise ValueError("video and split paths disagree")
        for key in selected:
            yield (
                key,
                extract_member(
                    archive, members[key], args.model, args.output.parent / "pose-cache"
                ),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    videos = parser.add_mutually_exclusive_group()
    videos.add_argument("--archive", type=Path, help="Local OF-Syn AV1 tar file")
    videos.add_argument(
        "--gmdcsa24",
        type=Path,
        help="Use the staged video repository instead of OF-Syn",
    )
    parser.add_argument(
        "--model", type=Path, default=Path("models/pose_landmarker_lite.task")
    )
    parser.add_argument(
        "--train-per-class", type=int, default=0, help="0 uses all clips"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.train_per_class < 0:
        parser.error("--train-per-class must be nonnegative")
    splits, segments = load_annotations(args.root, staged=args.gmdcsa24 is not None)
    selected = sample_paths(splits, segments, args.train_per_class)
    arrays = defaultdict(list)
    records = []
    for key, cache in pose_clips(args, selected, splits):
        split = splits[key]
        targets = []
        for window, label, timestamp in labeled_windows(cache, segments[key]):
            arrays[f"{split}_x"].append(window)
            arrays[f"{split}_y"].append(label)
            targets.append([timestamp, label])
        records.append({"path": key, "split": split, "targets": targets})
        if len(records) % 25 == 0:
            print(f"{len(records)}/{len(selected)} clips", flush=True)
    for split in SPLITS:
        if set(arrays[f"{split}_y"]) != {0, 1}:
            raise ValueError(f"{split} missing a class, increase sample size")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "dataset.npz"
        source = "GMDCSA24" if args.gmdcsa24 else "OF-Syn"
        np.savez_compressed(stage, **arrays, records=json.dumps(records), source=source)
        stage.replace(args.output)


if __name__ == "__main__":
    main()
