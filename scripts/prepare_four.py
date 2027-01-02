"""Prepare the four-class offline experiment from OF-Syn, GMDCSA24 and reviewed clips."""

import argparse
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "services" / "vision-service"))

from src.pipeline import point_in_polygon  # noqa: E402

from scripts.dataset import sha256_file  # noqa: E402
from scripts.extract_features import WINDOW_SIZE, extract_video, save_npz  # noqa: E402
from scripts.prepare_omnifall import (  # noqa: E402
    SPLITS,
    load_annotations,
    pose_clips,
    sample_paths,
)
from scripts.prepare_urfall import extract_rgb  # noqa: E402


def reviewed_bends(path, staged_splits):
    groups = defaultdict(list)
    files = {}
    subjects = {}
    for row in json.loads(path.read_text(encoding="utf-8-sig")):
        source = row["source"]
        video = Path(row["video"])
        split = row["split"]
        subject = (source, row["subject"])
        if split not in SPLITS or subjects.setdefault(subject, split) != split:
            raise ValueError(f"invalid subject split: {subject}")
        if source == "GMDCSA24":
            key = "/".join(video.with_suffix("").parts[-3:]).replace(" ", "_")
            if staged_splits.get(key) != split:
                raise ValueError(f"GMDCSA24 split mismatch: {key}")
        elif source == "URFall" and split == "train" and row["crop"] == "right":
            key = f"{source}/{video.stem}"
            entry = (video, split, row["crop"])
            if files.setdefault(key, entry) != entry:
                raise ValueError(f"ambiguous clip: {key}")
        else:
            raise ValueError(f"unsupported review source or split: {video}")
        start, end = float(row["start_sec"]), float(row["end_sec"])
        if not 0 <= start < end < float("inf"):
            raise ValueError(f"invalid annotation: {key}")
        groups[key].append((start, end))
    return groups, files


def cached_pose(video, cache, model, crop="full"):
    if crop == "right":
        # URFD labels are attached to a preview whose RGB half is on the right.
        cache = cache.with_name(sha256_file(video) + "-right.npz")
    elif crop != "full":
        raise ValueError(f"unsupported crop: {crop}")
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if (
                float(data["meta_fps"]) == 5
                and str(data["meta_model_sha256"]) == sha256_file(model)
                and (
                    crop == "right"
                    or str(data["meta_video_sha256"]) == sha256_file(video)
                )
            ):
                return {
                    "features": data["features"],
                    "frame_indices": data["frame_indices"],
                    "times_sec": data["meta_times_sec"],
                }
    if crop == "right":
        extract_rgb(video, model, 5, cache)
        with np.load(cache, allow_pickle=False) as data:
            return {
                "features": data["features"],
                "frame_indices": data["frame_indices"],
                "times_sec": data["meta_times_sec"],
            }
    pose = extract_video(video, model, fps=5)
    save_npz(pose, cache)
    return pose


def window_targets(pose, segments, bends, polygon, visits):
    times = pose["times_sec"]
    indices = pose["frame_indices"]
    for end in range(WINDOW_SIZE - 1, len(indices), 4):
        start = end + 1 - WINDOW_SIZE
        if indices[end] - indices[start] != WINDOW_SIZE - 1:
            continue
        timestamp = float(times[end])
        labels = [label for left, right, label in segments if left <= timestamp < right]
        if len(labels) > 1:
            continue
        label = labels[0] if labels else None
        if label in (1, 2):
            action = 2
        elif label in (12, 13) or any(a <= timestamp < b for a, b in bends):
            action = 1
        elif label is None or label == 9:
            continue
        else:
            action = 0
        inside = any(a + 2 <= timestamp < b for a, b in visits)
        target = 3 if inside and action != 2 else action
        # Only the ablation and the runtime gate use pose-derived positions.
        entered = None
        if polygon:
            for i in range(start, end + 1):
                x, y, valid = pose["features"][i, 99:]
                if valid <= 0.5 or not point_in_polygon(float(x), float(y), polygon):
                    entered = None
                elif entered is None:
                    entered = times[i]
        rule = entered is not None and timestamp - entered >= 2 - 1e-8
        yield pose["features"][start : end + 1], target, action, bool(rule), timestamp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("artifacts/omnifall"))
    parser.add_argument(
        "--model", type=Path, default=Path("models/pose_landmarker_lite.task")
    )
    parser.add_argument("--bend", type=Path, default=Path("spec/annotations/bend.json"))
    parser.add_argument(
        "--zone", type=Path, default=Path("spec/annotations/gmdcsa24-zone.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/role-a-four/dataset.npz")
    )
    args = parser.parse_args()
    root = args.data / "upstream"
    out = args.output.parent
    out.mkdir(exist_ok=True, parents=True)
    staged, real_segments = load_annotations(root, staged=True)
    bends, extras = reviewed_bends(args.bend, staged)
    zone = json.loads(args.zone.read_text(encoding="utf-8"))
    visits = zone["intervals"]
    if not visits.keys() <= staged.keys():
        raise ValueError("unmatched region annotation")
    arrays = defaultdict(list)
    records = []

    def collect(key, split, pose, segments):
        polygon = zone["polygon"] if key in visits else None
        samples = window_targets(
            pose, segments, bends.get(key, []), polygon, visits.get(key, [])
        )
        for window, target, action, rule, timestamp in samples:
            arrays[f"{split}_x"].append(window)
            arrays[f"{split}_y"].append(target)
            arrays[f"{split}_action"].append(action)
            arrays[f"{split}_rule"].append(rule)
            arrays[f"{split}_zone"].append(polygon is not None)
            records.append([split, key, timestamp, target, action, rule])

    for key, split in staged.items():
        relative = Path(key.replace("_", " ") + ".mp4")
        pose = cached_pose(
            args.data / "gmdcsa24" / relative,
            out / "gmd" / relative.with_suffix(".npz"),
            args.model,
        )
        collect(key, split, pose, real_segments[key])
    for key, (video, split, crop) in extras.items():
        pose = cached_pose(
            video, out / "extra" / (video.stem + ".npz"), args.model, crop
        )
        collect(key, split, pose, [])

    synthetic, segments = load_annotations(root)
    selected = set(sample_paths(synthetic, segments, 512))
    selected.update(
        key
        for key, rows in segments.items()
        if any(label in (12, 13) for _, _, label in rows)
    )
    options = argparse.Namespace(
        root=root,
        gmdcsa24=None,
        archive=args.data / "omnifall-synthetic_av1.tar",
        model=args.model,
        output=args.data / "syn.npz",
    )
    for key, pose in pose_clips(options, sorted(selected), synthetic):
        collect("OF-Syn/" + key, synthetic[key], pose, segments[key])
    for split in SPLITS:
        counts = np.bincount(arrays[f"{split}_y"], minlength=4)
        print(split, counts.tolist())
        if not counts.all():
            raise ValueError(f"{split} missing a class")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        path = Path(tmp) / "four.npz"
        np.savez_compressed(
            path,
            **arrays,
            records=json.dumps(records),
            source="OF-Syn+GMDCSA24+URFall",
            model_sha256=sha256_file(args.model),
            region_sha256=sha256_file(args.zone),
            bend_sha256=sha256_file(args.bend),
        )
        path.replace(args.output)


if __name__ == "__main__":
    main()
