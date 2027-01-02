"""Join labeled intervals to full-recording pose caches and export trainer inputs."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import date
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.dataset import ACTIONS, SPLITS, authorized, load_index, validate_index
from scripts.extract_features import WINDOW_SIZE, continuous_windows


def build_dataset(records: list[dict], features_dir: Path) -> dict[str, np.ndarray]:
    errors = validate_index(records)
    if errors:
        raise ValueError("\n".join(errors))
    recordings: dict[str, list[dict]] = {}
    today = date.today()
    for index, record in enumerate(records):
        if not authorized(record, today):
            raise ValueError(f"record {index}: missing or expired authorization")
        name = record["recording_id"]
        if any(char in name for char in "/\\:"):
            raise ValueError(f"invalid recording_id: {name!r}")
        recordings.setdefault(name, []).append(record)

    windows = {split: [] for split in SPLITS}
    labels = {split: [] for split in SPLITS}
    video_splits: dict[str, str] = {}
    settings = None
    for name, intervals in recordings.items():
        split = intervals[0]["split"]
        with np.load(features_dir / f"{name}.npz", allow_pickle=False) as cache:
            video_hash = str(cache["meta_video_sha256"].item())
            if video_splits.setdefault(video_hash, split) != split:
                raise ValueError(f"{name}: duplicate video spans splits")
            fps = float(cache["meta_fps"].item())
            stride = int(cache["meta_stride"].item())
            if not np.isfinite(fps) or fps <= 0 or stride <= 0:
                raise ValueError(f"{name}: invalid sampling settings")
            if cache["meta_window"].item() != WINDOW_SIZE:
                raise ValueError(f"{name}: expected window size {WINDOW_SIZE}")
            current = (cache["meta_model_sha256"].item(), fps, stride)
            if settings is not None and settings != current:
                raise ValueError(f"{name}: inconsistent feature model, FPS or stride")
            settings = current
            features = cache["features"]
            indices = cache["frame_indices"]
            # Older caches only stored the sample index and target sampling rate.
            times = cache.get("meta_times_sec", indices / fps)
        if times.shape != (len(features),) or times.shape != indices.shape:
            raise ValueError(f"{name}: feature, index and time counts differ")
        if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError(f"{name}: invalid sample times")

        last_end = 0.0
        for interval in sorted(intervals, key=lambda row: row["start_sec"]):
            start, end = interval["start_sec"], interval["end_sec"]
            if start < last_end:
                raise ValueError(f"{name}: overlapping labels at {start}s")
            last_end = end
            if interval.get("sha256", video_hash) != video_hash:
                raise ValueError(f"{name}: video hash mismatch")
            action = interval["action"]
            if action == "unknown":
                continue
            # Rebuild from individual frames so old caches cannot bridge missing poses.
            left, right = np.searchsorted(times, [start, end])
            batch = continuous_windows(
                features[left:right], indices[left:right], WINDOW_SIZE, stride
            )
            if len(batch):
                windows[split].append(batch)
                labels[split].extend([ACTIONS.index(action)] * len(batch))

    arrays = {}
    for split in SPLITS:
        if not windows[split]:
            raise ValueError(
                f"{split}: no labeled contiguous {WINDOW_SIZE}-frame windows"
            )
        arrays[f"{split}_x"] = np.concatenate(windows[split])
        arrays[f"{split}_y"] = np.asarray(labels[split], dtype=np.int64)
    return arrays


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument(
        "--features-dir",
        required=True,
        type=Path,
        help="directory containing <recording_id>.npz for each recording",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        records = load_index(args.index)
        data = build_dataset(records, args.features_dir)
        output = args.output.resolve()
        if output == args.index.resolve() or any(
            output == (args.features_dir / (row["recording_id"] + ".npz")).resolve()
            for row in records
        ):
            raise ValueError("output must not overwrite an input file")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            path = Path(tmp) / "dataset.npz"
            np.savez(path, **data)
            path.replace(output)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    counts = {
        split: dict(
            zip(
                ACTIONS[:4],
                np.bincount(data[f"{split}_y"], minlength=4).tolist(),
                strict=True,
            )
        )
        for split in SPLITS
    }
    print(json.dumps(counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
