"""Build monocular depth calibration files from far/mid/near samples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VISION_SRC = ROOT / "services" / "vision-service"
if str(VISION_SRC) not in sys.path:
    sys.path.insert(0, str(VISION_SRC))

from src.depth import (  # noqa: E402
    DEPTH_PREPROCESS_VERSION,
    DEPTH_QUANTILES,
    compute_anchors,
    load_calibration,
    make_calibration,
    model_sha256,
    preprocess_depth,
    restore_depth_map,
    roi_score,
    save_calibration,
    validate_calibration,
)

__all__ = [
    "calibrate_from_samples",
    "compute_anchors",
    "load_calibration",
    "make_calibration",
    "measure_samples",
    "save_calibration",
    "validate_calibration",
]


def calibrate_from_samples(
    samples: dict[str, list[float]],
    *,
    version: str,
    device_id: str = "cam01",
    output_path: str | Path | None = None,
    aggregation: str = "p50",
    direction: str = "increasing",
    target_hw: tuple[int, int] = (252, 448),
    model_path: str | Path | None = None,
) -> dict:
    if direction == "decreasing":
        samples = {key: [-v for v in values] for key, values in samples.items()}
    anchors_result = compute_anchors(samples)
    calibration = make_calibration(
        anchors_result, version=version, device_id=device_id, aggregation=aggregation
    )
    calibration.update(
        direction=direction,
        target_hw=list(target_hw),
        preprocess_version=DEPTH_PREPROCESS_VERSION,
    )
    if model_path is not None:
        calibration["model_sha256"] = model_sha256(model_path)
    validate_calibration(calibration)
    if output_path is not None:
        save_calibration(output_path, calibration)
    return calibration


def measure_samples(
    model_path: str | Path,
    items: dict[str, list[dict[str, Any]]],
    *,
    target_hw: tuple[int, int] = (252, 448),
    aggregation: str = "p50",
) -> dict:
    import cv2
    import onnxruntime as ort

    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"depth model not found: {model_path}")
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    measured: dict[str, list[float]] = {}
    for group, group_items in items.items():
        scores: list[float] = []
        for item in group_items:
            image_path = Path(item["image"])
            if not image_path.is_file():
                raise FileNotFoundError(f"image not found: {image_path}")
            bgr = cv2.imread(str(image_path))
            if bgr is None:
                raise ValueError(f"cannot read image: {image_path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            tensor, transform = preprocess_depth(rgb, target_hw=target_hw)
            depth = session.run(None, {input_name: tensor})[0]
            depth = np.asarray(depth, dtype=np.float32)
            while depth.ndim > 2:
                depth = depth[0]
            depth_map = restore_depth_map(depth, transform)
            score = roi_score(
                depth_map, tuple(item["bbox"]), quantile=DEPTH_QUANTILES[aggregation]
            )
            if score is not None:
                scores.append(float(score))
        measured[group] = scores
    return measured


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create depth calibration JSON")
    parser.add_argument("--samples-json", type=Path, default=None)
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device-id", default="cam01")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--items-json", type=Path, default=None)
    parser.add_argument("--target-h", type=int, default=252)
    parser.add_argument("--target-w", type=int, default=448)
    parser.add_argument("--aggregation", choices=DEPTH_QUANTILES, default="p50")
    parser.add_argument(
        "--direction", choices=("increasing", "decreasing"), default="increasing"
    )
    args = parser.parse_args(argv)
    if (args.items_json is None) == (args.samples_json is None):
        parser.error("provide exactly one of --samples-json or --items-json")
    if args.items_json is not None and args.model is None:
        parser.error("--items-json requires --model")
    try:
        if args.items_json is not None:
            items = json.loads(args.items_json.read_text(encoding="utf-8"))
            samples = measure_samples(
                args.model,
                items,
                target_hw=(args.target_h, args.target_w),
                aggregation=args.aggregation,
            )
        else:
            samples = json.loads(args.samples_json.read_text(encoding="utf-8"))
        calibration = calibrate_from_samples(
            samples,
            version=args.version,
            device_id=args.device_id,
            output_path=args.output,
            model_path=args.model,
            target_hw=(args.target_h, args.target_w),
            aggregation=args.aggregation,
            direction=args.direction,
        )
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"error: {exc}")
        return 1
    print(json.dumps(calibration, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
