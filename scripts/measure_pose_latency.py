"""Measure inference latency for a role-a-next pose experiment."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from train_pose import (
    CLASS_NAMES,
    FALL_CLASSES,
    _make_model,
    _to_model_input,
    load_dataset,
)


def measure(run_dir: Path, dataset_path: Path, repeats: int = 200) -> dict:
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    data = load_dataset(dataset_path)
    test_x = _to_model_input(data["test_x"])
    classes = config.get("classes")
    if classes is None:
        classes = (
            FALL_CLASSES
            if config.get("task") in {"urfall", "omnifall"}
            else CLASS_NAMES
        )
    if not isinstance(classes, (list, tuple)) or not classes:
        raise ValueError("config.json must contain a non-empty classes list")
    model = _make_model(config["model"], len(classes))
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    model.eval()
    sample = torch.from_numpy(test_x[:1])
    with torch.no_grad():
        for _ in range(20):
            model(sample)
    started = time.perf_counter()
    with torch.no_grad():
        for _ in range(repeats):
            model(sample)
    pytorch_cpu_ms = (time.perf_counter() - started) * 1000 / repeats

    pytorch_cuda_ms = None
    if torch.cuda.is_available():
        cuda_model = model.to("cuda")
        cuda_sample = sample.to("cuda")
        with torch.no_grad():
            for _ in range(20):
                cuda_model(cuda_sample)
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.no_grad():
            for _ in range(repeats):
                cuda_model(cuda_sample)
        torch.cuda.synchronize()
        pytorch_cuda_ms = (time.perf_counter() - started) * 1000 / repeats

    import onnxruntime as ort

    session = ort.InferenceSession(
        str(run_dir / "pose.onnx"), providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    sample_np = test_x[:1].astype(np.float32, copy=False)
    for _ in range(20):
        session.run(None, {input_name: sample_np})
    started = time.perf_counter()
    for _ in range(repeats):
        session.run(None, {input_name: sample_np})
    onnx_cpu_ms = (time.perf_counter() - started) * 1000 / repeats
    result = {
        "samples": int(len(test_x)),
        "repeats": repeats,
        "pytorch_cpu_ms_per_window": pytorch_cpu_ms,
        "pytorch_cuda_ms_per_window": pytorch_cuda_ms,
        "onnx_cpu_ms_per_window": onnx_cpu_ms,
    }
    (run_dir / "latency.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=200)
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("--repeats must be positive")
    print(json.dumps(measure(args.run_dir, args.dataset, args.repeats), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
