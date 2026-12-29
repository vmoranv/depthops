"""Collect inference latency benchmarks for exported pose or depth ONNX models."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_TARGET_P95_MS = {"pose": 50.0, "depth": 500.0}
POSE_INPUT_SHAPE = (1, 102, 16)
DEPTH_INPUT_SHAPE = (1, 3, 252, 448)


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def _input_dtype(type_name: str) -> Any:
    return {
        "tensor(float)": np.float32,
        "tensor(float16)": np.float16,
        "tensor(double)": np.float64,
        "tensor(int64)": np.int64,
        "tensor(int32)": np.int32,
    }.get(type_name, np.float32)


def _resolve_shape(shape: list[Any], kind: str) -> tuple[int, ...]:
    default = POSE_INPUT_SHAPE if kind == "pose" else DEPTH_INPUT_SHAPE
    resolved = []
    for index, dim in enumerate(shape):
        if isinstance(dim, int) and dim > 0:
            resolved.append(dim)
        elif index < len(default):
            resolved.append(default[index])
        else:
            resolved.append(1)
    return tuple(resolved) if resolved else default


def benchmark_model(
    model_path: str | Path,
    *,
    kind: str = "pose",
    runs: int = 20,
    input_path: str | Path | None = None,
    target_p95_ms: float | None = None,
) -> dict:
    import onnxruntime as ort

    if kind not in DEFAULT_TARGET_P95_MS:
        raise ValueError("kind must be 'pose' or 'depth'")
    if runs < 1:
        raise ValueError("runs must be >= 1")
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"model not found: {model_path}")
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    model_input = session.get_inputs()[0]
    if input_path is not None:
        input_path = Path(input_path)
        if not input_path.is_file():
            raise FileNotFoundError(f"input not found: {input_path}")
        tensor = np.load(input_path).astype(_input_dtype(model_input.type), copy=False)
    else:
        shape = _resolve_shape(list(model_input.shape), kind)
        tensor = np.zeros(shape, dtype=_input_dtype(model_input.type))
    feed = {model_input.name: tensor}
    output = session.run(None, feed)[0]
    for _ in range(2):
        session.run(None, feed)
    timings: list[float] = []
    for _ in range(runs):
        started = time.perf_counter()
        session.run(None, feed)
        timings.append((time.perf_counter() - started) * 1000.0)
    p50 = _percentile(timings, 0.50)
    p95 = _percentile(timings, 0.95)
    target = (
        float(target_p95_ms)
        if target_p95_ms is not None
        else DEFAULT_TARGET_P95_MS[kind]
    )
    measured = {
        "p50_ms": round(p50, 4) if p50 is not None else None,
        "p95_ms": round(p95, 4) if p95 is not None else None,
        "min_ms": round(min(timings), 4),
        "max_ms": round(max(timings), 4),
    }
    return {
        "model": str(model_path),
        "kind": kind,
        "runs": runs,
        "target": {"p95_ms": target},
        "measured": measured,
        "denominator": runs,
        "provider": session.get_providers()[0],
        "providers": session.get_providers(),
        "input_name": model_input.name,
        "input_shape": list(tensor.shape),
        "output_names": [item.name for item in session.get_outputs()],
        "output_shape": list(output.shape),
        "status": "PASS"
        if measured["p95_ms"] is not None and measured["p95_ms"] <= target
        else "FAIL",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark ONNX model inference")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--kind", choices=("pose", "depth"), default="pose")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--input", type=Path, default=None, help="optional .npy input")
    parser.add_argument("--target-p95-ms", type=float, default=None)
    args = parser.parse_args(argv)
    try:
        result = benchmark_model(
            args.model,
            kind=args.kind,
            runs=args.runs,
            input_path=args.input,
            target_p95_ms=args.target_p95_ms,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}")
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
