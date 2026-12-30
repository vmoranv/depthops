"""Run the E1 pose ablations on a frozen prepare_four.py dataset."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.dataset import SPLITS, sha256_file
from scripts.train_pose import (
    CLASS_NAMES,
    PoseCNN,
    _to_model_input,
    compute_metrics,
    export_onnx,
    train_model,
)


def train_control(data, directory, device, *, actions_only):
    classes = CLASS_NAMES[:3] if actions_only else CLASS_NAMES
    variant = {}
    for split in SPLITS:
        features = data[f"{split}_x"].copy()
        if not actions_only:
            features[:, :, 99:] = 0
        variant[f"{split}_x"] = features
        target = "action" if actions_only else "y"
        variant[f"{split}_y"] = data[f"{split}_{target}"]
    result = train_model(
        variant, device=device, class_names=classes, balanced=True, output_dir=directory
    )
    network = PoseCNN(len(classes))
    network.load_state_dict(torch.load(directory / "best.pt", map_location="cpu"))
    result["export"] = export_onnx(
        network, directory / "pose.onnx", val_x=variant["val_x"]
    )
    result["classes"] = classes
    result["variant"] = directory.name
    (directory / "run.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def classify(logits, rule, *, actions_only=False, threshold=0.70):
    if logits.shape != (len(rule), 3 if actions_only else 4):
        raise ValueError("unexpected classifier output shape")
    probs = torch.from_numpy(logits).softmax(dim=1).numpy()
    predictions = probs.argmax(axis=1)
    if actions_only:
        predictions[rule & (predictions != 2)] = 3
    gated = predictions.copy()
    rejected = (probs.max(axis=1) < threshold) | ((predictions == 3) & ~rule)
    gated[rejected] = len(CLASS_NAMES)
    return predictions, gated


def summarize(labels, predictions, gated, real, zone):
    return {
        "raw": compute_metrics(labels, predictions),
        "gated": compute_metrics(labels, gated, include_unknown=True),
        "real": compute_metrics(labels[real], predictions[real]),
        "real_gated": compute_metrics(labels[real], gated[real], include_unknown=True),
        "synthetic": compute_metrics(labels[~real], predictions[~real]),
        "zone_gated": compute_metrics(labels[zone], gated[zone], include_unknown=True),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("artifacts/role-a-four"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    folder = args.directory
    dataset = folder / "dataset.npz"
    with np.load(dataset, allow_pickle=False) as archive:
        data = dict(archive)
    records = json.loads(str(data["records"]))
    report = {
        "dataset_sha256": sha256_file(dataset),
        "classes": CLASS_NAMES,
        "gated_columns": [*CLASS_NAMES, "unknown"],
        "threshold": 0.70,
    }
    rows = {}
    seen = set()
    for split in SPLITS:
        rows[split] = [row for row in records if row[0] == split]
        keys = {row[1] for row in rows[split]}
        if seen.intersection(keys):
            raise ValueError(f"duplicate recording in {split}")
        seen.update(keys)
        labels = data[f"{split}_y"]
        if not np.array_equal(labels, [row[3] for row in rows[split]]):
            raise ValueError(f"record order mismatch for {split}")
        report[split] = {
            "recordings": len(keys),
            "windows": len(labels),
            "support": np.bincount(labels, minlength=4).tolist(),
        }

    for name in ("cnn", "mlp", "no_position", "actions_rule"):
        directory = folder / name
        actions_only = name == "actions_rule"
        if name in ("no_position", "actions_rule"):
            train_control(data, directory, args.device, actions_only=actions_only)
        run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        if not run["export"]["passed"]:
            raise ValueError(f"{name} export failed parity check")
        model = directory / "pose.onnx"
        session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        result = {
            key: run[key]
            for key in ("elapsed_sec", "best_epoch", "epochs_run", "export")
        }
        result["sha256"] = sha256_file(model)
        for split in ("val", "test"):
            x = data[f"{split}_x"].copy()
            if name == "no_position":
                x[:, :, 99:] = 0
            logits = np.stack(
                [
                    session.run(None, {"features": sample[None]})[0][0]
                    for sample in _to_model_input(x)
                ]
            )
            target = "action" if actions_only else "y"
            metrics = compute_metrics(
                data[f"{split}_{target}"], logits.argmax(axis=1), logits.shape[1]
            )
            if metrics["confusion_matrix"] != run[split]["confusion_matrix"]:
                raise ValueError(f"{name} {split} ONNX disagrees with training report")
            rule = data[f"{split}_rule"]
            predictions, gated = classify(logits, rule, actions_only=actions_only)
            real = np.array([not row[1].startswith("OF-Syn/") for row in rows[split]])
            result[split] = summarize(
                data[f"{split}_y"], predictions, gated, real, data[f"{split}_zone"]
            )
            np.savez_compressed(
                directory / f"{split}-predictions.npz",
                logits=logits,
                raw=predictions,
                gated=gated,
            )
        report[name] = result
        print(
            name,
            result["val"]["raw"]["macro_f1"],
            result["test"]["raw"]["macro_f1"],
            flush=True,
        )
    (folder / "e1.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
