"""Train, evaluate, and export the 4-class pose window classifier."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

NUM_CLASSES = 4
CLASS_NAMES = ("normal", "bend", "fall", "intrusion")
FALL_CLASSES = ("non_fall", "fall")
INPUT_DIM = 102
WINDOW = 16


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class PoseCNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(INPUT_DIM, 64, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv1d(64, 32, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()
        self.head = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = x.mean(dim=-1)
        return self.head(x)


class PoseTCN(nn.Module):
    """Lightweight dilated temporal convolution classifier."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(INPUT_DIM, 64, kernel_size=3, padding=1, dilation=1)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=3, padding=2, dilation=2)
        self.conv3 = nn.Conv1d(64, 32, kernel_size=3, padding=4, dilation=4)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.dropout(self.relu(self.conv3(x)))
        x = self.pool(x).squeeze(-1)
        return self.head(x)


class PoseMLP(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(INPUT_DIM * WINDOW, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


def compute_metrics(
    labels: list[int] | np.ndarray,
    preds: list[int] | np.ndarray,
    num_classes: int = NUM_CLASSES,
    class_names: tuple[str, ...] = CLASS_NAMES,
    *,
    include_unknown: bool = False,
) -> dict:
    labels = [int(value) for value in labels]
    preds = [int(value) for value in preds]
    if len(labels) != len(preds):
        raise ValueError("labels and preds must have the same length")
    columns = num_classes + int(include_unknown)
    confusion = [[0] * columns for _ in range(num_classes)]
    for truth, pred in zip(labels, preds, strict=True):
        if not (0 <= truth < num_classes and 0 <= pred < columns):
            raise ValueError("label or prediction outside class range")
        confusion[truth][pred] += 1
    per_class = []
    f1_values = []
    for cls in range(num_classes):
        tp = confusion[cls][cls]
        fp = sum(confusion[other][cls] for other in range(num_classes) if other != cls)
        support = sum(confusion[cls])
        fn = support - tp
        precision = tp / (tp + fp) if tp + fp > 0 else None
        recall = tp / (tp + fn) if tp + fn > 0 else None
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else None
        if f1 is not None:
            f1_values.append(f1)
        per_class.append(
            {
                "class": cls,
                "name": class_names[cls] if cls < len(class_names) else str(cls),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )
    total = len(labels)
    accuracy = (
        sum(confusion[i][i] for i in range(num_classes)) / total if total else None
    )
    macro_f1 = sum(f1_values) / len(f1_values) if f1_values else None
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": confusion,
    }


def _to_model_input(x: np.ndarray) -> np.ndarray:
    array = np.asarray(x, dtype=np.float32)
    if array.ndim == 2:
        array = array[None, ...]
    if array.ndim != 3:
        raise ValueError(f"expected 2D or 3D feature input, got shape {array.shape}")
    if array.shape[1] == INPUT_DIM and array.shape[2] == WINDOW:
        return array
    if array.shape[1] == WINDOW and array.shape[2] == INPUT_DIM:
        return np.transpose(array, (0, 2, 1))
    raise ValueError(
        f"expected features shaped (N,{WINDOW},{INPUT_DIM}) or (N,{INPUT_DIM},{WINDOW}), "
        f"got {array.shape}"
    )


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _make_model(name: str, num_classes: int = NUM_CLASSES) -> nn.Module:
    if name == "cnn":
        return PoseCNN(num_classes)
    if name == "tcn":
        return PoseTCN(num_classes)
    if name == "mlp":
        return PoseMLP(num_classes)
    raise ValueError(f"unknown model {name!r}; expected 'cnn', 'tcn', or 'mlp'")


def _evaluate(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    criterion: nn.Module,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[float, list[int], list[int]]:
    model.eval()
    total_loss = 0.0
    labels: list[int] = []
    preds: list[int] = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch_x = x[start : start + batch_size].to(device)
            batch_y = y[start : start + batch_size].to(device)
            logits = model(batch_x)
            total_loss += float(criterion(logits, batch_y).item()) * len(batch_x)
            labels.extend(batch_y.cpu().tolist())
            preds.extend(logits.argmax(dim=1).cpu().tolist())
    average_loss = total_loss / len(x) if len(x) else 0.0
    return average_loss, labels, preds


def train_model(
    data: dict,
    *,
    model: str = "cnn",
    seed: int = 42,
    epochs: int = 50,
    batch_size: int = 16,
    lr: float = 0.001,
    patience: int = 8,
    device: str = "cpu",
    class_names: tuple[str, ...] = CLASS_NAMES,
    balanced: bool = False,
    output_dir: str | Path | None = None,
) -> dict:
    _seed_everything(seed)
    started = time.perf_counter()
    torch_device = torch.device(device)
    train_x = torch.from_numpy(_to_model_input(data["train_x"]))
    train_y = torch.from_numpy(np.asarray(data["train_y"], dtype=np.int64))
    val_x = torch.from_numpy(_to_model_input(data["val_x"]))
    val_y = torch.from_numpy(np.asarray(data["val_y"], dtype=np.int64))
    test_x = torch.from_numpy(_to_model_input(data["test_x"]))
    test_y = torch.from_numpy(np.asarray(data["test_y"], dtype=np.int64))

    num_classes = len(class_names)
    for split, x, y in (
        ("train", train_x, train_y),
        ("val", val_x, val_y),
        ("test", test_x, test_y),
    ):
        if not len(x) or y.shape != (len(x),) or not torch.isfinite(x).all():
            raise ValueError(f"{split}: invalid or empty features/labels")
        if y.min() < 0 or y.max() >= num_classes:
            raise ValueError(f"{split}: label outside class range")
    weights = None
    if balanced:
        counts = torch.bincount(train_y, minlength=num_classes)
        if (counts == 0).any():
            raise ValueError("balanced training requires all classes in train")
        weights = (len(train_y) / (num_classes * counts)).to(torch_device)

    def metrics(labels, predictions):
        return compute_metrics(labels, predictions, num_classes, class_names)

    network = _make_model(model, num_classes).to(torch_device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(weight=weights)
    evaluation_loss = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    history: list[dict] = []
    best_f1 = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(network.state_dict())
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        network.train()
        running_loss = 0.0
        correct = 0
        seen = 0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(torch_device)
            batch_y = batch_y.to(torch_device)
            optimizer.zero_grad()
            logits = network(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(batch_x)
            correct += int((logits.argmax(dim=1) == batch_y).sum().item())
            seen += len(batch_x)
        train_loss = running_loss / seen if seen else 0.0
        train_acc = correct / seen if seen else 0.0
        val_loss, val_labels, val_preds = _evaluate(
            network, val_x, val_y, evaluation_loss, torch_device
        )
        val_metrics = metrics(val_labels, val_preds)
        val_acc = val_metrics["accuracy"] or 0.0
        val_f1 = val_metrics["macro_f1"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_macro_f1": val_f1,
            }
        )
        score = val_f1 if val_f1 is not None else 0.0
        if score > best_f1:
            best_f1 = score
            best_epoch = epoch
            best_state = copy.deepcopy(network.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    network.load_state_dict(best_state)
    _, val_labels, val_preds = _evaluate(
        network, val_x, val_y, evaluation_loss, torch_device
    )
    _, test_labels, test_preds = _evaluate(
        network, test_x, test_y, evaluation_loss, torch_device
    )
    val_metrics = metrics(val_labels, val_preds)
    test_metrics = metrics(test_labels, test_preds)
    result = {
        "device": str(torch_device),
        "gpu": torch.cuda.get_device_name(torch_device)
        if torch_device.type == "cuda"
        else None,
        "elapsed_sec": time.perf_counter() - started,
        "model": model,
        "seed": seed,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "history": history,
        "metrics": {"val": val_metrics, "test": test_metrics},
        "val": val_metrics,
        "test": test_metrics,
    }

    if output_dir is not None:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, directory / "best.pt")
        (directory / "metrics.json").write_text(
            json.dumps(result["metrics"], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (directory / "history.json").write_text(
            json.dumps(history, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return result


def export_onnx(
    model: nn.Module,
    path: str | Path,
    *,
    opset: int = 17,
    val_x: np.ndarray | None = None,
    val_y: np.ndarray | None = None,
) -> dict:
    import onnx
    import onnxruntime as ort

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    export_model = copy.deepcopy(model).cpu().eval()
    dummy = torch.zeros(1, INPUT_DIM, WINDOW, dtype=torch.float32)
    kwargs = {
        "input_names": ["features"],
        "output_names": ["logits"],
        "opset_version": opset,
    }
    try:
        torch.onnx.export(export_model, dummy, str(output), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(export_model, dummy, str(output), **kwargs)
    onnx.checker.check_model(str(output))

    if val_x is not None:
        inputs = _to_model_input(val_x)
    else:
        rng = np.random.default_rng(0)
        inputs = rng.standard_normal((1, INPUT_DIM, WINDOW)).astype(np.float32)
    if len(inputs) == 0:
        inputs = np.zeros((1, INPUT_DIM, WINDOW), dtype=np.float32)

    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    max_abs_error = 0.0
    agreement = 0
    with torch.no_grad():
        for sample in inputs:
            torch_logits = export_model(torch.from_numpy(sample[None, ...])).numpy()[0]
            ort_logits = session.run(None, {input_name: sample[None, ...]})[0][0]
            error = float(np.max(np.abs(torch_logits - ort_logits)))
            max_abs_error = max(max_abs_error, error)
            if int(torch_logits.argmax()) == int(ort_logits.argmax()):
                agreement += 1
    label_agreement = agreement / len(inputs)
    passed = max_abs_error <= 1e-4 and label_agreement == 1.0
    return {
        "opset": opset,
        "max_abs_error": max_abs_error,
        "label_agreement": label_agreement,
        "passed": passed,
    }


def synthetic_smoke_data(seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    sizes = {"train": 32, "val": 8, "test": 8}
    data: dict[str, np.ndarray] = {}
    for split, size in sizes.items():
        y = np.arange(size, dtype=np.int64) % NUM_CLASSES
        rng.shuffle(y)
        x = rng.standard_normal((size, WINDOW, INPUT_DIM)).astype(np.float32)
        for index, label in enumerate(y):
            x[index, :, label * 4] += 2.0
        data[f"{split}_x"] = x
        data[f"{split}_y"] = y
    return data


def load_dataset(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        required = ("train_x", "train_y", "val_x", "val_y", "test_x", "test_y")
        missing = [key for key in required if key not in archive.files]
        if missing:
            raise ValueError(f"dataset missing arrays: {', '.join(missing)}")
        return {key: archive[key] for key in required}


def dataset_summary(data: dict, class_names: tuple[str, ...] = CLASS_NAMES) -> dict:
    """Return reproducible split sizes and class distributions for an experiment."""
    summary = {}
    for split in ("train", "val", "test"):
        labels = np.asarray(data[f"{split}_y"], dtype=np.int64)
        counts = np.bincount(labels, minlength=len(class_names))
        summary[split] = {
            "samples": int(len(labels)),
            "class_counts": {
                class_names[index]: int(counts[index])
                for index in range(len(class_names))
            },
            "class_fractions": {
                class_names[index]: float(counts[index] / len(labels))
                if len(labels)
                else None
                for index in range(len(class_names))
            },
        }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and export pose classifier")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--model", choices=("cnn", "tcn", "mlp"), default="cnn")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--task", choices=("pose", "urfall", "omnifall"), default="pose"
    )
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="run on synthetic data only (not for a real model manifest)",
    )
    args = parser.parse_args(argv)
    source = None
    dataset_sha256 = None
    class_names = CLASS_NAMES if args.task == "pose" else FALL_CLASSES
    if args.synthetic_smoke:
        if args.task != "pose" or args.dataset is not None:
            parser.error("synthetic smoke requires pose task and no dataset")
        data = synthetic_smoke_data(args.seed)
        output_dir = args.output_dir or Path("artifacts") / "synthetic-smoke"
        print("WARNING: synthetic smoke data only; metrics are not real")
    else:
        if args.dataset is None:
            parser.error("--dataset is required unless --synthetic-smoke is set")
        if args.output_dir is None:
            parser.error("--output-dir is required")
        data = load_dataset(args.dataset)
        dataset_sha256 = _sha256_file(args.dataset)
        with np.load(args.dataset, allow_pickle=False) as archive:
            source = str(archive["source"]) if "source" in archive else None
        if args.task == "omnifall":
            if source not in {"OF-Syn", "GMDCSA24"}:
                parser.error("expected an OmniFall dataset from prepare_omnifall.py")
        if args.task == "pose" and source in {"OF-Syn", "GMDCSA24"}:
            parser.error("binary OmniFall dataset requires --task omnifall")
        output_dir = args.output_dir

    result = train_model(
        data,
        model=args.model,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        device=args.device,
        class_names=class_names,
        balanced=args.balanced,
        output_dir=output_dir,
    )
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "dataset": str(args.dataset) if args.dataset is not None else None,
                "dataset_sha256": dataset_sha256,
                "model": args.model,
                "task": args.task,
                "classes": class_names,
                "seed": args.seed,
                "epochs": args.epochs,
                "patience": args.patience,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "balanced": args.balanced,
                "device": args.device,
                "torch": torch.__version__,
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(dataset_summary(data, class_names), ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    summary = {
        # A mixed dataset contains synthetic and real recordings, so it is not
        # a synthetic-only run and must not be reported as one.
        "synthetic": args.synthetic_smoke or source == "OF-Syn",
        "source": source,
        "dataset_sha256": dataset_sha256,
        "task": args.task,
        "classes": class_names,
        "device": result["device"],
        "gpu": result["gpu"],
        "elapsed_sec": result["elapsed_sec"],
        "torch": torch.__version__,
        "parameters": vars(args),
        "model": result["model"],
        "best_epoch": result["best_epoch"],
        "epochs_run": result["epochs_run"],
        "val": result["val"],
        "test": result["test"],
        "output_dir": str(output_dir),
    }
    if args.synthetic_smoke:
        (output_dir / "metrics.json").write_text(
            json.dumps(
                {
                    "synthetic": True,
                    "note": "synthetic smoke run; not a formal model manifest",
                    "val": result["val"],
                    "test": result["test"],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    returncode = 0
    if args.export_onnx:
        network = _make_model(args.model, len(class_names))
        network.load_state_dict(torch.load(output_dir / "best.pt", map_location="cpu"))
        export_result = export_onnx(
            network,
            output_dir / "pose.onnx",
            val_x=data["val_x"],
            val_y=data["val_y"],
        )
        summary["export"] = export_result
        if not export_result["passed"]:
            returncode = 1
    report = json.dumps(summary, ensure_ascii=False, indent=2, default=str)
    (output_dir / "run.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
