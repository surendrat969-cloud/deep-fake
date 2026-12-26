"""Custom audio anti-spoofing training script (ASVspoof-style folder structure).

Expected dataset layout:
    ml/data/audio/{train,val,test}/{real,fake}/*.wav (or *.mp3)

Usage:
    python ml/training/train_audio.py --data-dir ml/data/audio --epochs 15 --batch-size 16
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.models.audio_cnn import AudioSpectrogramCNN


class SpectrogramFolderDataset(Dataset):
    def __init__(self, split_dir: Path, sample_rate: int = 16000, duration: float = 4.0, n_mels: int = 64):
        self.samples: list[tuple[Path, int]] = []
        self.sr = sample_rate
        self.max_len = int(sample_rate * duration)
        self.n_mels = n_mels
        self.class_to_idx = {"real": 0, "fake": 1}

        for cls_name, idx in self.class_to_idx.items():
            cls_dir = split_dir / cls_name
            if not cls_dir.is_dir():
                continue
            for p in sorted(cls_dir.rglob("*")):
                if p.is_file() and p.suffix.lower() in {".wav", ".mp3"}:
                    self.samples.append((p, idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        y, _ = librosa.load(str(path), sr=self.sr, mono=True)
        if len(y) < self.max_len:
            y = np.pad(y, (0, self.max_len - len(y)))
        else:
            y = y[: self.max_len]
        mel = librosa.feature.melspectrogram(y=y, sr=self.sr, n_mels=self.n_mels)
        log_mel = librosa.power_to_db(mel, ref=np.max)
        std = float(log_mel.std()) or 1.0
        norm = (log_mel - float(log_mel.mean())) / std
        return torch.tensor(norm, dtype=torch.float32).unsqueeze(0), label


@torch.no_grad()
def eval_audio_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    for xs, ys in loader:
        xs = xs.to(device)
        probs = torch.softmax(model(xs), dim=1)
        preds = torch.argmax(probs, dim=1)
        y_true.extend(ys.tolist())
        y_pred.extend(preds.cpu().tolist())
        y_prob.extend(probs[:, 1].cpu().tolist())

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auc = 0.0
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": cm.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom AudioSpectrogramCNN on ASVspoof-style data.")
    parser.add_argument("--data-dir", default="ml/data/audio")
    parser.add_argument("--weights-dir", default="ml/weights")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not (data_dir / "train").is_dir() or not (data_dir / "val").is_dir():
        raise FileNotFoundError(
            f"Expected train/ and val/ under {data_dir}. "
            "Obtain ASVspoof (subject to academic licensing) before training."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = SpectrogramFolderDataset(data_dir / "train")
    val_ds = SpectrogramFolderDataset(data_dir / "val")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = AudioSpectrogramCNN(num_classes=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    weights_dir = Path(args.weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = weights_dir / "audio_cnn_baseline.pt"
    meta_path = weights_dir / "audio_cnn_baseline.meta.json"

    best_f1 = -1.0
    best_metrics = {}
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xs, ys in train_loader:
            xs, ys = xs.to(device), ys.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xs), ys)
            loss.backward()
            optimizer.step()
        val_metrics = eval_audio_loader(model, val_loader, device)
        print(f"Epoch {epoch}/{args.epochs} | val_acc={val_metrics['accuracy']:.4f} | val_f1={val_metrics['f1_score']:.4f}")
        if val_metrics["f1_score"] > best_f1:
            best_f1 = val_metrics["f1_score"]
            best_metrics = val_metrics
            torch.save(
                {
                    "architecture": "audio_cnn_baseline",
                    "state_dict": model.state_dict(),
                    "sample_rate": 16000,
                    "duration": 4.0,
                    "n_mels": 64,
                    "trained_at": datetime.now(timezone.utc).isoformat(),
                },
                ckpt_path,
            )

    test_metrics = None
    if (data_dir / "test").is_dir():
        test_ds = SpectrogramFolderDataset(data_dir / "test")
        if len(test_ds) > 0:
            test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["state_dict"])
            test_metrics = eval_audio_loader(model, test_loader, device)

    meta_path.write_text(
        json.dumps(
            {
                "architecture": "audio_cnn_baseline",
                "dataset": str(data_dir),
                "trained_at": datetime.now(timezone.utc).isoformat(),
                "metrics": test_metrics or best_metrics,
                "val_metrics": best_metrics,
                "test_metrics": test_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
