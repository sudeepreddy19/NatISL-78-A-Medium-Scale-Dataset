import csv
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import Dataset, DataLoader, random_split


FEATURE_DIR = Path(r"C:\Users\sudee\Desktop\include263_mediapipe_efficientnet_features")
METADATA_CSV = FEATURE_DIR / "metadata.csv"
OUTPUT_DIR = FEATURE_DIR

NUM_CLASSES = 262
N_FRAMES = 30
FEATURE_DIM = 1280

BATCH_SIZE = 16
EPOCHS = 70
LEARNING_RATE = 1e-4
VAL_SPLIT = 0.2
SEED = 42


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SignFeatureDataset(Dataset):
    def __init__(self, metadata_csv):
        self.samples = []

        with open(metadata_csv, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)

            if reader.fieldnames is None:
                raise RuntimeError(f"Empty CSV file: {metadata_csv}")

            reader.fieldnames = [
                name.strip().lower() for name in reader.fieldnames
            ]

            required_columns = {"feature_path", "label", "label_id"}
            missing_columns = required_columns - set(reader.fieldnames)

            if missing_columns:
                raise RuntimeError(
                    f"CSV is missing columns: {missing_columns}\n"
                    f"Available columns: {reader.fieldnames}\n"
                    f"CSV path: {metadata_csv}"
                )

            for row in reader:
                row = {
                    key.strip().lower(): value
                    for key, value in row.items()
                    if key is not None
                }

                feature_path = row["feature_path"].strip()
                label = row["label"].strip()
                label_id = int(row["label_id"])

                if not Path(feature_path).exists():
                    print(f"Missing feature file skipped: {feature_path}")
                    continue

                self.samples.append({
                    "feature_path": feature_path,
                    "label": label,
                    "label_id": label_id,
                })

        if len(self.samples) == 0:
            raise RuntimeError(f"No valid samples found in: {metadata_csv}")

        self.id_to_label = {}

        for sample in self.samples:
            self.id_to_label[sample["label_id"]] = sample["label"]

        self.id_to_label = dict(sorted(self.id_to_label.items()))

        print(f"Loaded samples: {len(self.samples)}")
        print(f"Loaded classes: {len(self.id_to_label)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        features = np.load(sample["feature_path"])
        label = sample["label_id"]

        features = torch.tensor(features, dtype=torch.float32)
        label = torch.tensor(label, dtype=torch.long)

        return features, label


class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()

        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, lstm_outputs):
        scores = self.attention(lstm_outputs)
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(weights * lstm_outputs, dim=1)

        return context, weights


class BiLSTMAttentionClassifier(nn.Module):
    def __init__(
        self,
        input_dim=FEATURE_DIM,
        hidden_dim=256,
        num_layers=1,
        num_classes=NUM_CLASSES,
        dropout=0.4,
    ):
        super().__init__()

        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.attention = TemporalAttention(hidden_dim * 2)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        lstm_outputs, _ = self.bilstm(x)
        context, attention_weights = self.attention(lstm_outputs)
        logits = self.classifier(context)

        return logits, attention_weights


def top_k_accuracy(logits, labels, k):
    _, top_k_predictions = torch.topk(logits, k, dim=1)
    labels = labels.view(-1, 1)
    correct = top_k_predictions.eq(labels).any(dim=1).float()

    return correct.sum().item()


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0
    top1_correct = 0
    top3_correct = 0
    top5_correct = 0
    total = 0

    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        logits, _ = model(features)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        top1_correct += top_k_accuracy(logits, labels, 1)
        top3_correct += top_k_accuracy(logits, labels, 3)
        top5_correct += top_k_accuracy(logits, labels, 5)
        total += batch_size

    return {
        "loss": total_loss / total,
        "top1": top1_correct / total,
        "top3": top3_correct / total,
        "top5": top5_correct / total,
    }


def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    top1_correct = 0
    top3_correct = 0
    top5_correct = 0
    total = 0

    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)

            logits, _ = model(features)
            loss = criterion(logits, labels)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            top1_correct += top_k_accuracy(logits, labels, 1)
            top3_correct += top_k_accuracy(logits, labels, 3)
            top5_correct += top_k_accuracy(logits, labels, 5)
            total += batch_size

            predictions = torch.argmax(logits, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    return {
        "loss": total_loss / total,
        "top1": top1_correct / total,
        "top3": top3_correct / total,
        "top5": top5_correct / total,
        "labels": np.array(all_labels),
        "predictions": np.array(all_predictions),
    }


def save_history_csv(history, output_path):
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "epoch",
            "train_loss",
            "val_loss",
            "train_top1",
            "val_top1",
            "train_top3",
            "val_top3",
            "train_top5",
            "val_top5",
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in history:
            writer.writerow(row)


def plot_loss(history, output_path):
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_loss, label="Training Loss", linewidth=2)
    plt.plot(epochs, val_loss, label="Validation Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("INCLUDE EfficientNet + MediaPipe Training and Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_accuracy(history, output_path):
    epochs = [row["epoch"] for row in history]
    train_acc = [row["train_top1"] for row in history]
    val_acc = [row["val_top1"] for row in history]

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_acc, label="Training Accuracy", linewidth=2)
    plt.plot(epochs, val_acc, label="Validation Accuracy", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Top-1 Accuracy")
    plt.title("INCLUDE EfficientNet + MediaPipe Training and Validation Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, id_to_label, output_path):
    labels = list(range(NUM_CLASSES))
    display_labels = [id_to_label.get(i, str(i)) for i in labels]

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(24, 24))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=display_labels,
    )

    disp.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=90,
        colorbar=True,
        values_format="d",
    )

    plt.title("INCLUDE EfficientNet + MediaPipe Validation Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def save_final_metrics(metrics, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("INCLUDE EfficientNet + MediaPipe Random Split Final Validation Metrics\n")
        f.write("====================================================================\n")
        f.write(f"Validation Loss : {metrics['loss']:.6f}\n")
        f.write(f"Top-1 Accuracy  : {metrics['top1']:.6f}\n")
        f.write(f"Top-3 Accuracy  : {metrics['top3']:.6f}\n")
        f.write(f"Top-5 Accuracy  : {metrics['top5']:.6f}\n")


def main():
    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = SignFeatureDataset(METADATA_CSV)

    val_size = int(len(dataset) * VAL_SPLIT)
    train_size = len(dataset) - val_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = BiLSTMAttentionClassifier().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_top1 = 0.0
    history = []

    model_path = OUTPUT_DIR / "include_efficientnet_random_best_bilstm_attention_model.pth"
    loss_plot_path = OUTPUT_DIR / "include_efficientnet_random_training_curves_loss.png"
    acc_plot_path = OUTPUT_DIR / "include_efficientnet_random_training_curves_accuracy.png"
    cm_path = OUTPUT_DIR / "include_efficientnet_random_confusion_matrix.png"
    history_path = OUTPUT_DIR / "include_efficientnet_random_training_history.csv"
    metrics_path = OUTPUT_DIR / "include_efficientnet_random_final_metrics.txt"

    print(f"Device      : {device}")
    print(f"Feature dir : {FEATURE_DIR}")
    print(f"Samples     : {len(dataset)}")
    print(f"Train       : {train_size}")
    print(f"Validation  : {val_size}")
    print(f"Classes     : {NUM_CLASSES}")
    print(f"Output dir  : {OUTPUT_DIR}")

    for epoch in range(1, EPOCHS + 1):
        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        val_metrics = evaluate(
            model,
            val_loader,
            criterion,
            device,
        )

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
            "train_top1": train_metrics["top1"],
            "val_top1": val_metrics["top1"],
            "train_top3": train_metrics["top3"],
            "val_top3": val_metrics["top3"],
            "train_top5": train_metrics["top5"],
            "val_top5": val_metrics["top5"],
        }

        history.append(row)

        print(
            f"Epoch [{epoch:03d}/{EPOCHS}] "
            f"Train Loss: {train_metrics['loss']:.4f} "
            f"Train Acc: {train_metrics['top1']:.4f} "
            f"Val Loss: {val_metrics['loss']:.4f} "
            f"Val Acc: {val_metrics['top1']:.4f} "
            f"Val Top-3: {val_metrics['top3']:.4f} "
            f"Val Top-5: {val_metrics['top5']:.4f}"
        )

        if val_metrics["top1"] > best_val_top1:
            best_val_top1 = val_metrics["top1"]

            torch.save({
                "model_state_dict": model.state_dict(),
                "num_classes": NUM_CLASSES,
                "feature_dim": FEATURE_DIM,
                "n_frames": N_FRAMES,
                "best_val_top1": best_val_top1,
                "id_to_label": dataset.id_to_label,
            }, model_path)

            print(f"Saved best model: {model_path}")

    final_val_metrics = evaluate(
        model,
        val_loader,
        criterion,
        device,
    )

    save_history_csv(history, history_path)
    plot_loss(history, loss_plot_path)
    plot_accuracy(history, acc_plot_path)

    plot_confusion_matrix(
        final_val_metrics["labels"],
        final_val_metrics["predictions"],
        dataset.id_to_label,
        cm_path,
    )

    save_final_metrics(final_val_metrics, metrics_path)

    print("Training complete")
    print(f"Best Val Top-1 : {best_val_top1:.4f}")
    print(f"Final Val Top-1: {final_val_metrics['top1']:.4f}")
    print(f"Final Val Top-3: {final_val_metrics['top3']:.4f}")
    print(f"Final Val Top-5: {final_val_metrics['top5']:.4f}")

    print(f"Saved model    : {model_path}")
    print(f"Saved loss     : {loss_plot_path}")
    print(f"Saved accuracy : {acc_plot_path}")
    print(f"Saved matrix   : {cm_path}")
    print(f"Saved history  : {history_path}")
    print(f"Saved metrics  : {metrics_path}")


if __name__ == "__main__":
    main()