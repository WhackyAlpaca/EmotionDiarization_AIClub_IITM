import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report


class MetricsTracker:
    def __init__(self, num_classes, class_names):
        self.num_classes = num_classes
        self.class_names = class_names
        self.reset()

    def reset(self):
        self.all_preds, self.all_labels, self.all_languages, self.losses = [], [], [], []
        self.batch_times = []

    def update(self, preds, labels, loss, languages=None, batch_time=None):
        self.all_preds.extend(preds.cpu().numpy())
        self.all_labels.extend(labels.cpu().numpy())
        self.losses.append(loss)
        if languages:
            self.all_languages.extend(languages)
        if batch_time is not None:
            self.batch_times.append(batch_time)

    def compute(self):
        preds, labels = np.array(self.all_preds), np.array(self.all_labels)
        cm = confusion_matrix(labels, preds, labels=range(self.num_classes))
        report = classification_report(
            labels, preds, target_names=self.class_names, output_dict=True, zero_division=0
        )
        avg_latency = np.mean(self.batch_times) if self.batch_times else 0
        return {
            "accuracy": (preds == labels).mean(),
            "loss": np.mean(self.losses),
            "confusion_matrix": cm,
            "macro_f1": report["macro avg"]["f1-score"],
            "avg_latency_ms": avg_latency * 1000,
        }

    def print_summary(self, phase="Train"):
        m = self.compute()
        print(f"\n{'='*60}\n{phase} Metrics\n{'='*60}")
        print(f"Loss: {m['loss']:.4f} | Acc: {m['accuracy']:.4f} | F1: {m['macro_f1']:.4f}")
        if m["avg_latency_ms"] > 0:
            print(f"Avg Latency: {m['avg_latency_ms']:.2f} ms/batch")
        return m


def plot_confusion_matrix(cm, class_names, epoch, phase, save_dir="plots"):
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Confusion Matrix - Epoch {epoch} ({phase})")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.savefig(f"{save_dir}/cm_epoch{epoch}_{phase.lower()}.png", dpi=150, bbox_inches="tight")
    plt.close()
