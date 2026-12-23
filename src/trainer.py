import os
import time
import tracemalloc
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def train_and_evaluate_cnn(
    arch_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int = 6,
    lr: float = 0.0025,
) -> dict:
    """
    Виконує цикл навчання CNN, фіксує криві втрат і точності по епохах,
    заміряє час навчання (мс), пікову пам'ять (КБ), Accuracy (%), Macro F1-Score
    та будує матрицю плутанини (Confusion Matrix).
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_losses: list[float] = []
    val_losses: list[float] = []
    train_accs: list[float] = []
    val_accs: list[float] = []

    tracemalloc.start()
    start_time = time.perf_counter()

    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for x_batch, y_batch in train_loader:
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * x_batch.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == y_batch).sum().item())
            total += x_batch.size(0)

        train_losses.append(running_loss / max(total, 1))
        train_accs.append((correct / max(total, 1)) * 100.0)

        model.eval()
        v_loss = 0.0
        v_correct = 0
        v_total = 0
        with torch.no_grad():
            for x_val, y_val in test_loader:
                v_logits = model(x_val)
                loss_v = criterion(v_logits, y_val)
                v_loss += float(loss_v.item()) * x_val.size(0)
                v_preds = v_logits.argmax(dim=1)
                v_correct += int((v_preds == y_val).sum().item())
                v_total += x_val.size(0)

        val_losses.append(v_loss / max(v_total, 1))
        val_accs.append((v_correct / max(v_total, 1)) * 100.0)

    train_time_ms = (time.perf_counter() - start_time) * 1000.0
    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    total_mem_kb = (peak_py_bytes + param_bytes + buffer_bytes) / 1024.0

    model.eval()
    all_preds: list[int] = []
    all_targets: list[int] = []
    with torch.no_grad():
        for x_val, y_val in test_loader:
            preds = model(x_val).argmax(dim=1).cpu().numpy().tolist()
            all_preds.extend(preds)
            all_targets.extend(y_val.cpu().numpy().tolist())

    acc = float(accuracy_score(all_targets, all_preds) * 100.0)
    f1 = float(f1_score(all_targets, all_preds, average="macro"))
    cm = confusion_matrix(all_targets, all_preds, labels=[0, 1]).tolist()
    num_params = sum(p.numel() for p in model.parameters())

    return {
        "arch_name": arch_name,
        "accuracy": acc,
        "f1_score": f1,
        "train_time_ms": train_time_ms,
        "memory_kb": total_mem_kb,
        "num_params": num_params,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accs": train_accs,
        "val_accs": val_accs,
        "confusion_matrix": cm,
    }


def print_comparison_table(results: list[dict]):
    """Виводить порівняльну таблицю класифікації CNN згідно з Розділом 5 методичних вказівок."""
    col_arch = "Архітектура CNN"
    col_acc = "Accuracy (%)"
    col_f1 = "F1-Score"
    col_time = "Час навчання (мс)"
    col_mem = "Пам'ять (КБ)"
    header = (
        f"{col_arch:<24} | "
        f"{col_acc:<14} | "
        f"{col_f1:<10} | "
        f"{col_time:<18} | "
        f"{col_mem:<14}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['arch_name']:<24} | "
            f"{r['accuracy']:>12.2f}% | "
            f"{r['f1_score']:>10.4f} | "
            f"{r['train_time_ms']:>14.2f} мс | "
            f"{r['memory_kb']:>10.1f} КБ"
        )
    print("-" * len(header))


def save_report_visualizations(
    results: list[dict],
    sample_paths: list[str],
    sample_labels: list[int],
    out_dir: str = "report_plots",
):
    """
    Зберігає три ілюстрації для звіту та README.md:
      1) sample_macro_defects.png     - приклади вхідних макрознімків 256x256 px (класи 0 та 1);
      2) loss_and_accuracy_curves.png - криві втрат (Loss) та точності навчання обох архітектур;
      3) confusion_matrices.png       - матриці плутанини CNN (LeNet-5) та Custom ResNet.
    """
    os.makedirs(out_dir, exist_ok=True)

    ok_paths = [p for p, y in zip(sample_paths, sample_labels) if y == 0][:2]
    crack_paths = [p for p, y in zip(sample_paths, sample_labels) if y == 1][:2]
    chosen = [
        (ok_paths[0], "Клас 0: No Defect (норма)"),
        (ok_paths[1], "Клас 0: No Defect (відблиск)"),
        (crack_paths[0], "Клас 1: Crack Defect (мікротріщина)"),
        (crack_paths[1], "Клас 1: Crack Defect (тріщина + деформація)"),
    ]

    fig_s, axes_s = plt.subplots(1, 4, figsize=(12.0, 3.3))
    for ax, (p, title) in zip(axes_s, chosen):
        bgr = cv2.imread(p)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(rgb)
        ax.set_title(title, fontsize=9.2, fontweight="bold")
        ax.set_xlabel("256 px", fontsize=8)
        ax.set_xticks([0, 128, 255])
        ax.set_yticks([0, 128, 255])
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "sample_macro_defects.png"), dpi=180)
    plt.close()

    fig_l, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))
    colors = ["#d95f02", "#1b9e77"]

    for r, col in zip(results, colors):
        ep = range(1, len(r["train_losses"]) + 1)
        ax1.plot(ep, r["train_losses"], linestyle="--", marker="o", markersize=4, color=col, alpha=0.75, label=f"{r['arch_name']} (Train)")
        ax1.plot(ep, r["val_losses"], linestyle="-", marker="s", markersize=4.5, linewidth=2.0, color=col, label=f"{r['arch_name']} (Val)")

    ax1.set_title("Динаміка функції втрат (Cross-Entropy Loss)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Епоха навчання", fontsize=9.5)
    ax1.set_ylabel("Loss", fontsize=9.5)
    ax1.grid(True, linestyle="--", alpha=0.55)
    ax1.legend(loc="upper right", fontsize=8.5)

    for r, col in zip(results, colors):
        ep = range(1, len(r["val_accs"]) + 1)
        ax2.plot(ep, r["val_accs"], marker="o", markersize=4.5, linewidth=2.1, color=col, label=f"{r['arch_name']} (Val Acc)")

    ax2.set_title("Зростання точності класифікації на тестовій вибірці", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Епоха навчання", fontsize=9.5)
    ax2.set_ylabel("Accuracy (%)", fontsize=9.5)
    ax2.set_ylim(45, 103)
    ax2.grid(True, linestyle="--", alpha=0.55)
    ax2.legend(loc="lower right", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "loss_and_accuracy_curves.png"), dpi=180)
    plt.close()

    fig_c, axes_c = plt.subplots(1, 2, figsize=(10.4, 4.3))
    class_names = ["0: No Defect", "1: Crack Defect"]
    cmaps = ["Oranges", "Blues"]

    for ax, r, cmap in zip(axes_c, results, cmaps):
        cm = np.array(r["confusion_matrix"])
        im = ax.imshow(cm, interpolation="nearest", cmap=cmap)
        ax.set_title(
            f"{r['arch_name']}\nAccuracy = {r['accuracy']:.2f}% | F1 = {r['f1_score']:.4f}",
            fontsize=10,
            fontweight="bold",
        )
        tick_marks = np.arange(len(class_names))
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels(class_names, fontsize=9)
        ax.set_yticklabels(class_names, fontsize=9)
        ax.set_ylabel("Істинний клас (Ground Truth)", fontsize=9.5)
        ax.set_xlabel("Передбачений клас (Predicted)", fontsize=9.5)

        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]}",
                    ha="center",
                    va="center",
                    fontsize=13,
                    fontweight="bold",
                    color="white" if cm[i, j] > thresh else "black",
                )
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrices.png"), dpi=180)
    plt.close()
