"""
评估与可视化模块
对比 LightGBM 和 TCN 模型的预测性能
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


LABEL_NAMES = ["DOWN", "UP", "FLAT"]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """计算各项评估指标"""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "classification_report": classification_report(
            y_true, y_pred, target_names=LABEL_NAMES, digits=4, output_dict=True,
        ),
    }


def print_comparison(lgbm_metrics: dict, tcn_metrics: dict):
    """打印两个模型的对比结果"""
    print("\n" + "=" * 60)
    print("模型性能对比 (Model Comparison)")
    print("=" * 60)
    print(f"{'指标':<20} {'LightGBM':>12} {'TCN':>12}")
    print("-" * 60)
    print(f"{'Accuracy':<20} {lgbm_metrics['accuracy']:>12.4f} {tcn_metrics['accuracy']:>12.4f}")
    print(f"{'F1 (macro)':<20} {lgbm_metrics['f1_macro']:>12.4f} {tcn_metrics['f1_macro']:>12.4f}")
    print(f"{'F1 (weighted)':<20} {lgbm_metrics['f1_weighted']:>12.4f} {tcn_metrics['f1_weighted']:>12.4f}")
    print("=" * 60)

    # 各类别详细对比
    for cls in LABEL_NAMES:
        lgbm_f1 = lgbm_metrics["classification_report"].get(cls, {}).get("f1-score", 0)
        tcn_f1 = tcn_metrics["classification_report"].get(cls, {}).get("f1-score", 0)
        print(f"  {cls} F1: LightGBM={lgbm_f1:.4f}  TCN={tcn_f1:.4f}")


def plot_confusion_matrices(y_true: np.ndarray,
                            lgbm_pred: np.ndarray,
                            tcn_pred: np.ndarray,
                            save_path: str = None):
    """绘制两个模型的混淆矩阵"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, y_pred, title in [
        (axes[0], lgbm_pred, "LightGBM"),
        (axes[1], tcn_pred, "TCN"),
    ]:
        cm = confusion_matrix(y_true, y_pred)
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.set_title(f"{title} Confusion Matrix", fontsize=13)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        tick_marks = np.arange(len(LABEL_NAMES))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(LABEL_NAMES)
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(LABEL_NAMES)

        # 在格子中标注数字
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], "d"),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")

        ax.set_ylabel("True Label")
        ax.set_xlabel("Predicted Label")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"混淆矩阵已保存至 {save_path}")
    plt.show()


def plot_training_history(history, save_path: str = None):
    """绘制TCN训练曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    axes[0].plot(history.history["loss"], label="Train Loss")
    axes[0].plot(history.history["val_loss"], label="Val Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(history.history["accuracy"], label="Train Acc")
    axes[1].plot(history.history["val_accuracy"], label="Val Acc")
    axes[1].set_title("Training & Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"训练曲线已保存至 {save_path}")
    plt.show()


def plot_feature_importance(fi_df: pd.DataFrame, top_n: int = 20,
                            save_path: str = None):
    """绘制LightGBM特征重要度"""
    fi_top = fi_df.head(top_n)
    plt.figure(figsize=(10, 6))
    plt.barh(range(len(fi_top)), fi_top["importance"].values, align="center")
    plt.yticks(range(len(fi_top)), fi_top["feature"].values)
    plt.xlabel("Feature Importance (Gain)")
    plt.title(f"Top {top_n} Feature Importance (LightGBM)")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"特征重要度已保存至 {save_path}")
    plt.show()
