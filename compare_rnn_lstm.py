"""
Generate side-by-side comparison plots for RNN vs LSTM models.
Uses metrics exported by detailed_analysis.py (detailed_metrics.json).
"""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

RESULTS_DIR = Path("results")
DETAILED_JSON = RESULTS_DIR / "detailed_analysis" / "detailed_metrics.json"
OUTPUT_DIR = RESULTS_DIR / "comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = OUTPUT_DIR / "rnn_vs_lstm.png"


def load_metrics():
    if not DETAILED_JSON.exists():
        raise FileNotFoundError(
            f"Detailed metrics file not found: {DETAILED_JSON}\n"
            "Run detailed_analysis.py before generating comparison plots."
        )
    with open(DETAILED_JSON, "r") as f:
        data = json.load(f)
    try:
        rnn = data["RNN"]
        lstm = data["LSTM"]
    except KeyError as exc:
        raise KeyError("RNN and LSTM entries are required in detailed_metrics.json") from exc
    return rnn, lstm


def compute_summary(model_dict):
    per_class = model_dict["per_class"]
    f1_scores = [per_class[cls]["f1_score"] for cls in per_class]
    precisions = [per_class[cls]["precision"] for cls in per_class]
    recalls = [per_class[cls]["recall"] for cls in per_class]
    return {
        "accuracy": model_dict["accuracy"],
        "loss": model_dict["loss"],
        "mean_f1": float(np.mean(f1_scores)),
        "mean_precision": float(np.mean(precisions)),
        "mean_recall": float(np.mean(recalls)),
        "f1_scores": f1_scores,
        "precisions": precisions,
        "recalls": recalls,
        "class_names": list(per_class.keys()),
        "confusion_matrix": np.array(model_dict["confusion_matrix"]),
    }


def plot_rnn_vs_lstm(rnn_summary, lstm_summary):
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 3, figsize=(21, 14))

    # Overall metrics bar chart
    metrics = ["accuracy", "mean_f1", "mean_precision", "mean_recall"]
    rnn_values = [rnn_summary[m] for m in metrics]
    lstm_values = [lstm_summary[m] for m in metrics]

    x = np.arange(len(metrics))
    width = 0.35
    axes[0, 0].bar(x - width / 2, rnn_values, width, label="RNN", color="#e67e22", alpha=0.8)
    axes[0, 0].bar(x + width / 2, lstm_values, width, label="LSTM", color="#9b59b6", alpha=0.8)
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels([m.replace("_", " ").title() for m in metrics], rotation=20)
    axes[0, 0].set_ylim(0.8, 1.0)
    axes[0, 0].set_ylabel("Score")
    axes[0, 0].set_title("Overall Metrics Comparison", fontsize=14, fontweight="bold")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for i, (rnn_val, lstm_val) in enumerate(zip(rnn_values, lstm_values)):
        axes[0, 0].text(i - width/2, rnn_val + 0.005, f'{rnn_val:.3f}', 
                       ha='center', va='bottom', fontsize=9)
        axes[0, 0].text(i + width/2, lstm_val + 0.005, f'{lstm_val:.3f}', 
                       ha='center', va='bottom', fontsize=9)

    # Loss comparison
    axes[0, 1].bar(["RNN", "LSTM"], 
                   [rnn_summary["loss"], lstm_summary["loss"]], 
                   color=["#e67e22", "#9b59b6"], alpha=0.8)
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].set_title("Loss Comparison", fontsize=14, fontweight="bold")
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    for i, (model, loss) in enumerate(zip(["RNN", "LSTM"], 
                                         [rnn_summary["loss"], lstm_summary["loss"]])):
        axes[0, 1].text(i, loss + 0.01, f'{loss:.4f}', 
                       ha='center', va='bottom', fontsize=10, fontweight='bold')

    # Per-class F1 comparison
    class_names = rnn_summary["class_names"]
    rnn_f1 = rnn_summary["f1_scores"]
    lstm_f1 = lstm_summary["f1_scores"]
    idx = np.arange(len(class_names))
    axes[0, 2].bar(idx - width / 2, rnn_f1, width, label="RNN", color="#e67e22", alpha=0.8)
    axes[0, 2].bar(idx + width / 2, lstm_f1, width, label="LSTM", color="#9b59b6", alpha=0.8)
    axes[0, 2].set_xticks(idx)
    axes[0, 2].set_xticklabels(class_names, rotation=35, ha="right")
    axes[0, 2].set_ylim(0.75, 1.02)
    axes[0, 2].set_ylabel("F1-Score")
    axes[0, 2].set_title("Per-Class F1 Comparison", fontsize=14, fontweight="bold")
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3, axis='y')

    # Per-class Precision comparison
    rnn_prec = rnn_summary["precisions"]
    lstm_prec = lstm_summary["precisions"]
    axes[1, 0].bar(idx - width / 2, rnn_prec, width, label="RNN", color="#e67e22", alpha=0.8)
    axes[1, 0].bar(idx + width / 2, lstm_prec, width, label="LSTM", color="#9b59b6", alpha=0.8)
    axes[1, 0].set_xticks(idx)
    axes[1, 0].set_xticklabels(class_names, rotation=35, ha="right")
    axes[1, 0].set_ylim(0.75, 1.02)
    axes[1, 0].set_ylabel("Precision")
    axes[1, 0].set_title("Per-Class Precision Comparison", fontsize=14, fontweight="bold")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3, axis='y')

    # Per-class Recall comparison
    rnn_rec = rnn_summary["recalls"]
    lstm_rec = lstm_summary["recalls"]
    axes[1, 1].bar(idx - width / 2, rnn_rec, width, label="RNN", color="#e67e22", alpha=0.8)
    axes[1, 1].bar(idx + width / 2, lstm_rec, width, label="LSTM", color="#9b59b6", alpha=0.8)
    axes[1, 1].set_xticks(idx)
    axes[1, 1].set_xticklabels(class_names, rotation=35, ha="right")
    axes[1, 1].set_ylim(0.75, 1.02)
    axes[1, 1].set_ylabel("Recall")
    axes[1, 1].set_title("Per-Class Recall Comparison", fontsize=14, fontweight="bold")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3, axis='y')

    # Confusion matrix difference heatmap (normalized)
    cm_rnn = rnn_summary["confusion_matrix"]
    cm_lstm = lstm_summary["confusion_matrix"]
    cm_rnn_norm = cm_rnn / cm_rnn.sum(axis=1, keepdims=True)
    cm_lstm_norm = cm_lstm / cm_lstm.sum(axis=1, keepdims=True)
    diff = cm_rnn_norm - cm_lstm_norm

    sns.heatmap(
        diff,
        cmap="coolwarm",
        center=0,
        annot=True,
        fmt=".2f",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[1, 2],
        cbar_kws={"label": "RNN - LSTM"},
    )
    axes[1, 2].set_title("Confusion Matrix Difference (Normalized)", fontsize=14, fontweight="bold")
    axes[1, 2].set_xlabel("Predicted Class")
    axes[1, 2].set_ylabel("Actual Class")
    axes[1, 2].set_xticklabels(axes[1, 2].get_xticklabels(), rotation=45, ha="right")
    
    plt.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    print(f"RNN vs LSTM comparison saved to '{OUTPUT_PATH}'")


def print_comparison_summary(rnn_summary, lstm_summary):
    """Print a detailed comparison summary to console."""
    print("\n" + "="*60)
    print("RNN vs LSTM COMPARISON SUMMARY")
    print("="*60)
    
    print(f"\n{'Metric':<25} {'RNN':<15} {'LSTM':<15} {'Winner':<10}")
    print("-" * 65)
    
    # Accuracy
    acc_winner = "RNN" if rnn_summary["accuracy"] > lstm_summary["accuracy"] else "LSTM"
    print(f"{'Accuracy':<25} {rnn_summary['accuracy']:<15.4f} {lstm_summary['accuracy']:<15.4f} {acc_winner:<10}")
    
    # Loss (lower is better)
    loss_winner = "RNN" if rnn_summary["loss"] < lstm_summary["loss"] else "LSTM"
    print(f"{'Loss':<25} {rnn_summary['loss']:<15.4f} {lstm_summary['loss']:<15.4f} {loss_winner:<10}")
    
    # Mean F1
    f1_winner = "RNN" if rnn_summary["mean_f1"] > lstm_summary["mean_f1"] else "LSTM"
    print(f"{'Mean F1-Score':<25} {rnn_summary['mean_f1']:<15.4f} {lstm_summary['mean_f1']:<15.4f} {f1_winner:<10}")
    
    # Mean Precision
    prec_winner = "RNN" if rnn_summary["mean_precision"] > lstm_summary["mean_precision"] else "LSTM"
    print(f"{'Mean Precision':<25} {rnn_summary['mean_precision']:<15.4f} {lstm_summary['mean_precision']:<15.4f} {prec_winner:<10}")
    
    # Mean Recall
    rec_winner = "RNN" if rnn_summary["mean_recall"] > lstm_summary["mean_recall"] else "LSTM"
    print(f"{'Mean Recall':<25} {rnn_summary['mean_recall']:<15.4f} {lstm_summary['mean_recall']:<15.4f} {rec_winner:<10}")
    
    print("\n" + "-"*65)
    print("Per-Class F1-Score Comparison:")
    print(f"{'Class':<25} {'RNN F1':<15} {'LSTM F1':<15} {'Winner':<10}")
    print("-" * 65)
    
    class_names = rnn_summary["class_names"]
    for i, class_name in enumerate(class_names):
        rnn_f1 = rnn_summary["f1_scores"][i]
        lstm_f1 = lstm_summary["f1_scores"][i]
        winner = "RNN" if rnn_f1 > lstm_f1 else ("LSTM" if lstm_f1 > rnn_f1 else "Tie")
        print(f"{class_name:<25} {rnn_f1:<15.4f} {lstm_f1:<15.4f} {winner:<10}")
    
    print("\n" + "="*60)
    
    # Overall winner
    rnn_wins = sum([
        rnn_summary["accuracy"] > lstm_summary["accuracy"],
        rnn_summary["mean_f1"] > lstm_summary["mean_f1"],
        rnn_summary["mean_precision"] > lstm_summary["mean_precision"],
        rnn_summary["mean_recall"] > lstm_summary["mean_recall"],
    ])
    
    overall_winner = "RNN" if rnn_wins >= 2 else "LSTM"
    print(f"\nOverall Winner: {overall_winner}")
    print("="*60 + "\n")


if __name__ == "__main__":
    print("="*60)
    print("RNN vs LSTM COMPARISON")
    print("="*60)
    
    try:
        rnn, lstm = load_metrics()
        rnn_summary = compute_summary(rnn)
        lstm_summary = compute_summary(lstm)
        
        print_comparison_summary(rnn_summary, lstm_summary)
        plot_rnn_vs_lstm(rnn_summary, lstm_summary)
        
        print("Comparison completed successfully!")
        
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        print("\nPlease run detailed_analysis.py first to generate the metrics file.")
    except KeyError as e:
        print(f"\nERROR: {e}")
        print("\nPlease ensure both RNN and LSTM models have been trained and analyzed.")

