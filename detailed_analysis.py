"""
Detailed Analysis Script
Generates comprehensive per-class metrics and additional insights
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
from load_data import load_har_data, normalize_data, reshape_for_rnn_lstm

# Create detailed analysis directory
ANALYSIS_DIR = 'results/detailed_analysis'
os.makedirs(ANALYSIS_DIR, exist_ok=True)

print("="*60)
print("DETAILED MODEL ANALYSIS")
print("="*60)

# Load data
X_train, X_test, y_train, y_test, label_encoder, class_names, num_classes = load_har_data()
X_train, X_test, scaler = normalize_data(X_train, X_test)

# Load models and generate detailed metrics
models_to_analyze = {
    'RNN': {
        'path': 'results/rnn/rnn_model.h5',
        'preprocess': lambda: (reshape_for_rnn_lstm(X_test, X_test, timesteps=51, features_per_step=11)[1], 
                               keras.utils.to_categorical(y_test, num_classes)),
        'reshape': 'rnn'
    },
    'LSTM': {
        'path': 'results/lstm/lstm_model.h5',
        'preprocess': lambda: (reshape_for_rnn_lstm(X_test, X_test, timesteps=51, features_per_step=11)[1], 
                               keras.utils.to_categorical(y_test, num_classes)),
        'reshape': 'rnn'
    }
}

detailed_results = {}

print("\n" + "="*60)
print("GENERATING DETAILED METRICS")
print("="*60)

for model_name, model_info in models_to_analyze.items():
    if not os.path.exists(model_info['path']):
        print(f"\n[SKIP] {model_name} model not found")
        continue
    
    print(f"\nAnalyzing {model_name}...")
    model = keras.models.load_model(model_info['path'])
    
    # Get preprocessed data
    X_test_processed, y_test_cat = model_info['preprocess']()
    
    # Predictions
    y_pred_proba = model.predict(X_test_processed, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Overall metrics
    test_loss, test_accuracy = model.evaluate(X_test_processed, y_test_cat, verbose=0)
    
    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=range(num_classes), zero_division=0
    )
    
    # Classification report
    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=range(num_classes))
    
    # Store results
    detailed_results[model_name] = {
        'accuracy': float(test_accuracy),
        'loss': float(test_loss),
        'per_class': {}
    }
    
    # Per-class details
    for i, class_name in enumerate(class_names):
        detailed_results[model_name]['per_class'][class_name] = {
            'precision': float(precision[i]),
            'recall': float(recall[i]),
            'f1_score': float(f1[i]),
            'support': int(support[i])
        }
    
    # Add confusion matrix
    detailed_results[model_name]['confusion_matrix'] = cm.tolist()
    
    print(f"  Accuracy: {test_accuracy:.4f}")
    print(f"  Loss: {test_loss:.4f}")

# Save detailed results to JSON
results_path = os.path.join(ANALYSIS_DIR, 'detailed_metrics.json')
with open(results_path, 'w') as f:
    json.dump(detailed_results, f, indent=4)
print(f"\nDetailed metrics saved to '{results_path}'")

# Create comprehensive comparison table
print("\n" + "="*60)
print("PER-CLASS PERFORMANCE COMPARISON")
print("="*60)

# Create DataFrame for per-class comparison
comparison_data = []
for model_name, results in detailed_results.items():
    for class_name, metrics in results['per_class'].items():
        comparison_data.append({
            'Model': model_name,
            'Class': class_name,
            'Precision': metrics['precision'],
            'Recall': metrics['recall'],
            'F1-Score': metrics['f1_score'],
            'Support': metrics['support']
        })

df_comparison = pd.DataFrame(comparison_data)

# Save to CSV
csv_path = os.path.join(ANALYSIS_DIR, 'per_class_comparison.csv')
df_comparison.to_csv(csv_path, index=False)
print(f"Per-class comparison saved to '{csv_path}'")

# Print summary table
print("\nPer-Class F1-Scores:")
print("-" * 80)
pivot_f1 = df_comparison.pivot(index='Class', columns='Model', values='F1-Score')
print(pivot_f1.round(4))

# Find best model per class
print("\n" + "="*60)
print("BEST MODEL PER CLASS (by F1-Score)")
print("="*60)
for class_name in class_names:
    class_data = df_comparison[df_comparison['Class'] == class_name]
    best = class_data.loc[class_data['F1-Score'].idxmax()]
    print(f"{class_name:25s}: {best['Model']:6s} (F1={best['F1-Score']:.4f})")

# Create visualization - split into metrics and confusion matrices to avoid overlap
# Metrics figure
fig_metrics = plt.figure(figsize=(28, 10))

ax1 = plt.subplot(1, 4, 1)
pivot_f1.plot(kind='bar', ax=ax1, width=0.75)
ax1.set_title('Per-Class F1-Score Comparison', fontsize=14, fontweight='bold')
ax1.set_xlabel('Activity Class')
ax1.set_ylabel('F1-Score')
ax1.legend(title='Model', bbox_to_anchor=(1.05, 1), loc='upper left')
ax1.set_xticklabels(ax1.get_xticklabels(), rotation=45, ha='right')
ax1.grid(True, alpha=0.3, axis='y')
ax1.set_ylim([0, 1])

ax2 = plt.subplot(1, 4, 2)
pivot_precision = df_comparison.pivot(index='Class', columns='Model', values='Precision')
pivot_precision.plot(kind='bar', ax=ax2, width=0.75)
ax2.set_title('Per-Class Precision Comparison', fontsize=14, fontweight='bold')
ax2.set_xlabel('Activity Class')
ax2.set_ylabel('Precision')
ax2.legend(title='Model', bbox_to_anchor=(1.05, 1), loc='upper left')
ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha='right')
ax2.grid(True, alpha=0.3, axis='y')
ax2.set_ylim([0, 1])

ax3 = plt.subplot(1, 4, 3)
pivot_recall = df_comparison.pivot(index='Class', columns='Model', values='Recall')
pivot_recall.plot(kind='bar', ax=ax3, width=0.75)
ax3.set_title('Per-Class Recall Comparison', fontsize=14, fontweight='bold')
ax3.set_xlabel('Activity Class')
ax3.set_ylabel('Recall')
ax3.legend(title='Model', bbox_to_anchor=(1.05, 1), loc='upper left')
ax3.set_xticklabels(ax3.get_xticklabels(), rotation=45, ha='right')
ax3.grid(True, alpha=0.3, axis='y')
ax3.set_ylim([0, 1])

ax4 = plt.subplot(1, 4, 4)
summary_metrics = pd.DataFrame({
    'Accuracy': [detailed_results[m]['accuracy'] for m in detailed_results.keys()],
    'Mean F1': [np.mean([detailed_results[m]['per_class'][c]['f1_score'] for c in class_names]) 
                for m in detailed_results.keys()]
}, index=list(detailed_results.keys()))
summary_metrics.plot(kind='bar', ax=ax4, width=0.75)
ax4.set_title('Overall Metrics Comparison', fontsize=14, fontweight='bold')
ax4.set_xlabel('Model')
ax4.set_ylabel('Score')
ax4.legend()
ax4.set_xticklabels(ax4.get_xticklabels(), rotation=45, ha='right')
ax4.grid(True, alpha=0.3, axis='y')
ax4.set_ylim([0, 1])

plt.tight_layout()
metrics_path = os.path.join(ANALYSIS_DIR, 'detailed_metrics_overview.png')
plt.savefig(metrics_path, dpi=300, bbox_inches='tight')
print(f"\nMetrics overview visualization saved to '{metrics_path}'")

# Confusion matrices figure
fig_cm, axes = plt.subplots(1, 2, figsize=(20, 8))
axes = axes.flatten()
cmap_list = ['Blues', 'Greens']

for idx, (model_name, results) in enumerate(detailed_results.items()):
    ax = axes[idx]
    cm = np.array(results['confusion_matrix'])
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap=cmap_list[idx], ax=ax,
                xticklabels=class_names, yticklabels=class_names, vmin=0, vmax=1)
    ax.set_title(f'{model_name} Confusion Matrix\nAccuracy: {results["accuracy"]:.4f}', 
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

plt.tight_layout()
cm_path = os.path.join(ANALYSIS_DIR, 'detailed_confusion_matrices.png')
plt.savefig(cm_path, dpi=300, bbox_inches='tight')
print(f"Confusion matrix visualization saved to '{cm_path}'")

# Create summary statistics
print("\n" + "="*60)
print("SUMMARY STATISTICS")
print("="*60)

summary_stats = {}
for model_name, results in detailed_results.items():
    f1_scores = [results['per_class'][cls]['f1_score'] for cls in class_names]
    precisions = [results['per_class'][cls]['precision'] for cls in class_names]
    recalls = [results['per_class'][cls]['recall'] for cls in class_names]
    
    summary_stats[model_name] = {
        'mean_f1': float(np.mean(f1_scores)),
        'std_f1': float(np.std(f1_scores)),
        'min_f1': float(np.min(f1_scores)),
        'max_f1': float(np.max(f1_scores)),
        'mean_precision': float(np.mean(precisions)),
        'mean_recall': float(np.mean(recalls))
    }
    
    print(f"\n{model_name}:")
    print(f"  Mean F1-Score: {summary_stats[model_name]['mean_f1']:.4f} ± {summary_stats[model_name]['std_f1']:.4f}")
    print(f"  F1-Score Range: [{summary_stats[model_name]['min_f1']:.4f}, {summary_stats[model_name]['max_f1']:.4f}]")
    print(f"  Mean Precision: {summary_stats[model_name]['mean_precision']:.4f}")
    print(f"  Mean Recall: {summary_stats[model_name]['mean_recall']:.4f}")

# Save summary statistics
summary_path = os.path.join(ANALYSIS_DIR, 'summary_statistics.json')
with open(summary_path, 'w') as f:
    json.dump(summary_stats, f, indent=4)
print(f"\nSummary statistics saved to '{summary_path}'")

# Identify problematic classes
print("\n" + "="*60)
print("PROBLEMATIC CLASSES ANALYSIS")
print("="*60)

# Find classes with lowest average F1 across all models
class_avg_f1 = {}
for class_name in class_names:
    avg_f1 = np.mean([detailed_results[model]['per_class'][class_name]['f1_score'] 
                     for model in detailed_results.keys()])
    class_avg_f1[class_name] = avg_f1

sorted_classes = sorted(class_avg_f1.items(), key=lambda x: x[1])
print("\nClasses ranked by average F1-Score (across all models):")
for i, (class_name, avg_f1) in enumerate(sorted_classes, 1):
    print(f"  {i}. {class_name:25s}: {avg_f1:.4f}")

print("\n" + "="*60)
print("DETAILED ANALYSIS COMPLETED")
print("="*60)
print(f"\nAll results saved to: {ANALYSIS_DIR}/")
print("  - detailed_metrics.json")
print("  - per_class_comparison.csv")
print("  - summary_statistics.json")
print("  - detailed_analysis.png")

