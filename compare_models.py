"""
Comparison Script for RNN and LSTM Models
Loads saved models and creates comprehensive comparison
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import json
import os

# Create comparison results directory
os.makedirs('results/comparison', exist_ok=True)

# Try to load models (if they exist)
models_data = {}

print("="*60)
print("MODEL COMPARISON - Human Activity Recognition")
print("="*60)

# Load class names from one of the models
from load_data import load_har_data
_, _, _, _, _, class_names, num_classes = load_har_data()

# Check which models exist and load their results
model_files = {
    'RNN': 'results/rnn/rnn_model.h5',
    'LSTM': 'results/lstm/lstm_model.h5'
}

print("\nChecking for saved models...")
for model_name, model_file in model_files.items():
    if os.path.exists(model_file):
        print(f"[OK] {model_name} model found")
        models_data[model_name] = {'file': model_file, 'exists': True}
    else:
        print(f"[X] {model_name} model not found - run {model_name.lower()}_model.py first")
        models_data[model_name] = {'exists': False}

if not any(data['exists'] for data in models_data.values()):
    print("\nNo models found! Please run the individual model scripts first:")
    print("  python rnn_model.py")
    print("  python lstm_model.py")
    exit(1)

# Load and evaluate each model
from load_data import load_har_data, normalize_data, reshape_for_rnn_lstm
import tensorflow as tf
from tensorflow import keras

X_train, X_test, y_train, y_test, label_encoder, class_names, num_classes = load_har_data()
X_train, X_test, scaler = normalize_data(X_train, X_test)

results = {}

# RNN
if models_data['RNN']['exists']:
    print("Evaluating RNN model...")
    rnn_model = keras.models.load_model('results/rnn/rnn_model.h5')
    X_train_rnn, X_test_rnn = reshape_for_rnn_lstm(X_train, X_test, timesteps=51, features_per_step=11)
    rnn_loss, rnn_acc = rnn_model.evaluate(X_test_rnn, keras.utils.to_categorical(y_test, num_classes), verbose=0)
    rnn_pred = np.argmax(rnn_model.predict(X_test_rnn, verbose=0), axis=1)
    results['RNN'] = {'accuracy': rnn_acc, 'loss': rnn_loss, 'predictions': rnn_pred}

# LSTM
if models_data['LSTM']['exists']:
    print("Evaluating LSTM model...")
    lstm_model = keras.models.load_model('results/lstm/lstm_model.h5')
    X_train_lstm, X_test_lstm = reshape_for_rnn_lstm(X_train, X_test, timesteps=51, features_per_step=11)
    lstm_loss, lstm_acc = lstm_model.evaluate(X_test_lstm, keras.utils.to_categorical(y_test, num_classes), verbose=0)
    lstm_pred = np.argmax(lstm_model.predict(X_test_lstm, verbose=0), axis=1)
    results['LSTM'] = {'accuracy': lstm_acc, 'loss': lstm_loss, 'predictions': lstm_pred}

# Print comparison table
print("\n" + "="*60)
print("MODEL COMPARISON RESULTS")
print("="*60)
print(f"\n{'Model':<10} {'Accuracy':<15} {'Loss':<15}")
print("-" * 40)
for model_name, result in results.items():
    print(f"{model_name:<10} {result['accuracy']:<15.4f} {result['loss']:<15.4f}")

# Find best model
if results:
    best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
    print(f"\n[WINNER] Best Model: {best_model[0]} with {best_model[1]['accuracy']:.4f} accuracy")

# Visualizations
fig = plt.figure(figsize=(18, 8))

# 1. Accuracy Comparison
ax1 = plt.subplot(2, 2, 1)
models_list = list(results.keys())
accuracies = [results[m]['accuracy'] for m in models_list]
colors = ['#3498db', '#2ecc71']
bars = ax1.bar(models_list, accuracies, color=colors[:len(models_list)], alpha=0.8)
ax1.set_ylabel('Accuracy', fontsize=12)
ax1.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
ax1.set_ylim([0, 1])
ax1.grid(True, alpha=0.3, axis='y')
for bar, acc in zip(bars, accuracies):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
             f'{acc:.4f}', ha='center', va='bottom', fontsize=10)

# 2. Loss Comparison
ax2 = plt.subplot(2, 2, 2)
losses = [results[m]['loss'] for m in models_list]
bars = ax2.bar(models_list, losses, color=colors[:len(models_list)], alpha=0.8)
ax2.set_ylabel('Loss', fontsize=12)
ax2.set_title('Model Loss Comparison', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3, axis='y')
for bar, loss in zip(bars, losses):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
             f'{loss:.4f}', ha='center', va='bottom', fontsize=10)

# 3. Confusion Matrices
cmap_list = ['Blues', 'Greens']
for idx, (model_name, result) in enumerate(results.items()):
    ax = plt.subplot(2, 2, 3 + idx)
    cm = confusion_matrix(y_test, result['predictions'])
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap_list[idx], ax=ax,
                xticklabels=class_names, yticklabels=class_names)
    ax.set_title(f'{model_name}\nAcc: {result["accuracy"]:.4f}', 
                 fontsize=12, fontweight='bold')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

plt.tight_layout()
# Create comparison results directory
os.makedirs('results/comparison', exist_ok=True)
comparison_path = os.path.join('results/comparison', 'model_comparison.png')
plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
print(f"\nComparison visualization saved to '{comparison_path}'")

# Save results to JSON
results_summary = {}
for model_name, result in results.items():
    results_summary[model_name] = {
        'accuracy': float(result['accuracy']),
        'loss': float(result['loss'])
    }

summary_path = os.path.join('results/comparison', 'results_summary.json')
with open(summary_path, 'w') as f:
    json.dump(results_summary, f, indent=4)

print(f"Results summary saved to '{summary_path}'")
print("\n" + "="*60)
print("COMPARISON COMPLETED")
print("="*60)

