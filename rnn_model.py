"""
Recurrent Neural Network (RNN) Model for Human Activity Recognition
Uses SimpleRNN layers to process sequential patterns in features
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
from load_data import load_har_data, normalize_data, reshape_for_rnn_lstm

# Create results directory for RNN
RESULTS_DIR = 'results/rnn'
os.makedirs(RESULTS_DIR, exist_ok=True)

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("="*60)
print("RNN MODEL - Human Activity Recognition")
print("="*60)

# Load and preprocess data
X_train, X_test, y_train, y_test, label_encoder, class_names, num_classes = load_har_data()
X_train, X_test, scaler = normalize_data(X_train, X_test)

# Reshape for RNN (sequence format)
# Split 561 features into 51 timesteps × 11 features
X_train_rnn, X_test_rnn = reshape_for_rnn_lstm(X_train, X_test, timesteps=51, features_per_step=11)

# Convert labels to categorical
y_train_cat = keras.utils.to_categorical(y_train, num_classes)
y_test_cat = keras.utils.to_categorical(y_test, num_classes)

print(f"\nInput shape: {X_train_rnn.shape[1:]} (timesteps, features)")
print(f"Output shape: {num_classes} classes")

# Create RNN model
def create_rnn_model(input_shape, num_classes):
    """
    Create Recurrent Neural Network model
    
    Architecture:
    - SimpleRNN layers to process sequential data
    - Dense layers for classification
    """
    model = models.Sequential([
        # First RNN layer
        layers.SimpleRNN(64, return_sequences=True, input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        # Second RNN layer
        layers.SimpleRNN(32, return_sequences=True),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        # Third RNN layer (last one, no return_sequences)
        layers.SimpleRNN(32),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        # Dense layers
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.3),
        
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

# Create model
rnn_model = create_rnn_model(X_train_rnn.shape[1:], num_classes)
rnn_model.summary()

# Compile model
rnn_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Callbacks
callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=0.00001,
        verbose=1
    )
]

# Train model
print("\n" + "="*60)
print("TRAINING RNN MODEL")
print("="*60)

history = rnn_model.fit(
    X_train_rnn, y_train_cat,
    batch_size=32,
    epochs=100,
    validation_data=(X_test_rnn, y_test_cat),
    callbacks=callbacks,
    verbose=1
)

# Evaluate model
print("\n" + "="*60)
print("EVALUATING RNN MODEL")
print("="*60)

test_loss, test_accuracy = rnn_model.evaluate(X_test_rnn, y_test_cat, verbose=0)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")

# Predictions
y_pred = rnn_model.predict(X_test_rnn, verbose=0)
y_pred_classes = np.argmax(y_pred, axis=1)

# Classification report
print("\n" + "="*60)
print("CLASSIFICATION REPORT")
print("="*60)
print(classification_report(y_test, y_pred_classes, target_names=class_names))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred_classes)

# Visualizations
plt.figure(figsize=(15, 5))

# Training history
plt.subplot(1, 3, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
plt.title('RNN - Accuracy', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 2)
plt.plot(history.history['loss'], label='Train Loss', linewidth=2)
plt.plot(history.history['val_loss'], label='Val Loss', linewidth=2)
plt.title('RNN - Loss', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

# Confusion matrix
plt.subplot(1, 3, 3)
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', 
            xticklabels=class_names, yticklabels=class_names)
plt.title(f'RNN Confusion Matrix\nAccuracy: {test_accuracy:.4f}', 
          fontsize=14, fontweight='bold')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)

plt.tight_layout()
results_path = os.path.join(RESULTS_DIR, 'rnn_results.png')
plt.savefig(results_path, dpi=300, bbox_inches='tight')
print(f"\nResults saved to '{results_path}'")

# Save model
model_path = os.path.join(RESULTS_DIR, 'rnn_model.h5')
rnn_model.save(model_path)
print(f"Model saved to '{model_path}'")

print("\n" + "="*60)
print("RNN MODEL COMPLETED")
print("="*60)

