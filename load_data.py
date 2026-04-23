"""
Data Loading and Preprocessing Utility for HAR Dataset
Shared functions for all models
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

def load_har_data(train_path='data/train.csv', test_path='data/test.csv'):
    """
    Load HAR dataset from CSV files
    
    Returns:
        X_train, X_test, y_train, y_test, label_encoder
    """
    print("Loading HAR dataset...")
    
    # Load data
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    print(f"Training samples: {len(train_df)}")
    print(f"Test samples: {len(test_df)}")
    
    # Separate features and labels
    # Last column is Activity, second to last is subject
    X_train = train_df.iloc[:, :-2].values  # All features except subject and Activity
    y_train = train_df.iloc[:, -1].values    # Activity column
    
    X_test = test_df.iloc[:, :-2].values
    y_test = test_df.iloc[:, -1].values
    
    print(f"Number of features: {X_train.shape[1]}")
    print(f"Activities: {np.unique(y_train)}")
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)
    
    # Get class names
    class_names = label_encoder.classes_
    num_classes = len(class_names)
    
    print(f"Number of classes: {num_classes}")
    print(f"Class names: {class_names}")
    
    return X_train, X_test, y_train_encoded, y_test_encoded, label_encoder, class_names, num_classes


def normalize_data(X_train, X_test):
    """
    Normalize features using StandardScaler
    
    Returns:
        X_train_scaled, X_test_scaled, scaler
    """
    print("Normalizing data...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Normalized training shape: {X_train_scaled.shape}")
    print(f"Normalized test shape: {X_test_scaled.shape}")
    
    return X_train_scaled, X_test_scaled, scaler


def reshape_for_rnn_lstm(X_train, X_test, timesteps=51, features_per_step=11):
    """
    Reshape data for RNN/LSTM
    Split 561 features into timesteps
    
    Args:
        timesteps: Number of time steps
        features_per_step: Number of features per time step
    
    Returns:
        X_train_seq, X_test_seq
    """
    print(f"Reshaping data for RNN/LSTM: {timesteps} timesteps × {features_per_step} features...")
    
    # Calculate total features needed
    total_features = timesteps * features_per_step
    
    if total_features > X_train.shape[1]:
        # Pad with zeros if needed
        pad_width = total_features - X_train.shape[1]
        X_train_padded = np.pad(X_train, ((0, 0), (0, pad_width)), mode='constant')
        X_test_padded = np.pad(X_test, ((0, 0), (0, pad_width)), mode='constant')
    else:
        # Truncate if needed
        X_train_padded = X_train[:, :total_features]
        X_test_padded = X_test[:, :total_features]
    
    # Reshape to sequence format
    X_train_seq = X_train_padded.reshape(X_train_padded.shape[0], timesteps, features_per_step)
    X_test_seq = X_test_padded.reshape(X_test_padded.shape[0], timesteps, features_per_step)
    
    print(f"RNN/LSTM training shape: {X_train_seq.shape}")
    print(f"RNN/LSTM test shape: {X_test_seq.shape}")
    
    return X_train_seq, X_test_seq


if __name__ == "__main__":
    # Test data loading
    X_train, X_test, y_train, y_test, le, class_names, num_classes = load_har_data()
    print("\nData loaded successfully!")
    print(f"Training set: {X_train.shape}, Labels: {y_train.shape}")
    print(f"Test set: {X_test.shape}, Labels: {y_test.shape}")

