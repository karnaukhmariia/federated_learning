import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

def preprocess_rice_data(filepath='data/raw/riceClassification.csv'):
    df = pd.read_csv(filepath)
    
    if 'id' in df.columns:
        df = df.drop('id', axis=1)
    
    # separate features and target
    X = df.drop('Class', axis=1).values
    y = df['Class'].values

    print(f"Missing values: {df.isna().sum().sum()}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Rice Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Class distribution: {np.bincount(y) / len(y)}")
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    
    return X_train, X_test, y_train, y_test, X_scaled, y

def preprocess_bank_data(filepath='data/raw/new_train.csv'):
    df = pd.read_csv(filepath)
    
    # droping as they recommended on kaggle to avoid data leakage
    if 'duration' in df.columns:
        df = df.drop('duration', axis=1)
    
    df['y'] = df['y'].map({'yes': 1, 'no': 0})
    
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    X = df.drop('y', axis=1).values
    y = df['y'].values

    print(f"Missing values: {df.isna().sum().sum()}")
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Bank Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Class distribution: {np.bincount(y) / len(y)}")
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    
    return X_train, X_test, y_train, y_test, X_scaled, y

def save_preprocessed_data():
    X_train_rice, X_test_rice, y_train_rice, y_test_rice, X_full_rice, y_full_rice = preprocess_rice_data()
    X_train_bank, X_test_bank, y_train_bank, y_test_bank, X_full_bank, y_full_bank = preprocess_bank_data()
    
    np.savez('data/processed/preprocessed_rice.npz',
             X_train=X_train_rice, X_test=X_test_rice,
             y_train=y_train_rice, y_test=y_test_rice,
             X_full=X_full_rice, y_full=y_full_rice)
    
    np.savez('data/processed/preprocessed_bank.npz',
             X_train=X_train_bank, X_test=X_test_bank,
             y_train=y_train_bank, y_test=y_test_bank,
             X_full=X_full_bank, y_full=y_full_bank)
        
    return True

if __name__ == "__main__":
    save_preprocessed_data()