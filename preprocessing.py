import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from utils import make_circles, train_test_split
import tensorflow as tf



def preprocess_smoking_data(filepath='data/raw/smoking.csv'):
    """Preprocess Body Signal of Smoking dataset"""
    
    df = pd.read_csv(filepath)
    
    print(f"Missing values: {df.isnull().sum().sum()}")
    
    imputer = SimpleImputer(strategy='median')
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    target = 'smoking'
    if target in numeric_cols:
        numeric_cols = numeric_cols.drop(target)
    
    df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
    
    categorical_cols = df.select_dtypes(include=['object']).columns
    if len(categorical_cols) > 0:
        df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    X = df.drop(target, axis=1).values
    y = df[target].values
    
    print(f"Class distribution: {np.bincount(y) / len(y)}")
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Preprocessed: {X_train.shape[0]} train, {X_test.shape[0]} test")
    print(f"Features: {X_train.shape[1]}")
    print(f"Smoking rate: {np.mean(y_train==1)*100:.1f}%")
    
    return X_train, X_test, y_train, y_test, X_scaled, y, scaler

def preprocess_rice_data(filepath='data/raw/riceClassification.csv'):
    df = pd.read_csv(filepath)
    
    if 'id' in df.columns:
        df = df.drop('id', axis=1)
    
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

def save_preprocessed_data():
    X_train_rice, X_test_rice, y_train_rice, y_test_rice, X_full_rice, y_full_rice = preprocess_rice_data()
    
    np.savez('data/processed/preprocessed_rice.npz',
             X_train=X_train_rice, X_test=X_test_rice,
             y_train=y_train_rice, y_test=y_test_rice,
             X_full=X_full_rice, y_full=y_full_rice)
    
    X_train_smoking, X_test_smoking, y_train_smoking, y_test_smoking, X_full_smoking, y_full_smoking, _ = preprocess_smoking_data()
    np.savez('data/processed/preprocessed_smoking.npz',
             X_train=X_train_smoking, X_test=X_test_smoking,
             y_train=y_train_smoking, y_test=y_test_smoking,
             X_full=X_full_smoking, y_full=y_full_smoking)
        
    return True

def load_dataset_npz(dataset_name):    
    if dataset_name == 'rice':
        npz_path = 'data/processed/preprocessed_rice.npz'
    elif dataset_name == 'smoking':
        npz_path = 'data/processed/preprocessed_smoking.npz'
    else:
        X, y = make_circles(n_samples=5000, noise=0.05, factor=0.5, random_state=42)
        y_onehot = tf.keras.utils.to_categorical(y, num_classes=2)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_onehot, test_size=0.2, random_state=42, stratify=y
        )
        return X_train, X_test, y_train, y_test
    
    data = np.load(npz_path)
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    print(f"{dataset_name}: Train={X_train.shape}, Test={X_test.shape}")
    
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    save_preprocessed_data()