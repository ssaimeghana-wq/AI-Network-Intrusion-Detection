"""Preprocessing, training and inference for CIC-IDS2018 flow CSV data."""
import io
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DROP_COLUMNS = {"timestamp", "flow id", "src ip", "source ip", "dst ip", "destination ip"}


def read_csv(upload):
    """Read a CSV file-like object or path; normalize headers."""
    df = pd.read_csv(upload, low_memory=False)
    df.columns = df.columns.astype(str).str.strip()
    df = df.loc[:, ~df.columns.duplicated()].copy()
    if 'Label' not in df.columns:
        raise ValueError("Missing 'Label' column. Upload a labeled CIC-IDS2018 flow CSV.")
    return df


def prepare(df, max_rows=50000, seed=42):
    """Return numeric feature matrix and binary labels, with reproducible row sampling."""
    if 'Label' not in df.columns:
        raise ValueError("CSV must contain a 'Label' column.")
    data = df.dropna(subset=['Label']).drop_duplicates().copy()
    data['Label'] = data['Label'].astype(str).str.strip()
    data = data[data['Label'] != '']
    if len(data) > max_rows:
        # A random subset limits RAM usage in hosted demos.
        data = data.sample(n=max_rows, random_state=seed)
    y = (data['Label'].str.casefold() != 'benign').astype(int)
    feature_cols = [c for c in data.columns if c != 'Label' and c.casefold() not in DROP_COLUMNS]
    X = data[feature_cols].apply(pd.to_numeric, errors='coerce')
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.dropna(axis=1, how='all')
    if X.empty or X.shape[1] == 0:
        raise ValueError('No usable numeric features found.')
    if y.nunique() < 2:
        raise ValueError('Need both BENIGN and attack rows to train a binary classifier.')
    if y.value_counts().min() < 2:
        raise ValueError('Need at least two examples of each class.')
    return X, y, data['Label']


def train(X, y, trees=100):
    """Train with a stratified 80/20 split and leakage-safe preprocessing."""
    if len(y) < 10 or y.value_counts().min() < 5:
        raise ValueError('Provide at least 10 rows and 5 rows of each class for evaluation.')
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
        ('scaler', StandardScaler()),
        ('classifier', RandomForestClassifier(n_estimators=trees, class_weight='balanced',
                                               random_state=42, n_jobs=-1))
    ])
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    report = classification_report(y_test, pred, labels=[0,1],
                                   target_names=['BENIGN', 'ATTACK'],
                                   output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_test, pred, labels=[0,1])
    return pipeline, {'accuracy': accuracy_score(y_test, pred), 'report': report,
                      'matrix': matrix, 'train_rows': len(X_train),
                      'test_rows': len(X_test), 'features': list(X.columns)}


def predict_csv(model, csv_file, features):
    """Predict a new flow CSV using the exact training feature order."""
    df = pd.read_csv(csv_file, low_memory=False)
    df.columns = df.columns.astype(str).str.strip()
    df = df.loc[:, ~df.columns.duplicated()].copy()
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f'Missing {len(missing)} required columns, e.g. {missing[:5]}')
    X = df[features].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    result = df.copy()
    result['Prediction'] = np.where(model.predict(X) == 1, 'ATTACK', 'BENIGN')
    result['Attack_probability'] = model.predict_proba(X)[:, 1]
    return result
