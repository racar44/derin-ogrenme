import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def set_seeds(seed=42):
    tf.random.set_seed(seed)
    np.random.seed(seed)


def load_data(drop_first=True):
    df = pd.read_csv('diabetes_prediction_dataset.csv')
    df_encoded = pd.get_dummies(df, columns=['gender', 'smoking_history'], drop_first=drop_first)
    X = df_encoded.drop(columns=['diabetes']).values.astype(np.float32)
    y = df_encoded['diabetes'].values.astype(np.float32)
    return X, y


def build_model(input_size, output_activation='sigmoid', loss='binary_crossentropy'):
    model = keras.Sequential([
        layers.Input(shape=(input_size,)),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation=output_activation)
    ])
    model.compile(optimizer='adam', loss=loss, metrics=['accuracy'])
    return model


def evaluate_predictions(y_true, y_pred_probs):
    y_pred_binary = (y_pred_probs >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred_binary)
    tn, fp, fn, tp = cm.ravel()

    precision = precision_score(y_true, y_pred_binary, zero_division=0)
    recall = recall_score(y_true, y_pred_binary, zero_division=0)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = f1_score(y_true, y_pred_binary, zero_division=0)
    auc = roc_auc_score(y_true, y_pred_probs)

    return {
        'TN': int(tn),
        'FP': int(fp),
        'FN': int(fn),
        'TP': int(tp),
        'Precision': round(float(precision), 4),
        'Recall': round(float(recall), 4),
        'Specificity': round(float(specificity), 4),
        'F1-Score': round(float(f1), 4),
        'AUC': round(float(auc), 4),
    }


def run_single_experiment(name, drop_first=True, use_scaler=True, output_activation='sigmoid', loss='binary_crossentropy'):
    set_seeds(42)
    X, y = load_data(drop_first=drop_first)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    if use_scaler:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    model = build_model(X.shape[1], output_activation=output_activation, loss=loss)
    model.fit(X_train, y_train, epochs=10, batch_size=64, validation_split=0.2, verbose=0)

    y_pred_probs = model.predict(X_test, verbose=0).flatten()
    metrics = evaluate_predictions(y_test, y_pred_probs)
    metrics['Deney'] = name
    return metrics


def run_kfold_experiment(name="3. 5 K-Fold", n_splits=5):
    set_seeds(42)
    X, y = load_data(drop_first=True)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    fold_metrics = []
    for train_idx, val_idx in skf.split(X, y):
        X_train_f, X_val_f = X[train_idx], X[val_idx]
        y_train_f, y_val_f = y[train_idx], y[val_idx]

        scaler = StandardScaler()
        X_train_f = scaler.fit_transform(X_train_f)
        X_val_f = scaler.transform(X_val_f)

        model = build_model(X.shape[1], output_activation='sigmoid', loss='binary_crossentropy')
        model.fit(X_train_f, y_train_f, epochs=10, batch_size=64, verbose=0)

        y_pred_probs = model.predict(X_val_f, verbose=0).flatten()
        fold_metrics.append(evaluate_predictions(y_val_f, y_pred_probs))

    df_folds = pd.DataFrame(fold_metrics)
    summary = {
        'Deney': name,
        'TN': round(float(df_folds['TN'].mean()), 1),
        'FP': round(float(df_folds['FP'].mean()), 1),
        'FN': round(float(df_folds['FN'].mean()), 1),
        'TP': round(float(df_folds['TP'].mean()), 1),
        'Precision': round(float(df_folds['Precision'].mean()), 4),
        'Recall': round(float(df_folds['Recall'].mean()), 4),
        'Specificity': round(float(df_folds['Specificity'].mean()), 4),
        'F1-Score': round(float(df_folds['F1-Score'].mean()), 4),
        'AUC': round(float(df_folds['AUC'].mean()), 4),
    }
    return summary


if __name__ == "__main__":
    results = [
        run_single_experiment("Baz Model (drop_first=True, Scaler, Sigmoid, BCE)"),
        run_single_experiment("1. drop_first=False", drop_first=False),
        run_single_experiment("2. no scaler", use_scaler=False),
        run_kfold_experiment("3. 5 K-Fold (Ortalama)"),
        run_single_experiment("4. activation=softmax", output_activation='softmax'),
        run_single_experiment("5. loss=mse", loss='mse'),
    ]

    cols = ['Deney', 'TN', 'FP', 'FN', 'TP', 'Precision', 'Recall', 'Specificity', 'F1-Score', 'AUC']
    results_df = pd.DataFrame(results)[cols]
    print("\n=== ODEV 2 TUM DENEY SONUCLARI ===")
    print(results_df.to_string(index=False))
