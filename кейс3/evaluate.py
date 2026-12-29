import argparse
import numpy as np
import pandas as pd
import pickle
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                               confusion_matrix, ConfusionMatrixDisplay, roc_auc_score,
                               roc_curve, auc, classification_report)
import warnings
warnings.filterwarnings('ignore')


def add_time_features(df):
    df = df.copy()
    df['Hour'] = (df['Time'] // 3600) % 24
    df['Amount_log'] = np.log1p(df['Amount'])
    for col in ['V1', 'V2', 'V3', 'V4', 'V5']:
        df[f'{col}_lag1'] = df[col].shift(1).fillna(0)
        df[f'{col}_roll_mean'] = df[col].rolling(5, min_periods=1).mean()
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--data', default='creditcard.csv')
    parser.add_argument('--outdir', default='.')
    args = parser.parse_args()

    outdir = os.path.abspath(args.outdir)
    os.makedirs(outdir, exist_ok=True)

    df = pd.read_csv(args.data)
    df = add_time_features(df)
    drop_cols = ['Class', 'Time']
    X = df.drop(columns=[c for c in drop_cols if c in df.columns]).values
    y = df['Class'].values

    with open(args.model, 'rb') as f:
        obj = pickle.load(f)

    if isinstance(obj, dict) and 'model' in obj and 'scaler' in obj:
        model = obj['model']
        scaler = obj['scaler']
        X = scaler.transform(X)
    else:
        model = obj

    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1] if hasattr(model, 'predict_proba') else None

    print('=== METRICS ===')
    print(f'Accuracy:  {accuracy_score(y, y_pred):.4f}')
    print(f'Precision: {precision_score(y, y_pred):.4f}')
    print(f'Recall:    {recall_score(y, y_pred):.4f}')
    print(f'F1-score:  {f1_score(y, y_pred):.4f}')
    if y_proba is not None:
        print(f'ROC-AUC:   {roc_auc_score(y, y_proba):.4f}')

    print()
    print('=== CLASSIFICATION REPORT ===')
    print(classification_report(y, y_pred, target_names=['Legit', 'Fraud'], digits=4))

    cm = confusion_matrix(y, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=['Legit', 'Fraud']).plot(
        ax=ax, cmap='Blues', values_format='d')
    ax.set_title('Confusion Matrix')
    plt.tight_layout()
    cm_path = os.path.join(outdir, 'cm.png')
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f'Saved: {cm_path}')

    if y_proba is not None:
        fpr, tpr, _ = roc_curve(y, y_proba)
        roc_auc_val = auc(fpr, tpr)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label=f'ROC (AUC={roc_auc_val:.4f})')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend()
        plt.tight_layout()
        roc_path = os.path.join(outdir, 'roc_curve.png')
        plt.savefig(roc_path, dpi=150)
        plt.close()
        print(f'Saved: {roc_path}')


if __name__ == '__main__':
    main()