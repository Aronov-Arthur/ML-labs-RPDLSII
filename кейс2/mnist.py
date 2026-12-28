import argparse
import numpy as np
import pandas as pd
import pickle
import os
import lightgbm as lgb
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedKFold


def ensure_dataset():
    """Auto-download Fashion-MNIST from Kaggle if CSV files are missing."""
    if os.path.exists('fashion-mnist_train.csv') and os.path.exists('fashion-mnist_test.csv'):
        return
    print('Downloading Fashion-MNIST from Kaggle...')
    import kagglehub
    dl_path = kagglehub.dataset_download('zalando-research/fashionmnist')
    import shutil
    for f in ['fashion-mnist_train.csv', 'fashion-mnist_test.csv']:
        src = os.path.join(dl_path, f)
        if os.path.exists(src):
            shutil.copy(src, f)
            print(f'Copied {f}')


def load_data(path):
    df = pd.read_csv(path)
    if 'label' in df.columns:
        y = df['label'].values.astype(int)
        X = df.drop(columns=['label']).values.astype(np.float32)
    else:
        X = df.values.astype(np.float32)
        y = None
    return X, y


def train(X, y, model_path):
    pipe = Pipeline([
        ('scaler', MinMaxScaler()),
        ('clf', lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.12, num_leaves=31,
            max_bin=63, random_state=42, n_jobs=-1, verbose=-1
        ))
    ])
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    for fold, (tr_idx, va_idx) in enumerate(cv.split(X, y), start=1):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]
        pipe.fit(X_tr, y_tr, clf__eval_set=[(X_va, y_va)], clf__eval_metric='multi_logloss',
                 clf__callbacks=[lgb.early_stopping(20, verbose=False)])
        fold_score = pipe.score(X_va, y_va)
        print(f'Fold {fold}: Accuracy = {fold_score:.4f}')
    pipe.fit(X, y)
    with open(model_path, 'wb') as f:
        pickle.dump(pipe, f)
    print(f'Model saved to: {model_path}')


def inference(X, model_path, output_path):
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    preds = model.predict(X).astype(int)
    out = pd.DataFrame({'predicted_class': preds})
    out.to_csv(output_path, index=False)
    print(f'Predictions saved to: {output_path}')
    return preds


def main():
    parser = argparse.ArgumentParser(
        description='Fashion-MNIST: LightGBM Pipeline with auto-download')
    parser.add_argument('--mode', required=True, choices=['train', 'inference'])
    parser.add_argument('--dataset', help='Path to train CSV (auto-downloaded if missing)')
    parser.add_argument('--model', required=True, help='Path to save/load model .pkl')
    parser.add_argument('--input', help='Path to input CSV for inference')
    parser.add_argument('--output', help='Path to output predictions CSV')
    args = parser.parse_args()

    if args.mode == 'train':
        ensure_dataset()
        if not args.dataset:
            parser.error('--dataset required for train mode')
        X, y = load_data(args.dataset)
        train(X, y, args.model)

    elif args.mode == 'inference':
        if not args.input or not args.output:
            parser.error('--input and --output required for inference mode')
        X, _ = load_data(args.input)
        inference(X, args.model, args.output)


if __name__ == '__main__':
    main()