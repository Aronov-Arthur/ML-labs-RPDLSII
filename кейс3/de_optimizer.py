import argparse
import numpy as np
import pandas as pd
import pickle
import os
import yaml
import logging
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def ensure_dataset():
    if os.path.exists('creditcard.csv'):
        return
    logger.info('Downloading Credit Card Fraud from Kaggle...')
    import kagglehub
    path = kagglehub.dataset_download('mlg-ulb/creditcardfraud')
    import shutil
    src = os.path.join(path, 'creditcard.csv')
    if os.path.exists(src):
        shutil.copy(src, 'creditcard.csv')
        logger.info('Copied creditcard.csv')


def add_time_features(df):
    df = df.copy()
    df['Hour'] = (df['Time'] // 3600) % 24
    df['Amount_log'] = np.log1p(df['Amount'])
    for col in ['V1', 'V2', 'V3', 'V4', 'V5']:
        df[f'{col}_lag1'] = df[col].shift(1).fillna(0)
        df[f'{col}_roll_mean'] = df[col].rolling(5, min_periods=1).mean()
    return df


def load_data(sample_size=None):
    df = pd.read_csv('creditcard.csv')
    df = add_time_features(df)
    drop_cols = ['Class', 'Time']
    X = df.drop(columns=[c for c in drop_cols if c in df.columns]).values
    y = df['Class'].values
    if sample_size and sample_size < len(X):
        rng = np.random.RandomState(42)
        idx = rng.choice(len(X), sample_size, replace=False)
        X, y = X[idx], y[idx]
    return X, y


class DifferentialEvolution:
    def __init__(self, bounds, pop_size=20, F=0.8, CR=0.7, max_iter=50, callback=None):
        self.bounds = np.array(bounds)
        self.pop_size = pop_size
        self.F = F
        self.CR = CR
        self.max_iter = max_iter
        self.callback = callback
        self.dim = len(bounds)
        self.history = []

    def _clip(self, x):
        return np.clip(x, self.bounds[:, 0], self.bounds[:, 1])

    def optimize(self, fitness_func):
        pop = self._clip(np.random.rand(self.pop_size, self.dim) *
                         (self.bounds[:, 1] - self.bounds[:, 0]) + self.bounds[:, 0])
        scores = np.array([fitness_func(ind) for ind in pop])
        best_idx = np.argmin(scores)
        best = pop[best_idx].copy()
        best_score = scores[best_idx]
        self.history.append(best_score)

        for gen in range(self.max_iter):
            for i in range(self.pop_size):
                idxs = [idx for idx in range(self.pop_size) if idx != i]
                a, b, c = pop[np.random.choice(idxs, 3, replace=False)]
                mutant = self._clip(a + self.F * (b - c))
                trial = np.where(np.random.rand(self.dim) < self.CR, mutant, pop[i])
                trial = self._clip(trial)
                trial_score = fitness_func(trial)
                if trial_score < scores[i]:
                    pop[i] = trial
                    scores[i] = trial_score
                    if trial_score < best_score:
                        best = trial.copy()
                        best_score = trial_score
            self.history.append(best_score)
            logger.info(f'Gen {gen+1}/{self.max_iter}, best F1={-best_score:.4f}')
            if self.callback:
                self.callback(best, best_score)
        return best, best_score


def objective(params, X, y, model_type='lr'):
    if model_type == 'lr':
        C = 10 ** params[0]
        model = LogisticRegression(C=C, max_iter=1000, random_state=42, n_jobs=-1)
    else:
        n_est = max(10, int(params[0]))
        max_depth = max(2, int(params[1]))
        model = RandomForestClassifier(n_estimators=n_est, max_depth=max_depth,
                                        random_state=42, n_jobs=-1)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    scores = cross_val_score(model, X_scaled, y, cv=StratifiedKFold(3, shuffle=True, random_state=42),
                              scoring='f1', n_jobs=-1)
    return -scores.mean()


def grid_search(X, y, model_type='lr'):
    logger.info('Running GridSearch...')
    best_score = -np.inf
    best_params = None
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    cv = StratifiedKFold(3, shuffle=True, random_state=42)

    if model_type == 'lr':
        for C in [0.001, 0.01, 0.1, 1, 10, 100]:
            model = LogisticRegression(C=C, max_iter=1000, random_state=42, n_jobs=-1)
            score = cross_val_score(model, X_scaled, y, cv=cv, scoring='f1', n_jobs=-1).mean()
            if score > best_score:
                best_score = score
                best_params = {'C': C}
    else:
        for n_est in [50, 100, 200]:
            for max_depth in [5, 10, 15]:
                model = RandomForestClassifier(n_estimators=n_est, max_depth=max_depth,
                                                random_state=42, n_jobs=-1)
                score = cross_val_score(model, X_scaled, y, cv=cv, scoring='f1', n_jobs=-1).mean()
                if score > best_score:
                    best_score = score
                    best_params = {'n_estimators': n_est, 'max_depth': max_depth}
    logger.info(f'GridSearch best: {best_params}, F1={best_score:.4f}')
    return best_params, best_score


def plot_convergence(history, gs_score, save_path='convergence.png'):
    plt.figure(figsize=(8, 5))
    plt.plot(history, 'b-o', label='DE best F1', markersize=3)
    plt.axhline(y=gs_score, color='r', linestyle='--', label=f'GridSearch best F1={gs_score:.4f}')
    plt.xlabel('Generation')
    plt.ylabel('F1-score')
    plt.title('Convergence of Differential Evolution')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f'Convergence plot saved: {save_path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='lr', choices=['lr', 'rf'])
    parser.add_argument('--sample', type=int, default=5000, help='Sample size')
    parser.add_argument('--iter', type=int, default=30, help='DE iterations')
    parser.add_argument('--pop', type=int, default=20, help='DE population size')
    parser.add_argument('--config', help='Path to config YAML')
    parser.add_argument('--output', default='model.pkl')
    args = parser.parse_args()

    if args.config:
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
            args.model = cfg.get('model', args.model)
            args.sample = cfg.get('sample', args.sample)
            args.iter = cfg.get('iter', args.iter)
            args.pop = cfg.get('pop', args.pop)

    ensure_dataset()
    X, y = load_data(args.sample)
    logger.info(f'Data: {X.shape}, positive ratio: {y.mean():.4f}')

    if args.model == 'lr':
        bounds = [(-3, 3)]
    else:
        bounds = [(10, 300), (3, 20)]

    de = DifferentialEvolution(bounds, pop_size=args.pop, max_iter=args.iter)
    de_best, de_score = de.optimize(lambda p: objective(p, X, y, args.model))
    logger.info(f'DE best params: {de_best}, F1={-de_score:.4f}')

    gs_params, gs_score = grid_search(X, y, args.model)
    logger.info(f'DE F1={-de_score:.4f}, GridSearch F1={gs_score:.4f}')

    plot_convergence([-s for s in de.history], gs_score)

    if args.model == 'lr':
        best_params = {'C': 10 ** de_best[0]}
        final_model = LogisticRegression(C=best_params['C'], max_iter=1000, random_state=42, n_jobs=-1)
    else:
        best_params = {'n_estimators': max(10, int(de_best[0])), 'max_depth': max(2, int(de_best[1]))}
        final_model = RandomForestClassifier(**best_params, random_state=42, n_jobs=-1)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    final_model.fit(X_scaled, y)
    with open(args.output, 'wb') as f:
        pickle.dump({'model': final_model, 'scaler': scaler}, f)
    logger.info(f'Model saved: {args.output}')


if __name__ == '__main__':
    main()