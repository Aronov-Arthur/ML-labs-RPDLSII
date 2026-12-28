"""Tests for Differential Evolution optimizer."""
import numpy as np
import os
import sys
import pickle
import yaml
import tempfile
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from de_optimizer import DifferentialEvolution, load_data, add_time_features, ensure_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler


def test_de_initialization():
    bounds = [(-3, 3), (0, 5)]
    de = DifferentialEvolution(bounds, pop_size=10, max_iter=5)
    assert de.dim == 2, f"Expected dim=2, got {de.dim}"
    assert de.pop_size == 10
    assert de.max_iter == 5
    print('[OK] test_de_initialization')


def test_de_clip():
    bounds = [(-1, 1)]
    de = DifferentialEvolution(bounds)
    clipped = de._clip(np.array([[10.0], [-10.0], [0.5]]))
    assert np.all(clipped[:, 0] >= -1.0), "Lower bound violated"
    assert np.all(clipped[:, 0] <= 1.0), "Upper bound violated"
    print('[OK] test_de_clip')


def test_de_converges():
    bounds = [(-5, 5), (-5, 5)]
    de = DifferentialEvolution(bounds, pop_size=20, F=0.8, CR=0.7, max_iter=30)
    def sphere(x):
        return sum(xi ** 2 for xi in x)
    best, score = de.optimize(sphere)
    assert score < 1.0, f"DE should find near-zero, got {score}"
    print(f'[OK] test_de_converges (best={score:.4f})')


def test_de_history():
    bounds = [(0, 1)]
    de = DifferentialEvolution(bounds, pop_size=5, max_iter=3)
    de.optimize(lambda x: x[0] ** 2)
    assert len(de.history) == 4, f"Expected 4 entries (init + 3 gens), got {len(de.history)}"
    print('[OK] test_de_history')


def test_add_time_features():
    import pandas as pd
    df = pd.DataFrame({
        'Time': [0, 3600, 7200, 86400],
        'Amount': [0, 100, 200, 50],
        'V1': [0.1, -0.2, 0.3, -0.1],
        'V2': [0.0, 0.1, -0.1, 0.2],
        'V3': [0.0, 0.0, 0.0, 0.0],
        'V4': [0.5, 0.5, 0.5, 0.5],
        'V5': [0.0, 0.0, 0.0, 0.0],
        'Class': [0, 0, 1, 0]
    })
    result = add_time_features(df)
    assert 'Hour' in result.columns, "Missing Hour feature"
    assert 'Amount_log' in result.columns, "Missing Amount_log"
    assert 'V1_lag1' in result.columns, "Missing V1_lag1"
    assert 'V1_roll_mean' in result.columns, "Missing V1_roll_mean"
    assert result['Hour'].iloc[0] == 0
    assert result['Hour'].iloc[1] == 1
    print('[OK] test_add_time_features')


def test_de_on_real_data():
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=200, n_features=5, weights=[0.9, 0.1],
                                random_state=42)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    bounds = [(-3, 3)]
    de = DifferentialEvolution(bounds, pop_size=10, max_iter=10)
    def objective(params):
        C = 10 ** params[0]
        model = LogisticRegression(C=C, max_iter=1000, random_state=42)
        from sklearn.model_selection import cross_val_score
        scores = cross_val_score(model, X_scaled, y, cv=3, scoring='f1')
        return -scores.mean()
    best, score = de.optimize(objective)
    assert score < 0, f"F1 should be positive, got {-score:.4f}"
    print(f'[OK] test_de_on_real_data (F1={-score:.4f})')


def test_config_yaml():
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.yaml')
    assert os.path.exists(config_path), "config.yaml not found"
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    assert 'model' in cfg
    assert 'sample' in cfg
    assert 'iter' in cfg
    assert 'pop' in cfg
    print('[OK] test_config_yaml')


def test_cli_help():
    import subprocess
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'de_optimizer.py')
    result = subprocess.run([sys.executable, script, '--help'],
                            capture_output=True, text=True)
    assert result.returncode == 0
    assert '--model' in result.stdout
    assert '--sample' in result.stdout
    print('[OK] test_cli_help')


def test_model_pickle():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, 'model.pkl')
    if os.path.exists(model_path):
        with open(model_path, 'rb') as f:
            obj = pickle.load(f)
        assert isinstance(obj, dict)
        assert 'model' in obj
        assert 'scaler' in obj
        print(f'[OK] test_model_pickle (model.pkl loaded)')
    else:
        print('[SKIP] test_model_pickle (no model.pkl found)')


if __name__ == '__main__':
    print('=' * 50)
    print('Running DE tests...')
    print('=' * 50)

    tests = [
        test_de_initialization,
        test_de_clip,
        test_de_converges,
        test_de_history,
        test_add_time_features,
        test_de_on_real_data,
        test_config_yaml,
        test_cli_help,
        test_model_pickle,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f'[FAIL] {test.__name__}: {e}')
            import traceback
            traceback.print_exc()
            failed += 1

    print('=' * 50)
    print(f'Results: {passed} passed, {failed} failed out of {len(tests)}')
    print('=' * 50)