import argparse
import numpy as np
import pandas as pd
import pickle
import os
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, confusion_matrix, ConfusionMatrixDisplay,
    f1_score, roc_auc_score, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import label_binarize

CLASS_NAMES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']


def ensure_dataset():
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


def load_labels(path):
    df = pd.read_csv(path)
    if 'label' in df.columns:
        return df['label'].values.astype(int)
    elif 'predicted_class' in df.columns:
        return df['predicted_class'].values.astype(int)
    else:
        return df.iloc[:, -1].values.astype(int)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ground-truth', required=True)
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--model')
    args = parser.parse_args()

    ensure_dataset()
    y_true = load_labels(args.ground_truth)
    y_pred = load_labels(args.predictions)

    print(f'Accuracy:      {accuracy_score(y_true, y_pred):.4f}')
    print(f'F1 macro:      {f1_score(y_true, y_pred, average="macro"):.4f}')
    print(f'F1 weighted:   {f1_score(y_true, y_pred, average="weighted"):.4f}')

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(
        ax=ax, cmap='Blues', values_format='d', xticks_rotation=45)
    ax.set_title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('Saved: confusion_matrix.png')

    n_classes = len(np.unique(y_true))
    y_true_bin = label_binarize(y_true, classes=range(n_classes))

    if args.model:
        with open(args.model, 'rb') as f:
            model = pickle.load(f)
        df = pd.read_csv(args.ground_truth)
        if 'label' in df.columns:
            X = df.drop(columns=['label']).values.astype(np.float32) / 255.0
        else:
            X = df.values.astype(np.float32) / 255.0
        y_score = model.predict_proba(X)
    else:
        y_score = label_binarize(y_pred, classes=range(n_classes))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_score[:, i])
        roc_auc_val = auc(fpr, tpr)
        axes[0].plot(fpr, tpr, label=f'{CLASS_NAMES[i]} (AUC={roc_auc_val:.3f})')

        prec, rec, _ = precision_recall_curve(y_true_bin[:, i], y_score[:, i])
        pr_auc = average_precision_score(y_true_bin[:, i], y_score[:, i])
        axes[1].plot(rec, prec, label=f'{CLASS_NAMES[i]} (AP={pr_auc:.3f})')

    axes[0].plot([0, 1], [0, 1], 'k--', lw=1)
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].set_title('ROC Curves (One-vs-Rest)')
    axes[0].legend(fontsize=6, loc='lower right')

    axes[1].set_xlabel('Recall')
    axes[1].set_ylabel('Precision')
    axes[1].set_title('PR Curves (One-vs-Rest)')
    axes[1].legend(fontsize=6, loc='lower left')

    plt.tight_layout()
    plt.savefig('roc_pr_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('Saved: roc_pr_curves.png')

    if args.model:
        import shap
        X_sample = X[:500]
        explainer = shap.TreeExplainer(model.named_steps['clf'])
        shap_values = explainer.shap_values(X_sample)

        feature_names = [f'p{i}' for i in range(1, 785)]
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names,
                          max_display=20, show=False, class_names=CLASS_NAMES)
        plt.title('SHAP Summary Plot')
        plt.tight_layout()
        plt.savefig('shap_summary.png', dpi=150, bbox_inches='tight')
        plt.close()
        print('Saved: shap_summary.png')

        for cls_id in [0, min(9, n_classes - 1)]:
            sv_cls = shap_values[cls_id] if isinstance(shap_values, list) else shap_values
            try:
                exp = shap.Explanation(
                    values=sv_cls[0], base_values=explainer.expected_value[cls_id] if isinstance(explainer.expected_value, list) else explainer.expected_value,
                    data=X_sample[0], feature_names=feature_names)
                shap.plots.waterfall(exp, max_display=12, show=False)
                plt.title(f'SHAP Waterfall — {CLASS_NAMES[cls_id]}')
                plt.tight_layout()
                plt.savefig(f'shap_waterfall_{CLASS_NAMES[cls_id]}.png', dpi=150, bbox_inches='tight')
                plt.close()
                print(f'Saved: shap_waterfall_{CLASS_NAMES[cls_id]}.png')
            except Exception as e:
                print(f'SHAP waterfall for {CLASS_NAMES[cls_id]} failed: {e}')


if __name__ == '__main__':
    main()