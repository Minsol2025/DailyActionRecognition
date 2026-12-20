"""Generate per-model metrics and a comparison of the four frozen models."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / 'experiments'
CONFIGS = [('baseline', 'Baseline'), ('exp1_normalized', 'Exp 1'),
           ('exp2_regularized', 'Exp 2'), ('exp3_combined', 'Exp 3')]


def main():
    labels = json.loads((ROOT / 'data' / 'dataset' / 'labels.json').read_text(encoding='utf-8'))
    ids = sorted(labels.values())
    names = [k for k, v in sorted(labels.items(), key=lambda x: x[1])]
    summary = []
    reference = None
    for folder, title in CONFIGS:
        out = EXPERIMENTS / folder / 'results'
        df = pd.read_csv(out / 'predictions.csv')
        win = pd.read_csv(out / 'window_predictions.csv')
        keys = df[['video', 'true_id']].reset_index(drop=True)
        expected_windows = len(np.load(ROOT / 'data' / 'dataset' / 'y_test.npy'))
        if len(df) != 12 or len(win) != expected_windows or df.video.duplicated().any():
            raise ValueError(f'Unexpected test size in {folder}')
        if reference is None:
            reference = keys
        elif not reference.equals(keys):
            raise ValueError('Test videos differ between models')
        y, pred = df.true_id.to_numpy(), df.predicted_id.to_numpy()
        acc = accuracy_score(y, pred)
        cm = confusion_matrix(y, pred, labels=ids)
        report = classification_report(y, pred, labels=ids, target_names=names, output_dict=True, zero_division=0)
        pd.DataFrame(report).T.to_csv(out / 'classification_report.csv', encoding='utf-8-sig')
        pd.DataFrame(cm, index=names, columns=names).to_csv(out / 'confusion_matrix.csv')
        df.loc[y != pred].to_csv(out / 'misclassified.csv', index=False, encoding='utf-8-sig')
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay(cm, display_labels=names).plot(ax=ax, cmap='Blues', values_format='d', colorbar=False)
        ax.set_title(f'{title} - Video-level Confusion Matrix')
        fig.tight_layout()
        fig.savefig(out / 'confusion_matrix.png', dpi=200)
        plt.close(fig)
        class_acc = [accuracy_score(y[y == i], pred[y == i]) for i in ids]
        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.bar(['Overall'] + names, np.array([acc] + class_acc)*100)
        ax.bar_label(bars, fmt='%.1f%%', padding=3)
        ax.set(ylim=(0, 110), ylabel='Accuracy (%)', title=f'{title} - Video-level Test Accuracy')
        fig.tight_layout()
        fig.savefig(out / 'test_accuracy.png', dpi=200)
        plt.close(fig)
        hist = pd.read_csv(out / 'training_history.csv')
        best = hist.loc[hist.val_acc.idxmax()]
        macro = report['macro avg']
        summary.append(dict(model=title, experiment=folder, best_epoch=int(best.epoch),
                            best_val_accuracy=float(best.val_acc), correct_videos=int((y == pred).sum()),
                            total_videos=len(y), video_accuracy=acc,
                            window_accuracy=accuracy_score(win.true_id, win.predicted_id),
                            macro_precision=macro['precision'], macro_recall=macro['recall'], macro_f1=macro['f1-score']))
        print(f'\n===== {title} =====')
        print(cm)
        print(f'Video accuracy: {acc*100:.2f}% | Macro F1: {macro["f1-score"]:.4f}')
    out = EXPERIMENTS / 'comparison'
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(summary)
    df.to_csv(out / 'experiment_summary.csv', index=False, encoding='utf-8-sig')
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(df))
    ax.bar_label(ax.bar(x-.2, df.best_val_accuracy*100, .4, label='Validation (window)'), fmt='%.1f%%', padding=3)
    ax.bar_label(ax.bar(x+.2, df.video_accuracy*100, .4, label='Test (video)'), fmt='%.1f%%', padding=3)
    ax.set(xticks=x, xticklabels=df.model, ylim=(0, 115), ylabel='Accuracy (%)', title='Experiment comparison')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'experiment_comparison.png', dpi=200)
    plt.close(fig)
    print('\n===== Final Comparison =====')
    print(df[['model', 'best_val_accuracy', 'video_accuracy', 'window_accuracy', 'macro_f1']].to_string(index=False))
    print(f'\nSaved to: {out}')
    print('Selected model remains Exp 3 (selected using validation before test).')
    print('===== Evaluation Complete =====')


if __name__ == '__main__':
    main()
