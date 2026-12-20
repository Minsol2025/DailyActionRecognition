"""Evaluate the four frozen MLP checkpoints on the same held-out videos."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from p2_2_normalize_dataset import normalize_sequence

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / 'experiments'
TEST_DIR = ROOT / 'data' / 'processed' / 'test'
DATA_DIR = ROOT / 'data' / 'dataset'
CONFIGS = [
    ('baseline', False, False),
    ('exp1_normalized', True, False),
    ('exp2_regularized', False, True),
    ('exp3_combined', True, True),
]


class ActionMLP(nn.Module):
    def __init__(self, num_classes, regularized=False):
        super().__init__()
        layers = [nn.Flatten(), nn.Linear(30 * 99, 128), nn.ReLU()]
        if regularized:
            layers.append(nn.Dropout(0.3))
        layers.extend([nn.Linear(128, 64), nn.ReLU()])
        if regularized:
            layers.append(nn.Dropout(0.3))
        layers.append(nn.Linear(64, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    labels = json.loads((DATA_DIR / 'labels.json').read_text(encoding='utf-8'))
    names = {v: k for k, v in labels.items()}
    videos = []
    for action, class_id in labels.items():
        paths = sorted((TEST_DIR / action).glob('*_processed.npy'))
        if len(paths) != 2:
            raise ValueError(f'Expected 2 test videos for {action}, got {len(paths)}')
        for path in paths:
            motion = np.load(path).astype(np.float32)
            if motion.ndim != 3 or motion.shape[1:] != (33, 3) or len(motion) < 30:
                raise ValueError(f'Invalid motion shape: {path}: {motion.shape}')
            seq = np.stack([motion[i:i+30].reshape(30, 99)
                            for i in range(0, len(motion)-29, 15)])
            if not np.isfinite(seq).all():
                raise ValueError(f'Non-finite coordinates: {path}')
            videos.append((path, class_id, len(motion), seq))
    # Verify that reconstructed windows match the dataset used during training.
    X_test = np.load(DATA_DIR / 'X_test.npy')
    y_test = np.load(DATA_DIR / 'y_test.npy')
    X_rebuilt = np.concatenate([v[3] for v in videos])
    y_rebuilt = np.concatenate([np.full(len(v[3]), v[1]) for v in videos])
    if X_test.shape != X_rebuilt.shape or not np.allclose(X_test, X_rebuilt) or not np.array_equal(y_test, y_rebuilt):
        raise ValueError('Reconstructed test windows differ from saved X_test/y_test. Check dataset creation order and preprocessing.')
    X_norm = np.concatenate([np.stack([normalize_sequence(s) for s in v[3]]) for v in videos])
    saved_norm = np.load(ROOT / 'data' / 'dataset_normalized' / 'X_test.npy')
    if saved_norm.shape != X_norm.shape or not np.allclose(saved_norm, X_norm):
        raise ValueError('Normalized test windows differ from saved dataset.')
    print(f'Device: {device}; test videos: {len(videos)}; windows: {len(X_test)}')
    for name, normalized, regularized in CONFIGS:
        model = ActionMLP(len(labels), regularized).to(device)
        checkpoint = EXPERIMENTS / name / 'checkpoints' / 'best_mlp.pth'
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        model.eval()
        rows, window_rows = [], []
        offset = 0
        print(f'\n===== {name} =====')
        for path, true_id, frames, raw in videos:
            n = len(raw)
            seq = X_norm[offset:offset+n] if normalized else raw
            offset += n
            with torch.no_grad():
                probs = torch.softmax(model(torch.from_numpy(seq).to(device)), dim=1).cpu().numpy()
            avg = probs.mean(axis=0)
            pred = int(avg.argmax())
            row = dict(video=path.name, true_label=names[true_id], true_id=true_id,
                       predicted_label=names[pred], predicted_id=pred,
                       confidence=float(avg[pred]), correct=pred == true_id,
                       frames=frames, sequences=n)
            row.update({f'prob_{names[i]}': float(avg[i]) for i in names})
            rows.append(row)
            for j, prob in enumerate(probs):
                pred_w = int(prob.argmax())
                w = dict(video=path.name, true_label=names[true_id], true_id=true_id,
                         start_frame=j*15, end_frame=j*15+29, predicted_label=names[pred_w],
                         predicted_id=pred_w, confidence=float(prob[pred_w]), correct=pred_w == true_id)
                w.update({f'prob_{names[i]}': float(prob[i]) for i in names})
                window_rows.append(w)
            print(f'{path.name}: {names[true_id]} -> {names[pred]} ({avg[pred]*100:.2f}%)')
        out = EXPERIMENTS / name / 'results'
        out.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        windows = pd.DataFrame(window_rows)
        df.to_csv(out / 'predictions.csv', index=False, encoding='utf-8-sig')
        windows.to_csv(out / 'window_predictions.csv', index=False, encoding='utf-8-sig')
        print(f'Video accuracy: {df.correct.sum()}/{len(df)} = {df.correct.mean()*100:.2f}%')
        print(f'Window accuracy: {windows.correct.mean()*100:.2f}%')
    print('\n===== All Predictions Completed =====')


if __name__ == '__main__':
    main()
