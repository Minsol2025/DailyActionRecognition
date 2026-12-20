"""Refresh only held-out test arrays; leave train/validation and models untouched."""
from pathlib import Path
import json
import shutil
import numpy as np
from p2_2_normalize_dataset import normalize_sequence

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'dataset'
NORM = ROOT / 'data' / 'dataset_normalized'
TEST = ROOT / 'data' / 'processed' / 'test'


def main():
    labels = json.loads((RAW / 'labels.json').read_text(encoding='utf-8'))
    xs, ys, ids = [], [], []
    for action, label in labels.items():
        paths = sorted((TEST / action).glob('*_processed.npy'))
        if len(paths) != 4:
            raise ValueError(f'Expected 4 test videos for {action}, found {len(paths)}')
        for path in paths:
            motion = np.load(path).astype(np.float32)
            if motion.ndim != 3 or motion.shape[1:] != (33, 3) or len(motion) < 30 or not np.isfinite(motion).all():
                raise ValueError(f'Invalid motion: {path}')
            seq = np.stack([motion[i:i+30].reshape(30, 99) for i in range(0, len(motion)-29, 15)])
            xs.append(seq)
            ys.extend([label] * len(seq))
            ids.extend([f'{action}/{path.name}'] * len(seq))
            print(f'{action}/{path.name}: {len(seq)} windows')
    X = np.concatenate(xs)
    y = np.asarray(ys, dtype=np.int64)
    Xn = np.stack([normalize_sequence(s) for s in X])
    if not np.isfinite(Xn).all():
        raise ValueError('Non-finite normalized coordinates')
    backup = ROOT.parent / 'DailyActionRecognition_test6_arrays_backup'
    for folder, values in [(RAW, X), (NORM, Xn)]:
        dest = backup / folder.name
        dest.mkdir(parents=True, exist_ok=True)
        idfiles = [p for p in folder.glob('*.npy') if 'test' in p.stem.lower() and ('video' in p.stem.lower() or 'id' in p.stem.lower())]
        for p in [folder / 'X_test.npy', folder / 'y_test.npy', *idfiles]:
            if p.exists() and not (dest / p.name).exists():
                shutil.copy2(p, dest / p.name)
        np.save(folder / 'X_test.npy', values)
        np.save(folder / 'y_test.npy', y)
        # One identifier per window, in exactly the same order as X_test.
        for p in idfiles or [folder / 'test_video_ids.npy']:
            np.save(p, np.asarray(ids, dtype=str))
    print('\n===== Test Dataset Updated =====')
    print('Test videos: 12')
    print('X_test:', X.shape, '| y_test:', y.shape)
    print('Normalized X_test:', Xn.shape)
    print('Train/validation arrays and model checkpoints were not modified.')
    print('Previous test arrays backed up to:', backup)


if __name__ == '__main__':
    main()
