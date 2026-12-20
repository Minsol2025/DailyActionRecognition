"""Render held-out clips with frozen Exp 3 video-level predictions. No retraining."""
from pathlib import Path
import argparse
import csv
import math
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / 'data' / 'test_videos'
CSV_PATH = ROOT / 'experiments' / 'exp3_combined' / 'results' / 'predictions.csv'
OUTPUT = ROOT / 'data' / 'output' / 'final_demo.mp4'
W, H, FPS = 1280, 720, 30
BG = (32, 24, 19)
WHITE = (242, 245, 249)
MUTED = (170, 163, 151)
GREEN = (158, 218, 91)
RED = (115, 120, 255)
NAMES = {'walking': 'Walking', 'sitting': 'Sitting', 'picking_up': 'Picking up'}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def text(img, value, x, y, scale=.7, color=WHITE, thickness=1):
    cv2.putText(img, str(value), (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def blank():
    img = np.empty((H, W, 3), np.uint8)
    img[:] = BG
    return img


def title_card():
    img = blank()
    text(img, 'DAILY ACTION RECOGNITION', 110, 300, 1.5, WHITE, 3)
    text(img, 'Walking  /  Sitting  /  Picking up', 110, 375, 1.0, GREEN, 2)
    text(img, 'Held-out videos | Video-level predictions', 110, 430, .8, MUTED)
    return img


def load_clips():
    with CSV_PATH.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 12 or len({r['video'] for r in rows}) != 12:
        raise ValueError('Expected 12 unique prediction rows. Run p4_3_predict_all_test12.py first.')
    clips = []
    for action in NAMES:
        group = [r for r in rows if r['true_label'] == action]
        if len(group) != 4:
            raise ValueError(f'Expected four predictions for {action}')
        for row in group:
            suffix = '_processed.npy'
            if not row['video'].endswith(suffix):
                raise ValueError(f'Unexpected prediction filename: {row["video"]}')
            stem = row['video'][:-len(suffix)]
            matches = [p for p in (VIDEO_DIR / action).iterdir() if p.is_file() and p.stem == stem and p.suffix.lower() in {'.mp4', '.mov', '.avi', '.mkv', '.m4v'}]
            if len(matches) != 1:
                raise ValueError(f'Expected one source video for {action}/{stem}; found {len(matches)}')
            row['confidence'] = float(row['confidence'])
            if not 0 <= row['confidence'] <= 1 or row['predicted_label'] not in NAMES:
                raise ValueError('Invalid prediction data')
            clips.append((matches[0], row))
    if all(r['true_label'] == r['predicted_label'] for _, r in clips):
        raise ValueError('No actual failure example found in predictions.')
    return clips


def fit(frame):
    h, w = frame.shape[:2]
    scale = min(868 / w, 620 / h)
    nw, nh = max(1, round(w*scale)), max(1, round(h*scale))
    return cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)


def render(frame, row, index):
    img = blank()
    text(img, 'DAILY ACTION RECOGNITION', 24, 37, .85, WHITE, 2)
    text(img, f'TEST CLIP {index:02d} / 12', 920, 37, .65, MUTED)
    cv2.rectangle(img, (16, 58), (900, 700), (12, 12, 12), -1)
    frame = fit(frame)
    h, w = frame.shape[:2]
    x, y = 458 - w//2, 379 - h//2
    img[y:y+h, x:x+w] = frame
    good = row['true_label'] == row['predicted_label']
    color = GREEN if good else RED
    x = 925
    text(img, 'GROUND TRUTH', x, 120, .63, MUTED)
    text(img, NAMES[row['true_label']], x, 160, 1.0, WHITE, 2)
    text(img, 'VIDEO-LEVEL PREDICTION', x, 230, .59, MUTED)
    text(img, NAMES[row['predicted_label']], x, 273, 1.0, color, 2)
    text(img, 'CONFIDENCE', x, 345, .63, MUTED)
    text(img, f'{row["confidence"]*100:.2f}%', x, 393, 1.35, WHITE, 2)
    cv2.rectangle(img, (x, 414), (1240, 424), (72, 66, 59), -1)
    cv2.rectangle(img, (x, 414), (x+round(315*row['confidence']), 424), color, -1)
    cv2.rectangle(img, (x, 480), (1240, 539), color, -1)
    text(img, 'CORRECT' if good else 'INCORRECT', x+15, 518, .9, BG, 2)
    text(img, 'Exp 3 | Combined MLP', x, 595, .64, MUTED)
    text(img, 'Full-clip mean probability', x, 626, .54, MUTED)
    return img


def write_clip(writer, path, row, index, mp):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video: {path}')
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(src_fps) or src_fps <= 0:
        cap.release()
        raise ValueError(f'Invalid source FPS: {path}')
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1, min_detection_confidence=.5, min_tracking_confidence=.5) if mp else None
    read = written = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if pose:
                result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if result.pose_landmarks:
                    mp.solutions.drawing_utils.draw_landmarks(frame, result.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS,
                        mp.solutions.drawing_utils.DrawingSpec(color=(90, 220, 250), thickness=2, circle_radius=2),
                        mp.solutions.drawing_utils.DrawingSpec(color=(150, 220, 70), thickness=2))
            read += 1
            target = round(read * FPS / src_fps)
            if target > written:
                canvas = render(frame, row, index)
                for _ in range(target-written):
                    writer.write(canvas)
                written = target
    finally:
        cap.release()
        if pose:
            pose.close()
    if not written:
        raise RuntimeError(f'No frames decoded: {path}')
    print(f'[{index:02d}/12] {path.name}: {written/FPS:.2f}s | {row["true_label"]} -> {row["predicted_label"]}')
    return written


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-skeleton', action='store_true', help='Skip optional 2D pose overlay')
    args = parser.parse_args()
    mp = None
    if not args.no_skeleton:
        import mediapipe as mp
    clips = load_clips()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temp = OUTPUT.with_name('final_demo_temp.mp4')
    writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
    if not writer.isOpened():
        raise RuntimeError('Cannot open MP4 writer')
    frames = 0
    try:
        intro = title_card()
        for _ in range(3*FPS):
            writer.write(intro)
        frames += 3*FPS
        for i, (path, row) in enumerate(clips, 1):
            frames += write_clip(writer, path, row, i, mp)
        end = blank()
        text(end, 'END OF DEMONSTRATION', 200, 350, 1.4, WHITE, 3)
        tail = max(3*FPS, 60*FPS-frames)
        if frames+tail > 180*FPS:
            raise ValueError('Demo exceeds 3 minutes; shorten selected clips before export.')
        for _ in range(tail):
            writer.write(end)
        frames += tail
    except BaseException:
        writer.release()
        temp.unlink(missing_ok=True)
        raise
    finally:
        writer.release()
    check = cv2.VideoCapture(str(temp))
    valid = check.isOpened() and check.get(cv2.CAP_PROP_FRAME_COUNT) == frames
    check.release()
    if not valid:
        raise RuntimeError(f'Export verification failed: {temp}')
    temp.replace(OUTPUT)
    print('\n===== Demo Video Complete =====')
    print(f'Duration: {frames/FPS:.2f} seconds')
    print('Saved to:', OUTPUT)


if __name__ == '__main__':
    main()
