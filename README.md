# Daily Human Action Recognition

## 1. 프로젝트 개요

MediaPipe BlazePose를 활용하여 일상 행동 영상에서 3D 관절 좌표를 추출하고, PyTorch 기반 MLP 모델을 통해 행동을 분류하는 프로젝트이다.

## 2. 행동 클래스

| ID | Class | Description |
|---|---|---|
| 0 | Walking | 걷기 |
| 1 | Sitting | 의자에 앉기 |
| 2 | Picking Up | 바닥에 있는 물건 줍기 |

## 3. 개발 환경

- Python 3.10.21
- Anaconda / Miniconda
- MediaPipe
- OpenCV
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

### 라이브러리 설치

```bash
pip install -r requirements.txt
```

PyTorch CPU 버전이 필요한 경우:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 4. 데이터 수집 계획

- 중간 점검: 클래스당 3개, 총 9개 영상
- 최종 프로젝트: 클래스당 8개, 총 24개 영상
- 촬영 대상: 본인 및 지인 1명
- 촬영 각도: 정면, 측면, 45도 대각선
- 학습용 영상과 테스트용 영상은 독립적으로 촬영한다.

## 5. 데이터 처리 과정

1. MediaPipe 3D Keypoint 추출
2. 누락 프레임 선형 보간
3. 5프레임 이동 평균 스무딩
4. 높이 보정
5. 30프레임 단위 시퀀스 생성
6. 영상 단위 Train / Validation / Test 분리
7. Baseline MLP 학습
8. 행동 예측 및 성능 평가

## 6. Baseline MLP

- Input Size: 2970 (30 × 33 × 3)
- Hidden Layers: 128, 64
- Output Classes: 3
- Activation Function: ReLU
- Optimizer: Adam
- Loss Function: CrossEntropyLoss
- Epochs: 30
- Batch Size: 16
- Learning Rate: 0.001

## 7. 실행 방법

프로젝트 최상위 폴더에서 다음 명령어를 순서대로 실행한다.

```bash
python scripts/p1_1_create_raw_keypoints.py
python scripts/p1_2_post_processing.py
python scripts/p2_create_dataset.py
python scripts/p3_train_mlp.py
python scripts/p4_predict.py
python scripts/p5_evaluate.py
```

원본 영상은 개인정보 보호를 위해 GitHub에 업로드하지 않는다. 추후 제공되는 Keypoint 데이터를 이용하면 두 번째 단계인 후처리 과정부터 실행할 수 있다.

## 8. 결과물

- accuracy.png
- loss.png
- training_history.csv
- predictions.csv
- confusion_matrix.png
- test_accuracy.png
- classification_report.csv
- best_mlp.pth

## 9. 실험 결과

## 9. 중간 점검 실험 결과

### Dataset

- 전체 영상: 9개 (클래스당 3개)
- 촬영 각도: 정면, 측면, 사선
- 학습 영상: 3개
- 검증 영상: 3개
- 테스트 영상: 3개
- 학습 시퀀스: 24개
- 검증 시퀀스: 23개
- 테스트 시퀀스: 25개

### Baseline MLP Results

| Metric | Result |
|---|---:|
| Final Training Accuracy | 100% |
| Best Validation Accuracy | 0% |
| Test Accuracy | 33.33% |
| Macro F1-score | 0.1667 |
| Best Epoch | 1 |

### Result Analysis

Baseline MLP 모델의 학습 정확도는 100%에 도달했으나, 검증 정확도는 0%, 테스트 정확도는 33.33%로 나타났다. 테스트 영상 3개 중 1개를 정확하게 분류했으며, 앉기와 물건 줍기 행동을 모두 걷기로 잘못 분류하였다.

학습 데이터의 부족과 촬영 각도에 따른 관절 좌표의 차이가 모델의 일반화 성능에 영향을 미쳤을 가능성이 있다. 추후 데이터 추가 수집 및 비교 실험을 통해 실패 원인을 분석하고 모델의 성능을 개선할 예정이다.

### Accuracy

![Training Accuracy](results/accuracy.png)

### Loss

![Training Loss](results/loss.png)

### Test Accuracy

![Test Accuracy](results/test_accuracy.png)

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

## 10. 참고 자료

- 교수님 제공 Final Project Reference Code
- Assignment 3: 3D Motion Data Post-Processing
- MediaPipe BlazePose
- PyTorch