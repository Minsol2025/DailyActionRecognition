
# Daily Human Action Recognition

## 1. 프로젝트 개요

MediaPipe Pose를 이용하여 영상에서 3차원 관절 좌표를 추출하고,
PyTorch 기반 MLP 모델을 활용하여 일상 행동을 분류하는 프로젝트이다.

## 2. 행동 클래스

- Walking: 걷기
- Sitting: 의자에 앉기
- Picking Up: 바닥에 있는 물건 줍기

## 3. 개발 환경

- Python 3.10
- PyTorch
- MediaPipe
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

### 라이브러리 설치

```bash
pip install -r requirements.txt
```

## 4. 데이터셋

| 구분 | 영상 수 | 시퀀스 수 |
|---|---:|---:|
| Training | 15 | 138 |
| Validation | 3 | 27 |
| Test | 12 | 153 |
| Total | 30 | 318 |

총 3명의 인물로부터 영상을 수집하였다.
학습과 검증에는 본인 영상을 사용하였으며,
테스트에는 지인 2명의 영상을 사용하였다.

데이터 누출을 방지하기 위해 영상 단위로 데이터를 분할하였다.

## 5. 데이터 전처리

- MediaPipe 3D Keypoint 추출
- 선형 보간
- 5프레임 이동 평균 스무딩
- 지면 높이 보정
- Sliding Window 시퀀스 생성
- 관절 좌표 정규화

Sequence Length: 30
Stride: 15
Feature Dimension: 99

## 6. 모델 구조

- Input: 30 × 99
- Flatten: 2970
- Hidden Layer 1: 128 + ReLU
- Hidden Layer 2: 64 + ReLU
- Output: 3 Classes
- Optimizer: Adam
- Loss Function: CrossEntropyLoss
- Epochs: 30
- Batch Size: 16
- Learning Rate: 0.001
- Random Seed: 42

## 7. 실험 결과

| Model | Best Validation Accuracy | Video Test Accuracy |
|---|---:|---:|
| Baseline MLP | 44.44% | 41.67% |
| Experiment 1 - Normalized MLP | 77.78% | 66.67% |
| Experiment 2 - Regularized MLP | 44.44% | 33.33% |
| Experiment 3 - Combined MLP | 92.59% | 66.67% |
| Experiment 4 - Angle Feature MLP | 85.19% | Not evaluated |

최종 모델은 관절 좌표 정규화, Dropout(0.3),
Weight Decay(0.0001)를 적용한 Combined MLP이다.

## 8. 실행 방법

프로젝트 최상위 폴더에서 실행한다.

### 데이터 전처리

```bash
python scripts/p1_2_post_processing.py
python scripts/p2_1_create_dataset.py
python scripts/p2_2_normalize_dataset.py
python scripts/p2_3_update_test_dataset.py
```

### 모델 학습

```bash
python scripts/p3_train_mlp.py
python scripts/p3_2_train_normalized_mlp.py
python scripts/p3_3_train_regularized_mlp.py
python scripts/p3_4_train_combined_mlp.py
python scripts/p3_5_train_angle_mlp.py
```

### 예측 및 평가

```bash
python scripts/p4_3_predict_all_test12.py
python scripts/p5_3_evaluate_all_test12.py
```

### 데모 영상 생성

```bash
python scripts/p6_create_demo_video.py
```

데모 영상 생성에는 별도의 원본 테스트 영상이 필요하다.
원본 영상과 데모 영상은 개인정보 보호를 위해 업로드하지 않는다.

## 9. 최종 테스트 결과

- Video-level Accuracy: 66.67% (8/12)
- Sequence-level Accuracy: 59.48%
- Macro F1-score: 0.6667

걷기 영상 2개와 앉기 영상 2개를 물건 줍기로 잘못 분류하였다.

## 10. 한계 및 향후 개선 방향

- 다양한 인물의 학습 데이터 확보
- 행동의 핵심 구간을 중심으로 시퀀스 추출
- 시간적 특징을 효과적으로 반영하는 모델 비교
- 새로운 인물과 촬영 환경에 대한 추가 평가

## 11. 참고 자료

- 교수님 제공 Final Project Reference Code
- Assignment 3: 3D Motion Data Post-Processing
- MediaPipe Pose
- PyTorch
