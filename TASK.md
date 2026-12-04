# Gait Classification 모델 개발 요청서

## 1. 프로젝트 목적

센서 시계열 데이터를 이용하여 5가지 보행 환경을 분류하는 Classification 모델을 개발한다. 특히 센서 재착용 시 발생하는 센서 좌표계 방향 변화에도 강건한 모델을 개발하고, 입력 Feature 및 모델 아키텍처에 따른 분류 성능을 비교할 수 있도록 구성한다.

- 초기 모델은 PyTorch 기반 1D CNN으로 구현할 것.
- 추후 `models/` 폴더에 LSTM, GRU, Transformer 등의 모델을 추가하고 Config만 변경하여 학습 및 평가할 수 있도록 설계할 것.
- 기존 README.md, 코드 및 실제 학습 데이터를 먼저 분석할 것.
- 실행 환경은 Windows PowerShell을 우선 고려하되 Ubuntu에서도 실행 가능하게 구성할 것.
- 아래 설정값은 초기 실험용 예시이며, 실제 데이터에 대한 최적값으로 간주하지 않을 것.

## 2. 프로젝트 폴더 구조

다음 구조를 기준으로 구성할 것. 기존 파일을 불필요하게 이동하거나 삭제하지 말 것.

```text
gait_classification/
├── data/
│   ├── train/
│   │   ├── raw/
│   │   └── processed/
│   └── test/
│       ├── raw/
│       └── processed/
│
├── configs/
│   └── config.yaml
│
├── models/
│   ├── __init__.py           # 모델 등록 및 생성 인터페이스
│   └── cnn_1d.py             # 초기 모델: 1D CNN
│
├── utils/
│   ├── metrics.py
│   ├── visualization.py
│   └── seed.py
│
├── outputs/
│   ├── checkpoints/
│   ├── logs/
│   └── results/
│
├── preprocessing.py
├── dataset.py
├── train.py
├── evaluate.py
├── inference.py
├── requirements.txt
├── .gitignore
├── README.md
└── TASK.md
```

`models/__init__.py`는 모델 확장성을 위해 추가한 파일임. 필요한 공통 모듈이 있다면 추가 이유와 역할을 설명한 후 최소한으로 추가할 것.

| 파일 | 역할 |
|---|---|
| `configs/config.yaml` | 실험 설정, 데이터 경로 및 하이퍼파라미터 관리 |
| `preprocessing.py` | CSV 로딩 지원, 리샘플링, 센서 보정, Feature 변환 및 캐시 저장 |
| `dataset.py` | 피험자 선택, 데이터 분리, Window 생성, Tensor 변환 및 Dataset/DataLoader |
| `models/cnn_1d.py` | 1D CNN 모델 아키텍처 정의 |
| `models/__init__.py` | 모델 이름 기반 등록 및 생성 공통 인터페이스 |
| `train.py` | 학습 및 Validation, Checkpoint 저장 |
| `evaluate.py` | 학습된 모델의 Test 성능 평가 |
| `inference.py` | 새로운 센서 데이터에 대한 분류 및 추후 실시간 추론 인터페이스 |
| `utils/metrics.py` | 공통 평가 지표 계산 |
| `utils/visualization.py` | 전처리, 학습 및 평가 결과 시각화 |
| `utils/seed.py` | Random Seed 및 재현성 관리 |
| `requirements.txt` | Python 패키지 및 버전 관리 |
| `.gitignore` | 가상환경, 캐시, 대용량 데이터 및 결과 파일 제외 |
| `README.md` | 프로젝트 구조, 설정 및 실행 방법 설명 |
| `TASK.md` | 전체 개발 요구사항 |

각 파일은 하나의 명확한 역할을 갖도록 하고, 동일한 기능을 여러 파일에 중복 구현하지 않을 것.

## 3. Classification Label

IDLE은 분류 대상에 포함되지 않으며 총 5-Class Classification을 수행한다.

| Original Label | Training Label | Class Name |
|---:|---:|---|
| 1 | 0 | CW turn walk |
| 2 | 1 | CCW turn walk |
| 3 | 2 | Stairs up |
| 4 | 3 | Stairs down |
| 5 | 4 | Sit-to-stand |

1. 모델 출력 차원은 5로 설정할 것.
2. 원본 Label 1~5를 학습용 Label 0~4로 재매핑할 것.
3. 원본 CSV의 Label을 수정하지 않을 것.
4. 평가 및 시각화 결과에서는 원본 Label과 Class Name을 사용할 것.
5. Label Mapping을 Config에서 관리할 것.
6. 정의되지 않은 Label(0 포함)이 발견되면 파일명과 해당 Label을 명시하고 오류 처리할 것. 임의로 다른 Class로 변환하지 않을 것.

## 4. 기본 실행 및 데이터 관리

1. Train 모드와 Test 모드를 선택할 수 있도록 구성할 것.
2. Train은 `data/train/`의 데이터만 사용하며, Validation도 해당 폴더에서만 분리할 것.
3. Test는 `data/test/`의 평가용 데이터만 사용할 것. 학습된 Checkpoint 및 저장된 전처리 통계량은 예외적으로 불러올 수 있음.
4. 학습 피험자와 Test 피험자를 각각 선택할 수 있게 하고, 전체(`all`) 또는 ID 목록으로 지정할 수 있도록 할 것.
5. 사용할 센서 및 입력 채널을 선택할 수 있도록 구성할 것.
6. 피험자 ID, Trial ID, 측정 날짜 및 Session을 가능한 경우 메타데이터로 관리할 것.
7. 실험 설정은 `configs/config.yaml`에서 관리할 것.
8. CPU, GPU 및 자동 선택(`auto`)을 지원할 것.
9. 다음과 같은 명령으로 실행 가능하도록 구성할 것.

```powershell
python train.py --config configs/config.yaml
python evaluate.py --config configs/config.yaml
```

10. Config의 `experiment.mode`를 사용하는 통합 실행 방식이 필요하다면 중복 로직 없이 구현하고 README에 명시할 것. 별도 진입점 방식에서는 실행 파일이 모드를 결정하도록 하고, Config와 충돌하는 경우 명확히 처리할 것. 사용하지 않는 설정 필드를 만들지 않을 것.
11. CLI 인자로 설정을 덮어쓸 수 있게 하는 경우 `CLI > Config > 기본값` 등의 우선순위를 명확히 정의할 것.
12. 잘못된 피험자 ID, 빈 데이터셋 및 잘못된 경로는 명확한 오류로 처리할 것.

## 5. 데이터 및 전처리 (Data & Preprocessing)

### 5.1. 원본 데이터 분석

코드를 작성하기 전에 `data/train/`의 CSV를 확인하고 다음 사항을 분석할 것.

- CSV 형식 및 실제 Column 구성
- 센서 종류, 개수, 채널명 및 측정 단위
- 피험자 ID, Trial ID, 날짜 및 Session 구분 방식
- Timestamp 형식과 실제 Sampling Rate
- Label 구성 및 Class별 데이터 분포
- 결측값, 중복 Timestamp, 비정상 데이터 및 기록 간격
- 기존 코드에서 재사용 가능한 전처리 기능

기존 분석에서는 설정 Sampling Rate가 50 Hz이지만 실제 평균 기록률이 약 22 Hz라고 보고되었음. 해당 수치를 그대로 가정하지 말고 실제 학습 데이터에서 다시 확인할 것.

확인되지 않은 데이터 형식이나 센서 정보를 임의로 결정하지 말 것. 원본 데이터는 수정하거나 삭제하지 않을 것.

### 5.2. Resampling (리샘플링)

1. 행 번호가 아닌 `time_ms`를 기준으로 실제 시간축을 구성할 것.
2. 실제 Sampling Rate 및 기록 간격 분포를 확인할 것.
3. 불규칙하게 기록된 데이터를 일정한 Sampling Rate로 변환할 것.
4. 초기 설정은 20 Hz(50 ms 간격)로 하되 Config에서 변경 가능하게 할 것.
5. 짧은 결측 구간에는 필요한 경우 Linear Interpolation을 적용할 것.
6. 원본 샘플 간격이 100 ms 이상인 구간은 Missing Data Mask로 표시할 것. 임계값을 Config에서 변경할 수 있게 할 것.
7. 긴 결측 구간은 무조건 보간하지 말고, 마스크 및 Window 제외 기준으로 처리할 것. 모델 입력에는 NaN/Inf가 남지 않도록 할 것.
8. 서로 다른 파일, 피험자 및 Trial 사이를 연결하여 보간하지 않을 것.
9. Label은 범주형 데이터로 처리하고 Linear Interpolation을 적용하지 않을 것.
10. 중복 Timestamp 및 비정상적인 시간 순서에 대한 처리 방식을 명시할 것.
11. 다운샘플링이 필요한 경우 Aliasing 방지용 필터를 고려할 것.
12. 오프라인 선형 보간이 다음 샘플을 필요로 할 수 있으므로 실시간 추론에서는 필요한 지연을 명시하거나 별도의 인과적 보간 방식을 사용할 것. 학습·평가·실시간 간 전처리 차이를 숨기지 않을 것.

### 5.3. Gyroscope Bias Correction (자이로 영점 보정)

1. 신뢰할 수 있는 정지 구간이 존재하는 경우 센서별, 축별 자이로 평균 Bias를 계산하고 제거할 것.
2. 센서별로 독립적으로 보정할 것.
3. 정지 구간이 없으면 임의로 보정하지 않을 것.
4. 전체 보행 파일의 평균 자이로 값을 Bias로 간주하여 제거하지 않을 것. CW/CCW 회전 정보가 사라질 수 있음.
5. Bias Correction 적용 여부를 Config에서 선택할 수 있도록 할 것.
6. 보정에 사용한 구간, 센서 및 Bias 값을 기록할 것.
7. Test/Inference에서 적용하는 보정은 실제 추론 시점에 확보할 수 있는 정지 측정값 또는 사전 캘리브레이션 정보에 기반할 것. 정답 Label이나 미래 동작 구간에 의존하지 않을 것.

### 5.4. Gravity Direction Estimation (중력 기준 방향 추정)

센서 재착용 시 발생하는 센서 좌표계 방향 변화의 영향을 줄이기 위해 센서별 수직 방향을 추정할 것.

1. 센서별 가속도 XYZ 데이터에 약 1초 동안 Moving Average 등의 평활화를 적용하여 중력 기준 방향을 추정할 것.
2. 평활화된 가속도 벡터를 정규화하여 단위벡터 `u`를 계산할 것.
3. 수직축의 양의 방향(예: 물리적 위쪽)을 모든 센서에서 일관되게 정의할 것. 가속도계가 정지 시 측정하는 specific force의 부호 및 센서 축 정의를 실제 데이터에서 확인할 것.
4. 평활화 방식과 시간을 Config에서 변경할 수 있도록 구성할 것.
5. 초기 방식은 Causal Moving Average, 평활화 시간은 1초로 설정할 것.
6. 벡터 크기가 0에 가깝거나 방향 추정이 불안정한 경우 처리 기준을 명시할 것.
7. 결측 구간을 넘어 평활화하지 않도록 하고 유효한 측정값을 기반으로 추정할 것.
8. 미래 데이터에 의존하지 않도록 구현하고 초기 평활화 구간의 처리 방식을 정의할 것.
9. 보행 중 동적 가속도에 의해 중력 방향 추정 오차가 발생할 수 있음을 고려할 것. 완벽한 자세 보정 또는 재착용 불변성을 보장한다고 가정하지 않을 것.
10. 중력 추정을 위해 평활화한 가속도와 실제 모델 Feature 계산에 사용하는 가속도를 구분할 것. 별도 필터를 설정하지 않는 한 원래의 시계열 파형을 과도하게 평활화하지 않을 것.

### 5.5. Gravity-based Feature Transformation (중력 기준 특징 변환)

각 센서의 가속도 및 각속도 XYZ 벡터를 다음 세 가지 Feature로 변환할 것.

- Magnitude: 전체 벡터의 크기
- Signed Vertical: 중력 기준 수직축 성분(부호 유지)
- Horizontal Magnitude: 수평 성분의 크기

센서 측정 벡터를 `v`, 중력 기준 단위벡터를 `u`라고 할 때:

```python
magnitude = np.linalg.norm(v)
vertical = np.dot(v, u)
horizontal = np.linalg.norm(v - vertical * u)
```

| Feature | 설명 |
|---|---|
| `acc_magnitude` | 가속도 전체 크기 |
| `acc_vertical` | 가속도 수직 성분 |
| `acc_horizontal` | 가속도 수평 성분 크기 |
| `gyro_magnitude` | 각속도 전체 크기 |
| `gyro_vertical` | 각속도 수직 성분 |
| `gyro_horizontal` | 각속도 수평 성분 크기 |

센서 하나당 6개, 센서 3개 기준 총 18개의 Feature를 생성한다.

- CW turn walk와 CCW turn walk를 구분할 수 있도록 수직 각속도에 절댓값을 적용하지 않을 것.
- 가속도 및 자이로의 단위와 부호 체계를 일관되게 유지할 것.
- XYZ와 수직축 벡터에 동일한 좌표 회전을 적용했을 때 변환 Feature가 일관되는지 합성 데이터로 검증할 것.
- 수평 성분의 전후·좌우 방향 정보는 이 변환에서 사라질 수 있음을 명시할 것.

### 5.6. Feature Selection (입력 데이터 선택)

다음 네 가지 입력 방식을 Config에서 선택할 수 있도록 할 것.

| Feature Type | 모델 입력 | 채널 수(센서 3개 기준) |
|---|---|---:|
| `xyz` | 기존 Acc/Gyro XYZ | 18 |
| `magnitude` | Acc/Gyro 전체 크기 | 6 |
| `gravity_based` | Magnitude + Signed Vertical + Horizontal Magnitude | 18 |
| `combined` | 기존 XYZ + Gravity-based Feature | 36 |

1. 선택한 센서 개수 및 Feature Type에 따라 입력 채널 수를 자동 계산할 것.
2. `gravity_based`에서는 기존 XYZ를 모델 입력에서 제외할 것.
3. `combined`에서는 기존 XYZ 및 중력 기준 Feature를 함께 입력할 것.
4. 네 가지 방식 모두 동일한 Resampling, 결측 기준 및 Windowing 조건에서 비교할 수 있도록 구성할 것.
5. Feature 이름과 채널 순서를 일관되게 관리하고 저장할 것.
6. `time_ms`, Subject ID, Trial ID, 날짜, Label은 입력 Feature에 포함하지 않을 것.
7. Missing Data Mask를 모델 입력으로 사용할 경우 추가 채널 수를 자동 반영할 것. 이진 마스크는 센서 값과 같은 방식으로 Z-score 정규화하지 않을 것.
8. `xyz`와 `magnitude`에서는 불필요한 중력 방향 추정 연산을 수행하지 않아도 됨. 다만 비교 대상 Window는 동일하도록 관리할 것.

### 5.7. Normalization (정규화)

1. 채널별 Z-score Normalization을 기본으로 할 것.
2. 평균 및 표준편차는 Validation을 제외한 실제 Train 데이터에서만 계산할 것.
3. Validation, Test 및 Inference에는 Train에서 계산한 동일한 통계량을 적용할 것.
4. 파일별 또는 피험자별 독립 Z-score Normalization은 적용하지 않을 것.
5. 통계량은 유효한 Train 시점에서만 계산하여 결측값과 신뢰도가 낮은 보간값의 영향을 줄일 것. 가능하면 중첩 Window 생성 전 유효 시계열에서 계산하여 중복 가중을 피할 것.
6. 표준편차가 0에 가까운 채널에 대한 안전한 처리 방식을 정의할 것.
7. 계산한 통계량, Feature 이름 및 순서를 Checkpoint와 함께 저장할 것.
8. Normalization 적용 여부 및 방식을 Config에서 선택할 수 있도록 할 것.
9. Test 데이터에서 통계량을 새롭게 계산하지 않을 것.

### 5.8. Sliding Window (시계열 데이터 분할)

1. 일정한 시간 길이의 Sliding Window를 생성할 것.
2. Window Duration 및 Stride를 Config에서 변경할 수 있도록 할 것.
3. 초기 Window Duration은 3초, Stride는 0.5초로 설정할 것.
4. 20 Hz 기준 Window는 60 Time Steps, Stride는 10 Time Steps로 구성할 것.
5. Window 전체를 평균·표준편차 등으로 요약하지 않고 시간 순서가 유지된 파형을 입력할 것.
6. 서로 다른 피험자, Trial, 파일 및 분리된 연속 기록 구간을 연결하여 하나의 Window를 만들지 않을 것.
7. Window보다 짧은 기록은 기본적으로 제외하고 제외 개수를 출력할 것. Padding을 지원하는 경우 처리 방식을 명시할 것.
8. 결측 비율이 높은 Window를 제외할 수 있도록 할 것.
9. Window 내부에 여러 Label이 존재할 경우 아래 방식 중 하나를 Config에서 선택할 수 있도록 할 것.
   - `last`: 마지막 시점의 Label
   - `majority`: 가장 많이 포함된 Label (동률 처리 기준 명시)
   - `pure`: 하나의 Label만 포함된 Window 사용
10. 초기 Label 결정 방식은 `last`로 설정할 것.
11. Window 시작 및 종료 시간, 피험자, Trial, 원본 파일 ID, 정답 Label을 메타데이터로 저장할 것.
12. 비교 실험에서 동일한 Window ID를 사용하여 데이터 선정 차이로 성능이 달라지지 않도록 할 것. 제외된 Window가 있다면 공통 평가 집합 및 제외 건수를 보고할 것.

20 Hz, 3초, 센서 3개 기준 입력 크기(마스크 제외):

| Feature Type | Input Shape (Time × Channel) |
|---|---|
| `xyz` | `(60, 18)` |
| `magnitude` | `(60, 6)` |
| `gravity_based` | `(60, 18)` |
| `combined` | `(60, 36)` |

### 5.9. 전처리 데이터 저장 및 재사용

```text
data/
├── train/
│   ├── raw/
│   └── processed/
│       ├── xyz/
│       ├── magnitude/
│       ├── gravity_based/
│       └── combined/
└── test/
    ├── raw/
    └── processed/
        ├── xyz/
        ├── magnitude/
        ├── gravity_based/
        └── combined/
```

1. Feature Type별 전처리 결과를 독립적으로 저장할 것.
2. 기존 전처리 데이터를 재사용하거나 새롭게 생성할 수 있게 할 것.
3. 원본 파일, 센서 구성, 전처리 설정 및 구현 버전이 변경된 경우 이전 캐시를 잘못 재사용하지 않도록 검증할 것.
4. 전처리 저장 형식(CSV, NPZ 등)을 실제 데이터에 적합하게 선택하고 README에 설명할 것.
5. 파일별 피험자, Trial, 원본 Label, 전처리 설정 및 Feature 순서를 함께 기록할 것.
6. NaN, Inf, 결측값, Label 오류 및 입력 Shape 오류를 검증할 것.
7. 피험자별, Class별, Trial별 생성 Window 개수 및 제외 사유를 출력할 것.
8. Train, Validation, Test 및 Inference에서 공통 전처리 로직을 재사용할 것.
9. 학습 데이터 분리 및 정규화 통계량에 의존하지 않는 전처리 결과를 캐시하고, 실험별 Normalization은 별도로 적용하는 방식을 우선할 것.
10. 정규화 또는 분리 결과까지 캐시하는 경우 해당 실험의 데이터 분리 정보와 통계량을 캐시 검증에 포함할 것.

## 6. Dataset 및 Data Split

1. `dataset.py`에 PyTorch Dataset 및 DataLoader에 필요한 데이터 로딩 기능을 구현할 것.
2. Config에서 선택한 피험자와 센서 데이터만 사용할 것.
3. Validation은 `data/train/` 내부에서만 분리할 것.
4. Train/Validation 비율의 초기 예시는 80:20이며 Config에서 변경할 수 있도록 할 것.
5. 피험자 단위, Trial 단위 또는 Session 단위 분리를 지원할 것.
6. Data Leakage 방지를 위해 원본 파일이나 피험자 그룹을 먼저 분리한 후 Windowing을 수행할 것.
7. 동일 Trial의 중첩 Window가 Train 및 Validation에 동시에 포함되지 않도록 할 것.
8. Test는 가중치 학습, Validation, Best Model 선정 및 하이퍼파라미터 결정에 사용하지 않을 것.
9. Cross-subject Generalization 실험에서는 Train과 Test 피험자가 겹치지 않는지 확인할 것.
10. 동일 피험자의 재착용 성능 평가에서는 날짜 또는 Session 단위로 분리하고 데이터 중복 여부를 검증할 것.
11. 피험자 수가 적거나 특정 Class가 누락되어 분리 조건을 만족할 수 없다면 명확히 보고할 것. 임의로 Window 단위 무작위 분리로 변경하지 않을 것. 필요하면 적절한 그룹 분리 또는 교차검증을 제안할 것.
12. Train, Validation 및 Test의 피험자 목록, Trial 목록, Class별 데이터 및 Window 개수를 출력할 것.
13. 실험의 데이터 분리 정보를 별도 파일에 저장할 것.
14. 모델 비교 시 동일한 분리 결과를 재사용할 수 있도록 할 것.

## 7. 모델 아키텍처 및 확장성 (Model Architecture & Extensibility)

### 7.1. 초기 모델: 1D CNN

`models/cnn_1d.py`에서 독립적으로 구현할 것.

1. PyTorch `nn.Module` 기반 1D CNN으로 구성할 것.
2. 공통 Dataset 및 모델 입력 계약은 `(Batch, Time, Channel)`로 유지하고, CNN 내부에서 `Conv1d`에 필요한 `(Batch, Channel, Time)`으로 변환할 것.
3. 선택한 Feature Type 및 센서 개수에 따라 입력 채널 수가 자동 설정되도록 할 것.
4. Conv1d, Batch Normalization 또는 적절한 정규화 Layer, ReLU, Pooling, Dropout, Global Average Pooling 및 Fully Connected Layer 등을 활용할 것.
5. 최종 출력은 `(Batch, 5)` 형태의 Logits로 구성할 것. CrossEntropyLoss 사용 시 모델 내부에서 Softmax를 적용하지 않을 것.
6. Conv Layer 개수, Hidden Channels, Kernel Size, Dropout 등을 Config에서 변경할 수 있게 할 것.
7. 모델의 입력 및 출력 Shape와 전체/학습 가능 Parameter 수를 출력하고 검증할 것.
8. 데이터 규모에 비해 과도하게 복잡한 구조는 피할 것.

### 7.2. 새로운 모델 추가 및 선택

추후 사용자가 `models/`에 새로운 모델 파일을 추가하더라도 전체 학습 코드를 수정하지 않아도 되는 구조를 반드시 구현할 것.

목표 예시:

```text
models/
├── __init__.py      # 공통 Model Factory / Registry
├── cnn_1d.py        # 현재 구현
├── lstm.py          # 향후 사용자 추가
├── gru.py           # 향후 사용자 추가
└── transformer.py   # 향후 사용자 추가
```

1. `models/__init__.py` 또는 필요한 경우 작은 별도 Factory 모듈에 모델 생성 인터페이스(예: `build_model`)를 구현할 것.
2. 모델 이름을 Config의 `model.name`으로 선택할 것. 특정 모델을 `train.py`, `evaluate.py`, `inference.py`에서 직접 import하거나 모델별 `if/elif` 분기를 반복하지 않을 것.
3. 명시적인 Model Registry 방식으로 구성할 것. 새 모델 파일을 작성하고 등록부에 한 번 등록한 뒤 Config의 모델 이름 및 파라미터를 변경하면 사용할 수 있어야 함. 등록 데코레이터 등을 사용하는 경우에도 모듈 import 방법을 README에 명시할 것.
4. 모든 모델은 공통 `nn.Module` 인터페이스를 사용하고, 생성 시 `input_channels`, `num_classes` 및 필요한 모델별 설정을 받을 수 있도록 할 것. Window 길이가 필요한 모델에는 공통 입력 정보를 전달할 수 있도록 할 것.
5. 공통 입력은 `(B, T, C)`, 출력은 `(B, num_classes)` Logits로 통일할 것. 모델별 입력 차원 변환은 각 모델 내부에서 처리할 것.
6. 모델별 하이퍼파라미터는 `model.params` 아래에서 관리하고, 해당 모델에서만 사용하도록 할 것.
7. 학습, 평가, 추론, Loss, Metric, Dataset 및 전처리 로직은 모델 아키텍처에 종속되지 않도록 할 것.
8. 등록되지 않은 모델 이름이나 잘못된 모델별 파라미터를 지정하면 사용 가능한 모델 목록과 오류 원인을 출력할 것.
9. Checkpoint에는 모델 이름, 모델별 파라미터, 입력 채널 수, Window 길이, Feature 순서 및 출력 Class 수를 저장할 것. Test 및 Inference에서는 저장된 모델 설정을 사용하여 동일한 아키텍처를 복원할 것.
10. 새 모델을 추가해도 `train.py`, `evaluate.py`, `inference.py`, `dataset.py`, `preprocessing.py`를 변경하지 않는 것을 목표로 할 것.
11. README에 새 모델 추가 예시(모델 클래스, 등록 방법, Config 변경 방법, 입력/출력 Shape)를 구체적으로 작성할 것.
12. 임시 소형 Dummy 모델을 등록하는 검증 등을 통해 실제로 공통 학습 및 평가 로직이 모델에 독립적인지 확인할 것. 요청하지 않은 LSTM/GRU/Transformer 전체 구현은 현재 단계에서 하지 않아도 됨.

모델 선택 방식 예시:

```yaml
model:
  name: cnn_1d
  input_channels: auto
  num_classes: 5
  params:
    hidden_channels: [32, 64, 128]
    kernel_size: 5
    dropout: 0.3
```

추후 LSTM을 등록한 경우 다음처럼 변경하여 사용할 수 있도록 할 것(아래는 확장 예시이며 현재 구현 대상은 아님).

```yaml
model:
  name: lstm
  input_channels: auto
  num_classes: 5
  params:
    hidden_size: 128
    num_layers: 2
    dropout: 0.3
```

## 8. 모델 학습 (Training)

`train.py`에서 다음 기능을 구현할 것.

1. `data/train/`의 지정 피험자 데이터만 사용하여 학습할 것.
2. Train Dataset으로 가중치를 업데이트하고 Validation Dataset으로 성능을 검증할 것.
3. Loss Function은 기본적으로 CrossEntropyLoss를 사용하고, Optimizer는 Adam 또는 AdamW를 Config에서 선택 가능하게 할 것.
4. Epoch, Batch Size, Learning Rate, Weight Decay, Optimizer, Loss, Scheduler 및 Early Stopping 설정을 Config에서 관리할 것.
5. Class별 데이터 개수 및 Class Imbalance를 확인하고 필요에 따라 Class Weight를 선택할 수 있도록 할 것. 가중치는 실제 Train 데이터에서만 계산할 것.
6. Epoch별 Train/Validation Loss, Accuracy, Macro F1-score 및 Learning Rate를 기록할 것.
7. Best Model 선정 기준을 Config에서 변경할 수 있게 하고 초기 기준은 Validation Macro F1-score로 설정할 것.
8. `best.pth` 및 `last.pth`를 각각 저장할 것.
9. Early Stopping 적용 여부 및 Patience를 선택할 수 있도록 할 것.
10. Checkpoint 기반 학습 재개를 지원할 것. Optimizer, Scheduler, Epoch, Best Score 및 가능하면 RNG 상태를 복원할 것.
11. 학습 진행 상태를 터미널에서 확인할 수 있게 할 것.
12. 전체 학습 시간 및 Epoch별 소요 시간을 기록할 것.
13. 모델 생성은 공통 Model Factory를 사용할 것.

## 9. 모델 평가 (Evaluation)

`evaluate.py`에서 다음 기능을 구현할 것.

1. `data/test/`의 지정 피험자 데이터만 평가할 것.
2. 지정된 Checkpoint를 불러와 평가하고 가중치를 업데이트하지 않을 것.
3. `model.eval()` 및 `torch.inference_mode()` 또는 `torch.no_grad()`를 사용할 것.
4. Checkpoint에 저장된 모델 아키텍처, 센서 순서, Feature Type, Label Mapping, 전처리 설정 및 Normalization 통계량을 사용할 것.
5. 평가 설정과 Checkpoint 설정이 호환되지 않으면 명확한 오류를 출력할 것. Test 피험자와 평가 결과 저장 경로는 변경 가능할 것.
6. 다음 지표를 계산할 것.
   - Accuracy, Balanced Accuracy
   - Precision, Recall, F1-score (Class별)
   - Macro F1-score, Weighted F1-score
   - Confusion Matrix 및 Normalized Confusion Matrix
7. 전체, Class별, 피험자별 및 Trial별 성능을 출력할 것.
8. 각 Class의 Test Sample 개수를 출력하고 특정 Class가 없으면 명시할 것. Macro F1 및 Balanced Accuracy에서 누락 Class와 zero division을 처리하는 기준을 문서화할 것.
9. CW↔CCW, Stairs up↔Stairs down 간 오분류를 별도로 확인할 수 있게 할 것.
10. 다음 항목을 Window별 `predictions.csv`에 저장할 것.
    - Subject ID, Trial ID, 원본 파일 ID
    - Window Start Time, End Time
    - Ground Truth, Prediction, Class Name
    - Class별 예측 확률
    - 정답 여부
11. 예측 확률은 Logits에 Softmax를 적용하여 계산할 것.
12. 평가 및 시각화 결과는 고정된 5개 Class 순서로 출력할 것.
13. Test 결과에 따라 자동으로 모델 또는 하이퍼파라미터를 변경하지 않을 것.
14. 모델 생성은 공통 Model Factory를 사용할 것.

## 10. 결과 시각화 (Visualization)

`utils/visualization.py`에서 다음 그래프를 생성할 수 있도록 구현할 것.

### 10.1. 전처리 관련

- 원본 센서 XYZ 파형
- Resampling 전후 파형
- 중력 기준 방향 추정 결과
- Gravity-based Feature 변환 결과
- Normalization 전후 파형
- Missing Data 및 Window 분할 결과

### 10.2. 학습 관련

- Epoch별 Train/Validation Loss
- Epoch별 Train/Validation Accuracy
- Epoch별 Train/Validation Macro F1-score
- Epoch별 Learning Rate

### 10.3. 평가 관련

- Confusion Matrix 및 Normalized Confusion Matrix
- Class별 Precision, Recall, F1-score
- 피험자별 Accuracy 및 Macro F1-score
- 시간에 따른 Ground Truth와 Prediction 비교
- 시간에 따른 Class별 예측 확률

Ground Truth와 Prediction의 시간축을 일치시키고, 피험자/Trial별로 환경 전환 및 오분류 구간을 확인할 수 있게 할 것. Window Label이 마지막 시점 기준이라면 해당 시각을 예측 표시 기준으로 사용할 것.

모든 그래프는 PNG로 저장할 수 있게 하고, 저장 여부 및 전처리 그래프의 대상 파일을 선택할 수 있도록 구성할 것.

## 11. Inference (추론)

`inference.py`에서 다음 기능을 구현할 것.

1. 학습된 모델로 새로운 센서 데이터를 분류할 것.
2. Label이 없는 CSV도 분류할 수 있도록 할 것.
3. 지정된 Checkpoint를 사용하여 모델을 복원할 것.
4. 학습과 동일한 센서 종류/순서, Sampling Rate, Feature Type, 중력 방향 추정, Normalization, Window Duration, Stride 및 Label Mapping을 사용할 것.
5. 예측 Class와 Class별 예측 확률을 출력 및 저장할 수 있도록 할 것.
6. 데이터 수신 로직과 모델 추론 로직을 분리할 것.
7. 추후 실시간 사용을 고려하여 최근 Window 길이만큼의 센서 데이터를 유지하는 Buffer 인터페이스를 설계할 것. 중력 추정 및 보간에 필요한 추가 상태도 유지할 것.
8. 미래 시점에 의존하지 않는 추론 방식을 사용하거나, 불가피한 리샘플링 지연을 명확하게 설명할 것.
9. 실제 하드웨어 통신 방식이 확인되지 않았다면 통신 코드를 임의로 구현하지 말고 CSV 추론 및 시계열 Buffer 인터페이스까지만 구현할 것.
10. Window별 모델 추론 시간과 가능한 경우 전처리 시간을 기록할 것.
11. 모델 생성은 공통 Model Factory를 사용할 것.

## 12. Config 파일 구성

`configs/config.yaml`에서 전체 실험 설정을 통합 관리할 것. 아래는 초기 구현용 예시이며 실제 데이터 구조를 확인한 후 확정할 것.

```yaml
experiment:
  name: gait_classification
  seed: 42
  device: auto

data:
  train_dir: data/train
  test_dir: data/test
  train_subjects: all
  test_subjects: all
  sensors: all
  validation:
    enabled: true
    ratio: 0.2
    split_by: subject

preprocessing:
  resampling:
    enabled: true
    sampling_rate: 20
    interpolation: linear
    max_gap_ms: 100
  missing_data:
    use_mask: false
    max_missing_ratio: 0.1
  bias_correction:
    enabled: true
    method: stationary_mean
  gravity_estimation:
    smoothing_method: moving_average
    smoothing_duration: 1.0
    causal: true
  features:
    # xyz, magnitude, gravity_based, combined
    type: gravity_based
  normalization:
    enabled: true
    method: zscore
    fit_on: train_only
  window:
    duration: 3.0
    stride: 0.5
    label_method: last
  cache:
    reuse_processed: true
    force_reprocess: false

model:
  name: cnn_1d
  input_channels: auto
  num_classes: 5
  params:
    hidden_channels: [32, 64, 128]
    kernel_size: 5
    dropout: 0.3

training:
  epochs: 100
  batch_size: 64
  learning_rate: 0.001
  weight_decay: 0.0001
  optimizer: AdamW
  loss: cross_entropy
  use_class_weight: false
  scheduler:
    enabled: true
    name: ReduceLROnPlateau
    factor: 0.5
    patience: 5
  early_stopping:
    enabled: true
    patience: 15
  checkpoint:
    monitor: val_macro_f1
    mode: max
    save_best: true
    save_last: true
    resume: false
    resume_path: null

evaluation:
  checkpoint_path: null
  save_predictions: true
  save_confusion_matrix: true
  save_subject_metrics: true
  save_trial_metrics: true

inference:
  checkpoint_path: null

output:
  checkpoint_dir: outputs/checkpoints
  log_dir: outputs/logs
  result_dir: outputs/results

labels:
  1: CW turn walk
  2: CCW turn walk
  3: Stairs up
  4: Stairs down
  5: Sit-to-stand

label_mapping:
  1: 0
  2: 1
  3: 2
  4: 3
  5: 4
```

- 실제 피험자 ID, 센서 이름 및 열 이름은 학습 데이터를 확인하여 반영할 것.
- `all`뿐 아니라 ID 또는 센서 목록 지정도 지원할 것.
- 설정값의 자료형 및 유효 범위를 검증할 것.
- 입력 채널 수, 출력 Class 수 및 모델별 설정 간 불일치를 검증할 것.
- Scheduler의 성능 지표 및 방향(max/min)을 명시할 것.
- Validation이 비활성화되면 Validation 기반 Scheduler, Early Stopping 및 Best Checkpoint 선정 기준을 임의로 적용하지 말고 호환되는 설정을 요구할 것.
- Config의 모든 설정은 실제 코드에서 사용하고, 사용되지 않는 옵션은 제거할 것.
- 각 Config 섹션 및 주요 설정에 사용자가 직접 수정할 수 있도록 간단한 주석을 작성할 것.

## 13. 실험 결과 및 Checkpoint 관리

실험마다 고유한 Experiment Name 또는 Run ID를 생성하고 이전 결과를 덮어쓰지 않도록 할 것.

```text
outputs/
├── checkpoints/
│   └── experiment_001/
│       ├── best.pth
│       └── last.pth
├── logs/
│   └── experiment_001/
│       ├── training_log.csv
│       └── training.log
└── results/
    └── experiment_001/
        ├── config.yaml
        ├── dataset_split.json
        ├── feature_names.json
        ├── normalization_stats.npz
        ├── training/
        │   ├── loss_curve.png
        │   ├── accuracy_curve.png
        │   ├── f1_curve.png
        │   └── learning_rate_curve.png
        └── evaluation/
            └── test_run_001/
                ├── metrics.csv
                ├── class_metrics.csv
                ├── subject_metrics.csv
                ├── trial_metrics.csv
                ├── predictions.csv
                ├── confusion_matrix.png
                ├── normalized_confusion_matrix.png
                └── timelines/
```

Checkpoint에 다음 정보를 포함할 것.

- Model State Dictionary
- 모델 이름, 모델별 파라미터, 입력 채널 수, Window 길이 및 출력 차원
- Optimizer State Dictionary
- Scheduler State Dictionary (사용하는 경우)
- Epoch, Best Validation Score 및 학습 재개에 필요한 상태
- Input Feature Names 및 순서
- Label Mapping
- Normalization 통계량
- Preprocessing Configuration
- 학습 피험자 및 데이터 분리 정보

동일한 Checkpoint를 이용하여 학습 재개, Test 및 Inference가 가능하도록 구성할 것. 평가를 반복할 때는 별도의 Test Run ID를 사용하고 해당 평가의 피험자 및 설정도 저장할 것.

## 14. 실험 재현성 (Reproducibility)

1. `utils/seed.py`에서 공통 Random Seed 설정을 구현할 것.
2. Python, NumPy, PyTorch 및 필요한 경우 CUDA와 DataLoader Worker의 Seed를 설정할 것.
3. 실험별 전체 Config, 데이터 분리 결과, 데이터 파일 정보 및 Feature 순서를 저장할 것.
4. Python 및 주요 라이브러리 버전을 기록할 것.
5. 동일한 조건에서 가능한 한 동일한 실험 결과를 재현할 수 있도록 구성할 것.
6. GPU 연산 등에서 완전한 재현성이 보장되지 않는 경우 README에 한계를 명시할 것.

## 15. 전처리 및 모델별 비교 실험

다음 네 가지 입력 방식에 대해 비교 실험이 가능하도록 구성할 것.

| Experiment | Feature Type | Input Channels (센서 3개) |
|---|---|---:|
| Experiment 1 | `xyz` | 18 |
| Experiment 2 | `magnitude` | 6 |
| Experiment 3 | `gravity_based` | 18 |
| Experiment 4 | `combined` | 36 |

전처리 비교 시 다음 조건을 동일하게 유지할 것.

- Train, Validation 및 Test 피험자/Trial과 평가 Window 집합
- 센서 구성
- Sampling Rate, Window Duration, Stride 및 Label 결정 방식
- 1D CNN 기본 구조
- Learning Rate, Batch Size, 최대 Epoch, 모델 선정 기준 및 Random Seed

입력 채널 변화에 따른 Parameter 수 차이를 기록할 것.

Accuracy, Balanced Accuracy, Macro F1-score, Class별 F1-score 및 Confusion Matrix를 비교하고, 특히 CW↔CCW와 Stairs up↔Stairs down 혼동에 주목할 것.

추후 새로운 모델을 등록한 경우 동일한 데이터 분리 및 전처리를 재사용하여 모델별 비교 실험을 수행할 수 있도록 할 것.

최적 전처리 및 모델 선정은 Validation 결과를 기준으로 수행하고, Test Dataset은 최종 성능 평가에 사용할 것. 여러 사전 정의된 방법을 Test에서 보고하는 경우 Test 성능을 보고 다시 설정을 선택하지 않을 것.

측정 날짜와 피험자가 동시에 달라지는 데이터라면 재착용 효과와 피험자 간 차이를 독립적으로 구분하기 어려울 수 있다는 한계를 명시할 것.

## 16. 코드 작성 원칙 및 가독성 (Code Readability & Maintainability)

사용자가 구현된 Python 코드를 직접 열어 확인하고 수정할 예정이므로, 코드의 가독성과 유지보수성을 반드시 고려할 것. 단순히 동작하는 코드만 작성하는 것이 아니라, 사람이 읽고 흐름을 파악하기 쉬운 형태로 작성할 것.

### 16.1. 줄바꿈 및 코드 형식

1. PEP 8을 기준으로 일관된 코드 스타일을 유지할 것. 들여쓰기는 공백 4칸을 사용하고, 한 줄 길이는 가급적 88자 이내로 작성할 것.
2. 최상위 함수 및 클래스 정의 사이에는 빈 줄 2개, 클래스 내부 메서드 사이에는 빈 줄 1개를 둘 것.
3. 함수 내부에서도 데이터 로딩, 전처리, 모델 생성, 학습, 평가, 결과 저장 등 서로 다른 논리적 단계 사이에 적절한 빈 줄을 둘 것.
4. 여러 명령문을 세미콜론으로 한 줄에 작성하지 않을 것. 여러 동작을 지나치게 압축한 표현을 피할 것.
5. 긴 함수 호출, 함수 인자, 리스트, 딕셔너리 및 조건식은 괄호와 줄바꿈을 이용하여 읽기 쉽게 작성할 것.
6. Import는 표준 라이브러리, 외부 라이브러리, 프로젝트 내부 모듈 순서로 구분하고 그룹 사이에 빈 줄을 둘 것.
7. 반복문이나 조건문의 본문을 불필요하게 한 줄로 압축하지 않을 것.
8. 하나의 파일 내부에서 주요 기능이 명확하게 구분되도록 필요에 따라 간결한 섹션 주석을 사용하되, 과도한 장식이나 불필요한 빈 줄은 피할 것.
9. 가능하면 Black 또는 Ruff formatter와 호환되는 형태로 작성할 것. 기존 환경에 새로운 포맷 도구를 강제 설치하지는 않을 것.

예시:

```python
# 피해야 하는 방식
model = build_model(config, input_channels, num_classes).to(device); optimizer = build_optimizer(model, config)

# 권장 방식
model = build_model(
    config=config,
    input_channels=input_channels,
    num_classes=num_classes,
).to(device)

optimizer = build_optimizer(
    model=model,
    config=config,
)
```

위 코드는 스타일 예시이며 실제 함수의 인자 정의는 프로젝트에 맞게 구성할 것.

### 16.2. 변수명, 주석 및 함수 구성

1. 의미가 명확한 변수 및 함수 이름을 사용할 것. 예: `train_loader`, `validation_loss`, `window_size`, `input_channels`, `gravity_direction`.
2. 주요 함수와 클래스에는 Type Hint 및 Docstring을 작성할 것.
3. 각 함수의 목적, 주요 입력 및 출력, Tensor Shape를 쉽게 확인할 수 있도록 작성할 것.
4. 사용자가 전처리와 학습 흐름을 이해할 수 있도록 중요한 연산에는 간결한 한국어 설명 주석을 작성할 것. 변수명 및 함수명은 영어로 통일할 것.
5. 코드 자체만으로 쉽게 알 수 있는 동작에 불필요한 주석을 반복하지 않을 것. 특히 중력 방향 추정, Label Mapping, 데이터 분리 및 정규화의 이유를 설명할 것.
6. 함수가 지나치게 길거나 서로 다른 역할을 수행하는 경우 의미 있는 함수로 분리할 것. 반대로 작은 기능까지 불필요하게 세분화하지 않을 것.
7. `train.py`, `evaluate.py`, `inference.py`는 전체 실행 흐름을 위에서 아래로 쉽게 파악할 수 있는 `main()` 구조를 사용하고 `if __name__ == "__main__":` 진입점을 명시할 것.
8. 복잡한 한 줄의 List Comprehension, 중첩 조건식, 과도한 추상화 및 불필요한 클래스 계층 구조를 피할 것.
9. 공통 전처리, 모델 생성, Metric 계산 등의 로직을 재사용하고 중복 코드를 최소화할 것.
10. 모델별 로직은 `models/` 내부에서 관리하여 사용자가 모델 파일만 확인해도 아키텍처를 이해할 수 있도록 할 것.

### 16.3. 프로젝트 관리 및 안전한 수정

1. 불필요한 하드코딩을 피하고 실험 설정은 Config에서 관리할 것.
2. 경로는 `pathlib.Path`를 사용하고 프로젝트 루트를 기준으로 해석하여 Windows 및 Ubuntu에서 실행할 수 있도록 할 것.
3. 기존 원본 데이터, 기존 실험 결과 및 사용자 파일을 임의로 삭제하거나 덮어쓰지 않을 것.
4. 잘못된 피험자 ID, 데이터 누락, 채널 불일치, Label 오류, 설정 오류에 대해 구체적인 예외 메시지를 출력할 것.
5. 광범위한 예외 처리로 오류를 숨기지 않을 것.
6. 프로젝트 규모에 비해 불필요하게 복잡한 구조나 외부 프레임워크를 추가하지 않을 것.
7. `requirements.txt`에 필요한 패키지 및 확인된 호환 버전을 작성할 것. PyTorch CPU/CUDA 설치 차이는 README에서 설명할 것.
8. `.gitignore`에 가상환경, Python 캐시, 대용량 센서 데이터 및 모델 Checkpoint 등 불필요한 Git 관리 대상을 제외할 것. 기존 Git 설정은 불필요하게 변경하지 않을 것.
9. 새로운 모델을 추가할 때 수정해야 하는 파일을 최소화하고 구체적인 예시를 README에 작성할 것.

### 16.4. 코드 확인 및 수정 편의성

1. 사용자가 모든 소스코드를 직접 열어 확인하고 이해하며 수정할 수 있도록, 구현한 코드를 프로젝트 내부의 실제 `.py` 파일에 저장할 것.
2. 과도한 추상화, 복잡한 상속 구조, 동적 모듈 로딩 및 불필요한 디자인 패턴 사용을 지양할 것. 모델 선택에는 7.2절의 단순하고 명시적인 Model Registry / Factory만 사용할 것.
3. 모델 아키텍처는 각 모델 파일에서 전체 구조를 한눈에 확인할 수 있도록 작성할 것. 모델의 Layer 구성은 `__init__()`에서, 데이터의 순전파 과정은 `forward()`에서 명확하게 확인할 수 있도록 할 것.
4. 전처리 과정과 학습 과정은 실제 실행 순서에 따라 쉽게 파악할 수 있도록 작성할 것. 주요 처리 단계 사이에는 충분한 줄바꿈을 적용할 것.
5. 주요 기능별로 간결한 한국어 설명 주석을 작성하고, 중요한 Tensor Shape 변화와 계산의 목적을 명시할 것.
6. 사용자가 새로운 모델을 직접 작성하고 등록할 수 있도록 모델 클래스 전체 예시, 등록 코드, Config 변경 방법 및 실행 명령을 README.md에 제공할 것.
7. 새로운 모델 추가 시 공통 입력/출력 인터페이스를 준수하면 `train.py`, `evaluate.py`, `inference.py`, `dataset.py`, `preprocessing.py`를 수정할 필요가 없도록 구성할 것. 원칙적으로 새 모델 파일 작성, 등록부에 한 번 등록, Config 변경만으로 적용할 수 있어야 함.
8. 코드 작성 및 수정 완료 후 변경된 파일 목록, 주요 변경 코드, 변경 이유 및 직접 확인할 파일 경로를 설명할 것.
9. 코드의 확장성뿐만 아니라 사용자가 직접 읽고 수정하기 쉬운 직관적인 구조를 우선할 것. 불필요한 래퍼 함수나 간접 호출을 추가하지 않을 것.
10. 사용자에게 구현 결과를 설명할 때 실제 파일에 저장된 코드와 실행 결과를 기준으로 설명할 것. 계획이나 의사코드만 작성한 상태를 구현 완료로 표시하지 않을 것.

## 17. 개발 진행 방식 및 검증

### Step 1. 기존 프로젝트 분석

- 현재 폴더 및 파일 구조, README.md 확인
- 기존 Python 코드 및 재사용 가능한 기능 확인
- `data/train/`의 실제 CSV 파일 형식 확인
- 센서 종류, 채널, 단위 및 Timestamp 확인
- 피험자, Trial 및 측정 날짜 구분 방식 확인
- 실제 Sampling Rate 및 Label 구성 확인
- 기존 전처리 및 학습 코드 확인

이 단계에서는 `data/train/` 데이터만 분석하여 전처리와 학습 방식을 결정할 것. Test 데이터의 신호 특성이나 성능을 이용하여 개발 방향을 결정하지 않을 것.

### Step 2. 구현 계획 수립

코드를 수정하기 전에 다음 항목을 설명할 것.

- 실제 데이터 분석 결과 및 확인되지 않은 사항
- 전체 파일 구성 및 각 파일의 역할
- 데이터 전처리 Pipeline 및 캐시 구성
- Dataset 및 Data Split 방식
- 1D CNN 모델 아키텍처 및 입력/출력 Shape
- 모델 Factory/Registry 구조 및 새로운 모델 추가 방법
- Training, Evaluation 및 Inference 방식
- 실험 결과 저장 방식
- 예상 문제점과 대응 방법

실제 데이터에서 확인하지 못한 센서 정보, Label 구조, 피험자 구분 방식 등을 임의로 결정하지 말 것.

구현 계획에 대한 사용자의 검토 및 승인을 받기 전에는 프로젝트 코드를 수정하지 말 것.

### Step 3. 코드 구현

승인된 계획을 기준으로 각 파일을 작성 및 수정할 것. 기존 코드의 기능을 최대한 재사용하되 구조적으로 잘못된 부분을 수정할 경우 이유를 설명할 것.

코드 작성 중 16절의 줄바꿈, 가독성 및 유지보수 기준을 지속적으로 적용할 것.

### Step 4. 코드 검증

구현 완료 후 가능한 항목을 실제로 실행하여 검증할 것.

- CSV 로딩 및 피험자/센서 선택
- Timestamp 기반 Resampling 및 결측 처리
- Gyroscope Bias Correction
- Gravity-based Feature Transformation
- 동일 좌표 회전을 적용한 합성 벡터에서 변환 Feature 일관성
- 수직 각속도 부호 유지
- Train-only Normalization 및 통계량 저장/재사용
- Sliding Window 및 Label Mapping
- Train/Validation 데이터 분리 및 Data Leakage 방지
- 모델 입력/출력 Shape 및 Parameter 수
- Model Factory/Registry 및 새로운 모델 등록 후 공통 실행 가능 여부
- Training Loop 및 Validation 실행
- Checkpoint 저장, 로딩 및 학습 재개
- Evaluation 및 Inference 실행
- 평가 지표, 예측 CSV 및 그래프 생성
- 코드 구문 오류 및 가독성 기준 확인

가능하면 작은 데이터셋 및 소수 Epoch를 이용하여 Smoke Test를 수행할 것. Test 모드 검증은 합성 데이터 또는 별도 검증용 데이터로 우선 수행하고, 실제 Test Dataset의 최종 평가는 사용자가 요청할 때 수행할 것.

실제로 검증하지 못한 기능은 검증이 완료되었다고 주장하지 말고, 미검증 사유와 남은 항목을 명시할 것.

### Step 5. 최종 문서화

README.md에 다음 내용을 작성할 것.

- 프로젝트 목적, 전체 폴더 구조 및 파일별 역할
- 가상환경과 패키지 설치 방법 (Windows PowerShell 기준)
- Config 사용 및 설정 변경 방법
- Train/Test 피험자 및 센서 선택 방법
- 전처리 방식 선택 및 실행 방법
- 모델 선택 및 학습 방법
- 새로운 모델 파일 작성, 등록, Config 변경 및 실행 방법
- 모델 평가 및 Inference 실행 방법
- Checkpoint 사용 및 학습 재개 방법
- 실험 결과 저장 경로
- 전처리 방식별 및 모델별 비교 실험 방법
- 실제 구현 및 검증 결과
- 현재 확인된 데이터 및 방법론의 한계점

최종 보고에는 작성/수정한 파일 목록, 주요 변경 사항, 실제 실행한 명령과 결과, 미검증 항목 및 남은 문제점을 포함할 것.

---

## 개발 우선순위

1. Train/Test 독립 관리 및 Data Leakage 방지
2. 센서 방향 변화에 대응하는 전처리와 일관된 Label 처리
3. 1D CNN 학습 및 평가 기능의 정상 동작
4. 모델 추가가 쉬운 공통 인터페이스와 읽기 쉬운 코드 구조
5. 실험 재현성, 결과 저장 및 시각화
6. 향후 실시간 추론 확장 가능성

초기 목표는 무조건 높은 정확도를 얻는 것이 아니라, 전처리 방식과 모델 구조를 독립적으로 변경하고 동일한 조건에서 비교할 수 있는 신뢰성 높은 연구용 Classification Framework를 구축하는 것임.
