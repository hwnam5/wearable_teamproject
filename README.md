# 🚶 웨어러블 IMU 보행 동작 분류

몸에 착용한 **IMU 3개**(`bno` · `i1` · `i2`)의 가속도와 각속도로 **5가지 동작**을 분류하는 1D CNN 프로젝트

```text
센서 CSV → 전처리(보정 · 20 Hz 격자 · 중력 기준 특징) → 정규화 → 5초 윈도우 → 1D CNN → 동작 분류
```

| 라벨 | 동작 | 설명 |
|:---:|---|---|
| 1 | CW turn walk | 시계 방향 회전 보행 |
| 2 | CCW turn walk | 반시계 방향 회전 보행 |
| 3 | Stairs up | 계단 오르기 |
| 4 | Stairs down | 계단 내려가기 |
| 5 | Sit-to-stand | 앉았다 일어나기 |

---

## 📁 프로젝트 구조

```text
wearable_teamproject/
├── configs/
│   └── config.yaml          # ⭐ 모든 설정 (데이터 · 전처리 · 모델 · 학습 · 평가)
├── data/
│   ├── train/raw/subjectXXX/   # 학습용 CSV (학습 + 검증으로 나뉨)
│   ├── test/raw/subjectXXX/    # 테스트용 CSV
│   └── */processed/            # 전처리 결과 캐시 (자동 생성)
├── models/
│   ├── __init__.py          # 모델 등록부 (config의 model.name → 클래스)
│   └── cnn_1d.py            # 1D CNN 분류기
├── utils/
│   ├── metrics.py           # 정확도 · F1 · 혼동 행렬
│   ├── visualization.py     # 학습 곡선 · 혼동 행렬 · 전처리 그림
│   └── seed.py              # 난수 고정
├── HW/
│   ├── imu_logger_v1.ino    # 라벨과 센서값 녹화 (아두이노)
│   ├── imu_recorder_v1.ino  # 라벨 없이 센서값만 녹화
│   └── imu_label_gui_v2.py  # 수집 중 PC에서 동작 번호 전송
├── docs/images/             # README 그림
├── tests/test_pipeline.py   # 파이프라인 테스트
├── preprocessing.py         # CSV 검사 · 보정 · 격자 보간 · 중력 기준 특징
├── dataset.py               # 파일 탐색 · 학습/검증 분할 · 정규화 · 윈도우
├── experiment.py            # 명령줄 옵션 · 설정 검사 · 체크포인트 찾기/복원
├── train.py                 # 🏋️ 학습
├── evaluate.py              # 📊 테스트 평가 (라벨 필요)
├── inference.py             # 🔮 추론 (라벨 없는 새 파일)
└── requirements.txt         # 패키지 버전
```

| 실행 파일 | 언제 | 입력 | 결과 |
|---|---|---|---|
| `train.py` | 모델을 만들 때 | `data/train` | 모델 (`best.pth` · `last.pth`) |
| `evaluate.py` | 성능을 확인할 때 | `data/test` (**라벨 필요**) | 정확도 · F1 · 혼동 행렬 |
| `inference.py` | 새 녹화를 분류할 때 | CSV 1개 (**라벨 없어도 됨**) | 동작별 비율 · 최종 동작 |

---

## ⚙️ 환경 설정

**Python 3.10** 기준

```bash
conda create -n wearable_team python=3.10
conda activate wearable_team
```

PyTorch를 먼저 설치 (둘 중 하나)

```bash
# CPU
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu

# NVIDIA GPU (CUDA 12.8)
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
```

나머지 패키지 설치

```bash
python -m pip install -r requirements.txt
```

| 패키지 | 버전 |
|---|---|
| torch | 2.7.1 |
| numpy | 1.25.2 |
| pandas | 1.5.3 |
| matplotlib | 3.7.3 |
| PyYAML | 6.0.3 |
| tqdm | 4.67.1 |

---

## 📂 데이터 준비

CSV를 피험자 폴더에 넣기 (CSV는 Git에 올라가지 않음)

```text
data/train/raw/subject000/TRN0001_20261207_124823.csv
data/test/raw/subject001/REC0001.CSV
```

### CSV 형식

```text
# imu_logger_v2  labeled  target 50Hz sample-and-hold  units: acc g, gyro dps, mag uT
# time_ms = 실제 기록 시각(녹화 시작 후 ms). 처음 2000 ms 는 정지 구간(초록 LED)
time_ms,bno_ax,bno_ay,bno_az,bno_gx,bno_gy,bno_gz,bno_mx,bno_my,bno_mz,i1_ax,...,i2_gz,label
45,-0.925,0.053,-0.402,-0.22,0.34,1.12,42.0,5.3,4.6,-0.708,...,3
```

| 열 | 의미 |
|---|---|
| `time_ms` | 녹화 시작 후 시각 (ms) |
| `{센서}_ax · ay · az` | 가속도 (g) |
| `{센서}_gx · gy · gz` | 각속도 (°/s) |
| `bno_mx · my · mz` | 자력계 → **모델 입력에 사용 안 함** |
| `label` | 정답 1~5 → 학습 · 평가에 **필수**, 추론에는 없어도 됨 |

- `#`로 시작하는 줄은 무시
- 빈 값 · 1~5 밖의 라벨 · 시간이 같거나 거꾸로 가는 행이 있으면 **에러**
- 현재 데이터는 `imu_logger_usb_v1` · `imu_logger_v2`로 수집 (실제 기록 시각 사용, 행 간격 40~60 ms)

### 현재 데이터

| 구분 | 피험자 | 파일 수 |
|---|---|---:|
| 학습 | subject000 · 001 · 002 · 003 | 15 · 25 · 15 · 15 = **70** |
| 테스트 | subject000 (REC0016~0030) · subject001 (REC0001~0015) | 15 · 15 = **30** |

### 데이터 설정 (`config.yaml`)

```yaml
data:
  train_subjects: [subject000, subject001, subject002, subject003]   # all 또는 목록
  test_subjects: [subject000, subject001]
  validation:
    enabled: true
    ratio: 0.2        # 학습 파일의 20%를 검증으로
    split_by: trial   # trial = 파일 단위 · subject = 피험자 단위
    manifest: null    # 이전 dataset_split.json 경로를 넣으면 같은 분할 재사용
```

**검증 분할 규칙**

- 학습 파일 중 `ratio`만큼을 seed로 **무작위** 선택 → 현재 70개 중 **14개**
- 한 파일은 학습 또는 검증 **한쪽에만** 들어감 (겹치는 윈도우가 양쪽에 섞이지 않게)
- 학습 · 검증 양쪽에 **5개 동작이 모두** 있어야 함 (없으면 다시 뽑기)
- 동작별 개수를 맞추지는 않음

---

## 🚀 실행 방법

프로젝트 폴더에서 실행

### 1️⃣ 학습

```bash
python train.py
```

- `config.yaml` 설정으로 학습
- 모델은 `outputs/checkpoints/<실행 ID>/`에 저장

```bash
python train.py --epochs 50                                   # 에폭만 바꾸기
python train.py --input raw                                   # 원본 XYZ로 학습
python train.py --resume outputs/checkpoints/<실행 ID>/last.pth --epochs 150   # 이어서 학습
```

### 2️⃣ 평가

```bash
python evaluate.py
```

- **설정이 같은 가장 최근 모델**을 자동으로 찾아서 `data/test` 전체를 평가
- 학습 때 `--input` · `--normalization`을 줬다면 평가에도 **똑같이** 줘야 함

```bash
python evaluate.py --checkpoint outputs/checkpoints/<실행 ID>/best.pth   # 모델 직접 지정
```

### 3️⃣ 추론 (라벨 없는 새 파일)

```bash
python inference.py --csv "data/new/REC0031.CSV"
```

- 파일 하나의 **동작별 분류 비율**과 **최종 동작**을 출력
- 결과 파일은 저장하지 않음

```text
[예측 비율] REC0012.CSV · 윈도우 76개 (해당 동작으로 분류한 윈도우 수 / 전체 윈도우 수)
  1 CW turn walk       0개    0.0%
  2 CCW turn walk      0개    0.0%
  3 Stairs up          0개    0.0%
  4 Stairs down       76개  100.0%
  5 Sit-to-stand       0개    0.0%

[최종 분류] 4 Stairs down (100.0%)
```

> 💡 **최종 동작 = 가장 많이 분류된 동작**\
> 개수가 같으면 확률 합이 큰 동작

### 명령줄 옵션

| 옵션 | train | evaluate | inference | 설명 |
|---|:---:|:---:|:---:|---|
| `--config` | ✅ | ✅ | ✅ | 설정 파일 (기본 `configs/config.yaml`) |
| `--input raw` | ✅ | ✅ | ✅ | 원본 XYZ 사용 · 정규화와 보정 끔 |
| `--input processed` | ✅ | ✅ | ✅ | config가 `raw_xyz`면 `gravity_based` + `zscore`로 변경 |
| `--normalization` | ✅ | ✅ | ✅ | `none` 또는 `zscore` |
| `--epochs` | ✅ | | | 에폭 수 |
| `--resume` | ✅ | | | `last.pth`에서 이어서 학습 |
| `--checkpoint` | | ✅ | ✅ | 사용할 모델 직접 지정 |
| `--csv` | | | ✅ | 추론할 CSV (**필수**) |

### 결과 저장 위치

실행 ID = `<features>__<normalization>__<실험 이름>__<모델>_<날짜_시각>`

```text
outputs/
├── checkpoints/<실행 ID>/
│   ├── best.pth                 # ⭐ 최적 모델
│   └── last.pth                 # 마지막 에폭 (학습 재개용)
├── logs/<실행 ID>/
│   ├── training.log             # 에폭별 출력
│   └── training_log.csv         # 에폭별 전체 점수
└── results/<실행 ID>/
    ├── config.yaml              # 실제 사용한 설정 (모델 자동 찾기에 사용)
    ├── dataset_split.json       # 학습/검증 파일 목록
    ├── feature_names.json       # 입력 채널 순서
    ├── normalization_stats.npz  # 정규화 평균 · 표준편차
    ├── train_counts.json        # 파일별 사용 · 제외 윈도우 수
    ├── validation_counts.json
    ├── training/                # 학습 곡선 그림
    └── evaluation/              # evaluate.py 결과 (다시 평가하면 덮어씀)
```

---

## 🔧 데이터 전처리

```text
CSV 검사 → ① 자이로 보정 → ② 20 Hz 격자 보간 → ③ 결측 처리 → ④ 중력 방향 추정
        → ⑤ 특징 계산 → ⑥ 정규화 → ⑦ 윈도우 생성
```

- ①~⑤ 결과는 `data/*/processed/`에 캐시로 저장 → 다음 실행부터 재사용
- 같은 전처리 코드(`SignalStream`)를 학습 · 평가 · 추론이 함께 사용

### ① 자이로 보정 (캘리브레이션)

자이로는 가만히 있어도 0이 아닌 값(**오프셋**)이 나옴 → 녹화 시작의 정지 구간으로 오프셋을 구해서 빼기

$$\mathbf{g}_{\text{보정}} = \mathbf{g} - \text{bias},\qquad \text{bias} = \text{앞 } 3\text{초 자이로 평균}$$

- 녹화마다 **한 번** 계산하는 고정값
- 센서마다 따로 계산하고, 아래 조건을 **모두** 만족할 때만 적용

| 정지 판정 조건 | 기준 |
|---|---|
| 가속도 크기가 1 g에 가까운지 | $\big\lvert \lVert\mathbf{a}\rVert - 1 \big\rvert < 0.1$ |
| 가속도가 흔들리지 않는지 | 축별 표준편차 < 0.025 g |
| 회전이 작은지 | $\lVert\mathbf{g}\rVert$ < 15 °/s |
| 자이로가 흔들리지 않는지 | 축별 표준편차 < 2 °/s |

> ⚠️ `bias_correction: true`이면 보정 성공 여부와 상관없이 **앞 `calibration_seconds`(3초)는 분류에 쓰지 않음**

> 📌 현재 학습 데이터 70개 중 **20개 파일**만 센서 3개 모두 보정 적용\
> 대부분 자이로 기준(표준편차 · 크기)을 넘어서 실패 → 실패한 센서는 보정 없이 원래 값 사용\
> 녹화 앞 정지 구간이 2초이므로 `calibration_seconds`는 2초 이하가 자연스러움

### ② 20 Hz 격자 보간

센서 행은 불규칙한 시각에 들어옴 (40~60 ms 간격) → **50 ms 간격의 고정 시각(격자점)**으로 맞추기

$$t_k = t_0 + k \times 50\text{ ms}$$

격자점 값은 앞뒤 원본 행으로 **선형 보간**

$$x(t) = x_a + (x_b - x_a)\,\frac{t - t_a}{t_b - t_a}$$

```text
원본 행:   3120 ── 3165 ── 3210 ── 3260
격자점:   3120    3170    3220    3270 ...
                   └ 3165와 3210 사이를 보간
```

- 격자점의 라벨 = **직전 원본 행**의 라벨

### ③ 결측 처리

**행 사이 간격**에 따라 세 가지로 처리

| 행 간격 | 처리 | 설정 |
|---|---|---|
| 100 ms 미만 | ✅ 보간 | |
| 100 ~ 500 ms | ⚠️ 그 사이 격자점을 **결측**으로 표시 → 정규화 후 **0** | `max_gap_ms: 100` |
| 500 ms 이상 | ✂️ **새 구간**으로 분리 → 윈도우가 경계를 넘지 않음 | `segment_gap_ms: 500` |

- 윈도우 안 결측 비율이 **80% 초과**면 그 윈도우 제외 (`max_missing_ratio: 0.8`)
- 현재 데이터는 행 간격이 40~60 ms라 **결측 격자점 0개**

### ④ 중력 방향 추정 (`gravity_method`)

센서를 차는 방향이 달라도 같은 기준으로 보기 위해 **센서마다 "위쪽" 방향**을 추정

- 가속도를 최근 1초 평균 내면 움직임은 상쇄되고 **중력만** 남음
- 매 격자점마다 **계속 다시 계산** (한 번 하는 보정과 다름)
- **과거 데이터만** 사용 → 실시간 추론에도 같은 방식 적용 가능

$$\mathbf{u} = \frac{\bar{\mathbf{a}}}{\lVert\bar{\mathbf{a}}\rVert},\qquad \bar{\mathbf{a}} = \text{최근 } T \text{초 가속도 평균}$$

$T$ = `gravity_seconds` (현재 1초)

| `gravity_method` | 평균 방식 | 기준 |
|---|---|---|
| `raw_moving_average` ⭐ | 최근 1초 원본 행의 단순 평균 | 원본 시각 |
| `raw_exponential` | 지수 평균 $\alpha = 1 - e^{-2\Delta t / T}$ (최근 값일수록 비중 큼) | 원본 시각 |
| `moving_average` | 최근 20개 격자점 평균 | 격자 (이전 모델 호환용) |
| `exponential` | 지수 평균 $\alpha = 2/(N+1)$ | 격자 (이전 모델 호환용) |

- `features`가 `gravity_based` · `combined`일 때만 사용

### ⑤ 특징 계산 (`features`)

가속도 $\mathbf{a}$와 각속도 $\mathbf{g}$를 각각 중력 방향 $\mathbf{u}$ 기준으로 3개 값으로 바꾸기

$$\underbrace{\lVert\mathbf{v}\rVert}_{\text{magnitude}},\qquad \underbrace{\mathbf{v}\cdot\mathbf{u}}_{\text{vertical}},\qquad \underbrace{\lVert\mathbf{v} - (\mathbf{v}\cdot\mathbf{u})\,\mathbf{u}\rVert}_{\text{horizontal}}$$

- 센서를 돌려 차도 값이 거의 같음 → **착용 방향에 강함**
- 각속도 vertical은 **부호가 남음** → 시계(−) / 반시계(+) 회전 구분 가능

| `features` | 센서당 | 3개 센서 | 채널 예 |
|---|---:|---:|---|
| `raw_xyz` | 6 | 18 | `bno_ax` … (격자 없이 원본 행 그대로) |
| `xyz` | 6 | 18 | `bno_ax` … (20 Hz 격자) |
| `magnitude` | 2 | 6 | `bno_acc_magnitude`, `bno_gyro_magnitude` |
| `gravity_based` ⭐ | 6 | **18** | `bno_acc_magnitude`, `bno_acc_vertical`, `bno_acc_horizontal`, `bno_gyro_…` |
| `combined` | 12 | 36 | `xyz` + `gravity_based` |

채널 순서 = **센서(bno → i1 → i2) → 가속도 → 자이로**

### ⑥ 정규화 (`normalization`)

$$z = \frac{x - \mu_c}{\sigma_c}$$

- $\mu_c, \sigma_c$ = 채널별 평균 · 표준편차
- **학습 파일**의 유효 격자점으로만 계산 (검증 · 테스트 정보 사용 안 함)
- 평가 · 추론에는 체크포인트에 저장된 학습 통계를 그대로 사용
- 결측 격자점은 정규화 후 **0**

### ⑦ 윈도우 생성

모델 입력 1개 = **5초 윈도우**

| 항목 | 계산 | 값 |
|---|---|---|
| 윈도우 길이 | `duration` × `sampling_rate` = 5 × 20 | **100 격자점** |
| 이동 간격 | `stride` × `sampling_rate` = 0.1 × 20 | **2 격자점** (0.1초마다 판정) |
| 겹침 | (100 − 2) / 100 | 98% |
| 정답 | `label_method: last` | 윈도우 **마지막** 격자점의 라벨 |

```text
구간:  |=================================== 격자점 L개 ===================================|
윈도우1 [──────── 100 ────────]
윈도우2   [──────── 100 ────────]        ← 2칸(0.1초)씩 이동
윈도우3     [──────── 100 ────────]
```

$$N_{\text{window}} = \left\lfloor \frac{L - 100}{2} \right\rfloor + 1$$

- 첫 판정 시각 ≈ 녹화 시작 + **3초**(보정 구간) + **5초**(윈도우) = **약 8초**
- 한 구간이 100 격자점(5초)보다 짧으면 윈도우를 만들지 않음

### 🖼️ 전처리 과정 그림

`subject002/TRN0015.CSV` (계단 오르기) · `bno` 센서

![전처리 과정](docs/images/preprocessing.png)

| 줄 | 내용 |
|---|---|
| 1 | 원본 가속도 XYZ (0초부터) |
| 2 | 20 Hz 격자로 보간한 값 (보정 구간 3초 이후부터) |
| 3 | 추정한 위쪽 방향 $\mathbf{u}$ → 걷는 중에도 거의 일정 |
| 4 | 가속도 특징 (크기 · 수직 · 수평) |
| 5 | 정규화 전(before) · 후(after) |
| 6 | 결측(0 = 없음)과 윈도우 위치 |

> 💡 `config.yaml`의 `output.preview_file`에 학습 파일 경로를 넣으면 학습할 때 이 그림이 `results/<실행 ID>/training/preprocessing.png`로 저장

### ⚙️ 전처리 설정 (`config.yaml`)

```yaml
preprocessing:
  sensors: [bno, i1, i2]
  features: gravity_based
  channels: all
  sampling_rate: 20
  max_gap_ms: 100
  segment_gap_ms: 500
  max_missing_ratio: 0.8
  use_mask: false
  bias_correction: true
  calibration_seconds: 3.0
  gravity_method: raw_moving_average
  gravity_seconds: 1.0
  normalization: zscore
  duration: 5.0
  stride: 0.1
  label_method: last
  reuse_cache: true
```

| 설정 | 현재 값 | 결정하는 것 |
|---|---|---|
| `sensors` | `[bno, i1, i2]` | 사용할 센서 (`all` 가능) |
| `features` | `gravity_based` | 입력 특징 종류 (⑤ 표) |
| `channels` | `all` | 특징 중 일부만 쓰기 (예: `[bno_acc_vertical, i1_gyro_vertical]`) |
| `sampling_rate` | `20` | 격자 주파수 (Hz) → 50 ms 간격 |
| `max_gap_ms` | `100` | 이 간격 이상이면 결측 |
| `segment_gap_ms` | `500` | 이 간격 이상이면 구간 분리 |
| `max_missing_ratio` | `0.8` | 윈도우 결측 비율이 이 값을 **넘으면** 제외 |
| `use_mask` | `false` | `true`면 결측 여부를 채널 1개로 추가 |
| `bias_correction` | `true` | 자이로 보정 사용 여부 |
| `calibration_seconds` | `3.0` | 보정에 쓰는 앞부분 길이 (초) |
| `gravity_method` | `raw_moving_average` | 중력 방향 평균 방식 (④ 표) |
| `gravity_seconds` | `1.0` | 중력 방향을 구할 때 보는 과거 길이 (초) |
| `normalization` | `zscore` | `zscore` 또는 `none` |
| `duration` | `5.0` | 윈도우 길이 (초) |
| `stride` | `0.1` | 판정 간격 (초) |
| `label_method` | `last` | 윈도우 정답: `last` 마지막 · `majority` 다수결 · `pure` 라벨 섞이면 제외 |
| `reuse_cache` | `true` | 전처리 캐시 재사용 |

> 📌 현재 파일마다 라벨이 1개뿐이라 `label_method`는 결과에 영향 없음

---

## 🧠 학습

### 모델 구조 (`cnn_1d`)

입력 `(B, 100, 18)` = 윈도우 B개 × 100 시점 × 18 채널

| 단계 | 출력 크기 | 처리 |
|---|---|---|
| 축 바꾸기 | `(B, 18, 100)` | 시간축을 따라 합성곱하도록 |
| 블록 1 | `(B, 32, 50)` | Conv1d(k=5) → BatchNorm → ReLU → MaxPool(2) |
| 블록 2 | `(B, 64, 25)` | 〃 |
| 블록 3 | `(B, 128, 12)` | 〃 |
| 전역 평균 풀링 | `(B, 128)` | 시간축 평균 → 윈도우당 128개 값 |
| Dropout → Linear | `(B, 5)` | 5개 동작 점수 (로짓) |

**파라미터 55,397개**

```text
Conv 18→32   2,912  |  Conv 32→64   10,304  |  Conv 64→128   41,088
BatchNorm      448  |  Linear 128→5    645
```

**특징**

- 🔍 **합성곱**: 연속된 5 시점을 함께 봄 → 걸음 · 회전 같은 짧은 파형 패턴 학습
- 📉 **풀링**: 블록마다 시간을 절반으로 → 뒤로 갈수록 더 긴 구간의 패턴
- ⚖️ **BatchNorm**: 블록마다 값 범위를 맞춤 → 학습이 빠르고 안정적
- 🌐 **전역 평균 풀링**: 패턴이 윈도우의 어디에 있든 같은 결과
- 🪶 **작은 모델**: 5만 개 수준 → 데이터가 적어도 과적합이 덜하고 빠름

### 하이퍼파라미터 (`config.yaml`)

```yaml
model:
  name: cnn_1d
  params:
    hidden_channels: [32, 64, 128]
    kernel_size: 5
    dropout: 0.2

training:
  epochs: 100
  batch_size: 64
  learning_rate: 0.001
  weight_decay: 0.0001
  optimizer: AdamW
  loss: cross_entropy
  class_weight: true
  monitor: val_loss
  scheduler: true
  scheduler_patience: 5
  scheduler_factor: 0.5
  early_stopping: true
  patience: 15
  resume_path: null
```

| 설정 | 현재 값 | 의미 |
|---|---|---|
| `hidden_channels` | `[32, 64, 128]` | 블록별 필터 수 (= 블록 수 3) |
| `kernel_size` | `5` | 한 번에 보는 시점 수 (홀수) |
| `dropout` | `0.2` | 학습 중 특징 20%를 무작위로 끔 |
| `epochs` | `100` | 최대 에폭 |
| `batch_size` | `64` | 한 번에 학습하는 윈도우 수 |
| `learning_rate` | `0.001` | 학습률 |
| `weight_decay` | `0.0001` | 가중치 감쇠 (과적합 방지) |
| `optimizer` | `AdamW` | `Adam` 또는 `AdamW` |
| `loss` | `cross_entropy` | `label_smoothing`이면 정답 1 → 0.92, 나머지 0 → 0.02 |
| `class_weight` | `true` | 적은 동작에 큰 가중치 (아래 식) |
| `monitor` | `val_loss` | ⭐ 최적 모델 기준 (`val_macro_f1` · `val_accuracy` · `last`) |
| `scheduler` | `true` | 기준 점수가 정체되면 학습률 낮추기 |
| `scheduler_patience` | `5` | 5에폭 넘게 개선이 없으면 |
| `scheduler_factor` | `0.5` | 학습률 × 0.5 |
| `early_stopping` | `true` | 개선이 없으면 조기 종료 |
| `patience` | `15` | 15에폭 연속 개선 없으면 종료 |

**클래스 가중치**: 윈도우가 적은 동작을 틀리면 손실을 더 크게

$$w_c = \frac{N}{5 \cdot n_c},\qquad \mathcal{L} = \frac{\sum_i w_{y_i}\,\big(-\log p_{i,y_i}\big)}{\sum_i w_{y_i}}$$

| 동작 | 학습 윈도우 $n_c$ | 가중치 $w_c$ |
|---|---:|---:|
| CW turn walk | 717 | 1.70 |
| CCW turn walk | 820 | 1.48 |
| Stairs up | 600 | 2.03 |
| Stairs down | 521 | 2.33 |
| Sit-to-stand | 3,418 | **0.36** |

> 💡 Sit-to-stand는 녹화가 길어서(약 40초) 윈도우가 많음 → 가중치로 균형 조정

> 📌 `monitor: val_loss`를 쓰는 이유\
> 검증 정확도 · Macro F1이 1에폭부터 계속 1.0이라 모델끼리 구분이 안 됨 → 손실로 비교

### 학습 결과

**seed 42 · CUDA · 70개 파일 → 학습 56 / 검증 14**

```text
[1/3] 학습용 CSV를 읽고 학습·검증 데이터를 나눕니다.
  총 70개 파일 · 분리 단위: 녹화 파일
  학습 파일 56개 (subject000 11개, subject001 20개, subject002 13개, subject003 12개)
  검증 파일 14개 (subject000 4개, subject001 5개, subject002 2개, subject003 3개)

[2/3] 윈도우 생성 · 입력 gravity_based__zscore · 판정 간격 0.1초
  5초 분량을 채운 연속 구간에서 윈도우를 만듭니다
  100ms 이상 기록이 빈 간격 내부 등의 시점은 결측으로 표시합니다
  제외 기준: 한 윈도우에서 결측 시점이 80%를 초과하면 제외합니다
  학습 윈도우: 후보 6076개 → 사용 6076개, 제외 0개. 100개 시점을 확보하지 못해 후보를 만들지 못한 기록 구간 1개
  검증 윈도우: 후보 1568개 → 사용 1568개, 제외 0개
  동작별 윈도우 수 (학습 / 검증)
    CW turn walk      717 / 269
    CCW turn walk     820 / 152
    Stairs up         600 / 93
    Stairs down       521 / 123
    Sit-to-stand     3418 / 931

[3/3] cnn_1d 학습 · 장치 cuda · 최대 100에폭
  입력: 윈도우당 100시점 × 18채널 → 출력: 동작 5종
  파라미터: 전체 55,397개, 학습 대상 55,397개
  최적 모델 기준: 검증 손실 (낮을수록 좋음)
에폭  1/100 | 학습 손실 0.1387 | 검증 손실 0.0069 | 검증 정확도 100.0% | 검증 Macro F1 1.0000 | ★ 최적 모델 저장
에폭  2/100 | 학습 손실 0.0092 | 검증 손실 0.0027 | 검증 정확도 100.0% | 검증 Macro F1 1.0000 | ★ 최적 모델 저장
에폭  3/100 | 학습 손실 0.0042 | 검증 손실 0.0015 | 검증 정확도 100.0% | 검증 Macro F1 1.0000 | ★ 최적 모델 저장
...
에폭 98/100 | 학습 손실 9.62e-07 | 검증 손실 8.60e-07 | 검증 정확도 100.0% | 검증 Macro F1 1.0000 | ★ 최적 모델 저장
에폭 99/100 | 학습 손실 1.28e-06 | 검증 손실 1.36e-06 | 검증 정확도 100.0% | 검증 Macro F1 1.0000
에폭 100/100 | 학습 손실 9.08e-07 | 검증 손실 8.89e-07 | 검증 정확도 100.0% | 검증 Macro F1 1.0000
최적 모델: 98에폭 · 검증 손실 8.60e-07
모델 저장 폴더: outputs\checkpoints\gravity_based__zscore__gait_classification__cnn_1d_20261208_061549
에폭별 점수: outputs\logs\gravity_based__zscore__gait_classification__cnn_1d_20261208_061549\training_log.csv
정확도 그래프: outputs\results\gravity_based__zscore__gait_classification__cnn_1d_20261208_061549\training\accuracy_curve.png
파일별 사용·제외 내역: outputs\results\gravity_based__zscore__gait_classification__cnn_1d_20261208_061549
```

<p align="center">
  <img src="docs/images/loss_curve.png" width="48%" alt="손실 곡선">
  <img src="docs/images/accuracy_curve.png" width="48%" alt="정확도 곡선">
</p>

| 관찰 | 내용 |
|---|---|
| 🏁 1에폭 | 학습 정확도 97.5% · 검증 **100%** (학습에서 계단 오르기 ↔ 내려가기 17개, 회전 방향 6개 혼동) |
| ✅ 2에폭부터 | 학습 · 검증 모두 **100%** |
| 📉 손실 | 0.14 → **약 1e-6**까지 계속 감소 |
| 🏆 최적 모델 | **98에폭** (검증 손실 8.60e-07) |
| 🔁 학습률 | 0.001 **유지** (검증 손실이 5에폭 안에 계속 최저치 갱신 → 감소 안 함) |
| ⏹️ 조기 종료 | 없음 (100에폭 모두 진행) |
| ⏱️ 학습 시간 | 약 **25초** (GPU, 에폭당 약 0.25초) |

---

## 📊 평가

### 평가 조건 (`evaluation.protocol`)

평가 전에 test 파일이 조건에 맞는지 **검사만** 함 (데이터를 고르거나 비율을 맞추지 않음)

| `protocol` | 확인하는 질문 | 검사 |
|---|---|---|
| `independent_files` ⭐ | 학습에 안 쓴 녹화인가 | 학습/검증과 **같은 녹화**(센서 값 동일)가 있으면 에러 |
| `cross_subject` | 처음 보는 사람에게도 되는가 | test 피험자가 학습/검증에 **있으면** 에러 |

### 지표

| 지표 | 식 | 의미 |
|---|---|---|
| 정확도 | 맞힌 윈도우 / 전체 | 많은 동작(Sit-to-stand 60%)의 영향이 큼 |
| 정밀도 (precision) | $\dfrac{TP}{TP + FP}$ | 그 동작이라고 한 것 중 맞은 비율 |
| 재현율 (recall) | $\dfrac{TP}{TP + FN}$ | 그 동작 중 찾아낸 비율 |
| F1 | $\dfrac{2PR}{P + R}$ | 정밀도와 재현율의 조화 평균 |
| ⭐ Macro F1 | 5개 F1의 단순 평균 | 동작마다 **같은 비중** |
| ⭐ 균형 정확도 | 5개 재현율의 단순 평균 | 동작 수가 같았다면의 정확도 |

> 💡 test 윈도우가 불균형하므로 **Macro F1 · 균형 정확도**를 기준으로 보기

### 저장 파일 (`results/<실행 ID>/evaluation/`)

| 파일 | 내용 |
|---|---|
| `metrics.csv` | 전체 점수 |
| `class_metrics.csv` | 동작별 정밀도 · 재현율 · F1 |
| `subject_metrics.csv` · `trial_metrics.csv` | 피험자별 · 파일별 점수 |
| `file_prediction_percentages.csv` | 파일별 5개 동작 예측 비율 |
| `predictions.csv` | 윈도우별 예측 · 확률 |
| `confusion_matrix.png` · `normalized_confusion_matrix.png` | 혼동 행렬 |
| `timelines/` | 파일별 시간에 따른 정답 · 예측 · 확률 그림 |
| `config.yaml` | 평가에 사용한 설정 |

### 평가 결과

**test 30개 파일 · 윈도우 3,420개 · 98에폭 최적 모델**

```text
[전체 테스트 성능] CSV 30개 · 윈도우 3420개
  정확도 100.00% (3420/3420) · 균형 정확도 100.00%
  Macro F1 1.0000 · Weighted F1 1.0000

[동작별 성능]
 label    class_name  support  precision  recall    f1
     1  CW turn walk      401      1.000   1.000 1.000
     2 CCW turn walk      355      1.000   1.000 1.000
     3     Stairs up      310      1.000   1.000 1.000
     4   Stairs down      297      1.000   1.000 1.000
     5  Sit-to-stand     2057      1.000   1.000 1.000

[파일별 예측 비율] 해당 동작으로 분류한 윈도우 수 / 파일의 평가 윈도우 수
  1 = CW turn walk · 2 = CCW turn walk · 3 = Stairs up · 4 = Stairs down · 5 = Sit-to-stand
  피험자 subject001
파일        | 정답 동작     | 윈도우 |  1(%) |  2(%) |  3(%) |  4(%) |  5(%)
------------+---------------+--------+-------+-------+-------+-------+------
REC0001.CSV | Sit-to-stand  |    406 |   0.0 |   0.0 |   0.0 |   0.0 | 100.0
REC0004.CSV | CW turn walk  |     78 | 100.0 |   0.0 |   0.0 |   0.0 |   0.0
REC0007.CSV | CCW turn walk |     69 |   0.0 | 100.0 |   0.0 |   0.0 |   0.0
REC0010.CSV | Stairs down   |     46 |   0.0 |   0.0 |   0.0 | 100.0 |   0.0
REC0011.CSV | Stairs up     |     51 |   0.0 |   0.0 | 100.0 |   0.0 |   0.0
... (파일 일부만 표시 · 30개 파일 모두 정답 동작 100%)

[피험자별 성능]
   subject  windows  accuracy  macro_f1
subject000     1491     1.000     1.000
subject001     1929     1.000     1.000
```

<p align="center">
  <img src="docs/images/confusion_matrix.png" width="52%" alt="혼동 행렬">
  <img src="docs/images/timeline_REC0012.png" width="44%" alt="REC0012 시간별 예측">
</p>

- 왼쪽: 혼동 행렬 → 대각선 밖이 **모두 0** (틀린 윈도우 없음)
- 오른쪽: `REC0012` (계단 내려가기) → 처음부터 끝까지 정답 유지, 확률도 거의 1

### ⚠️ 결과 해석 시 주의

- test 피험자(subject000 · 001)가 **학습에도 포함** → 같은 사람의 **다른 녹화**로 평가한 결과
- 처음 보는 사람에 대한 성능은 아직 **확인 안 됨** → 새 피험자 데이터 + `cross_subject`로 확인 필요
- 점수가 모두 1.0이라 이 test로는 설정 간 우열 비교가 어려움
- test CSV 라벨은 **수집 순서 기록**에 따라 파일 단위로 부여

---

## ➕ 새 모델 추가

1. `models/`에 모델 파일 작성 (입력 `(B, T, C)` → 출력 `(B, 5)`)

```python
# models/gru.py
from torch import nn


class GaitGRU(nn.Module):
    def __init__(self, input_channels, window_size, num_classes, hidden_size):
        super().__init__()
        self.encoder = nn.GRU(input_channels, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, num_classes)

    def forward(self, waveform):
        _, hidden = self.encoder(waveform)
        return self.head(hidden[-1])
```

2. `models/__init__.py`에 등록

```python
from .gru import GaitGRU

MODELS = {"cnn_1d": GaitCNN, "gru": GaitGRU}
```

3. `config.yaml`에서 선택 후 학습

```yaml
model:
  name: gru
  params:
    hidden_size: 32
```

> 💡 같은 seed라도 GPU · 라이브러리 버전에 따라 점수가 조금 다를 수 있음
