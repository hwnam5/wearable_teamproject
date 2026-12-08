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

## 📖 문서 구성

| 파트 | 섹션 | 언제 보면 되나 |
|---|---|---|
| 🛠️ **Part 1 · 사용 방법** | 📁 프로젝트 구조 · ⚙️ 환경 설정 · 📂 데이터 준비 · 🚀 실행 방법 | 설치하고 **돌려보고 싶을 때** |
| 🔬 **Part 2 · 동작 원리** | 🔧 데이터 전처리 · 🧠 학습 · 📊 평가 · ➕ 새 모델 추가 | 내부 처리와 **결과를 이해하고 싶을 때** |

> 📌 📂 데이터 준비 = CSV를 **어디에 넣는지** (Part 1)\
> 🔧 데이터 전처리 = 넣은 CSV를 **어떻게 바꾸는지** (Part 2)

---

# 🛠️ Part 1 · 사용 방법

> 설치 → 데이터 넣기 → 학습 · 평가 · 추론 실행\
> 명령어만 필요하면 **Part 1까지만** 보면 됨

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
│   ├── imu_logger_v2.ino    # 라벨과 센서값 녹화 (아두이노)
│   ├── imu_recorder_v2.ino  # 라벨 없이 센서값만 녹화
│   └── imu_label_gui_v3.py  # 수집 중 PC에서 동작 번호 전송
├── docs/images/             # README 그림
├── outputs/                 # 학습 결과 (자동 생성 · Git에는 비교용 4개 실행만)
│   ├── checkpoints/<실행 ID>/   # 학습된 모델 (best.pth · last.pth)
│   ├── logs/<실행 ID>/          # 에폭별 학습 기록
│   └── results/<실행 ID>/       # 설정 · 정규화 값 · 학습 곡선 · 평가 결과
├── reference/               # 참고 논문 PDF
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

> ✅ **Part 1 끝** · 여기까지가 실행 방법

---

# 🔬 Part 2 · 동작 원리

> 여기부터는 명령어를 실행하면 **안에서 일어나는 일** 설명\
> 전처리 → 학습 → 평가 순서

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
- 현재 학습 데이터는 빈 칸이 없고 행 간격도 대부분 40~60 ms → **결측 처리가 거의 쓰이지 않음**

| 실제로 처리된 경우 | 파일 | 결과 |
|---|---|---|
| 122 ms 간격 1곳 | `subject000/TRN0001` (깨진 행 1개를 지운 자리) | 결측 격자점 **3개** (전체 22,214개 중 0.01%) |
| 625 ms 간격 1곳 | `subject001/TRN0015` | 구간 2개로 분리 |

> 📌 빈 칸(NaN)은 결측 처리 대상이 아니라 **에러** → 여기서 말하는 결측은 **기록 시간 간격이 벌어진 곳**

#### ⚠️ 결측 처리 예시 · `subject000/TRN0001` (앉았다 일어나기)

깨진 행 1개(22,752 ms)를 지운 자리 → 22,682 → 22,804 ms로 **122 ms 간격**\
100 ms 이상 · 500 ms 미만이라 구간은 이어 두고 그 사이 격자점만 결측으로 표시

```text
원본 행(ms)  22634    22682 ────────── 122 ms ────────── 22804    22861
격자점(ms)        22649      22699      22749      22799      22849
처리              보간       결측       결측       결측       보간
```

| 격자점 (ms) | 앞뒤 원본 행 (ms) | 행 간격 | 처리 |
|---|---|---|---|
| 22,649 | 22,634 · 22,682 | 48 ms | ✅ 선형 보간 |
| 22,699 · 22,749 · 22,799 | 22,682 · 22,804 | **122 ms** | ⚠️ 결측 → 값 **0** |
| 22,849 | 22,804 · 22,861 | 57 ms | ✅ 선형 보간 |

**윈도우에 미치는 영향**

- 결측 격자점 3개를 포함하는 윈도우 **51개** (끝 시각 22,699 ~ 27,699 ms)
- 윈도우 하나의 결측 비율은 최대 3 / 100 = **3%** → 80% 이하라 **모두 사용**
- 파일 전체 274개 윈도우 중 **제외 0개** · 구간도 그대로 1개

#### ✂️ 구간 분리 예시 · `subject001/TRN0015` (계단 오르기)

기록이 10,529 ms → 11,154 ms로 **625 ms 동안 끊김** → 500 ms 이상이라 구간 2개로 분리

```text
시간(ms)  3166 ──────────────────── 10516  [625 ms 끊김]  11154 ──────── 12904
          |←────── 구간 1 · 7.4초 ──────→|               |← 구간 2 · 1.8초 →|
윈도우     [──── 5초 ────]                                 5초가 안 됨
             [──── 5초 ────]  ... 25개                     → 윈도우 0개
```

| | 격자점 | 윈도우 |
|---|---|---|
| 구간 1 | 148개 (7.4초) | $\lfloor(148-100)/2\rfloor+1 =$ **25개** |
| 끊긴 625 ms | **만들지 않음** | |
| 구간 2 | 36개 (1.8초) | 100개(5초)가 안 돼서 **0개** |

- 끊긴 뒤 첫 행(11,154 ms)부터 **격자를 새로 시작**하고 중력 방향 기록도 **초기화**
- 윈도우는 한 구간 안에서만 만듦 → 끊긴 뒤 5초가 다시 쌓여야 첫 윈도우가 나옴
- 학습 출력의 "후보를 만들지 못한 기록 구간 1개"가 바로 이 구간 2

### ④ 중력 방향 추정 (`gravity_method`)

센서마다 **"위쪽" 방향** $\mathbf{u}$를 추정

**💡 왜 필요한가**

| 문제 | $\mathbf{u}$로 해결 |
|---|---|
| 센서를 차는 방향이 사람 · 녹화마다 다름 → 같은 동작도 x · y · z 값이 달라짐 | $\mathbf{u}$ 기준으로 다시 재면 착용 방향과 상관없이 **같은 값** |
| 계단 · 앉았다 일어나기는 **위아래 움직임**이 핵심 | 가속도를 **위아래 / 수평**으로 나눠서 봄 |
| 회전 방향(CW / CCW)은 **수직축을 도는 방향** | 각속도 수직 성분의 **부호**로 구분 (반시계 + / 시계 −) |
| 걷거나 앉으면서 센서 기울기가 계속 바뀜 | 한 번만 보정하지 않고 **매 격자점마다 다시 추정** |

> 📌 효과 → 같은 18채널 · 같은 모델에서 센서 축 기준(`xyz`) **99.7%** → 중력 기준(`gravity_based`) **100%** (🔬 입력 특징별 비교)

**🧭 추정 방법**

- 가속도를 최근 1초 평균 내면 움직임은 상쇄되고 **중력만** 남음
- **과거 데이터만** 사용 → 실시간 추론에도 같은 방식 적용 가능

$$\mathbf{u} = \frac{\bar{\mathbf{a}}}{\lVert\bar{\mathbf{a}}\rVert},\qquad \bar{\mathbf{a}} = \text{최근 } T \text{초 가속도 평균}$$

$T$ = `gravity_seconds` (현재 1초)

| `gravity_method` | 평균 방식 | 기준 |
|---|---|---|
| `raw_moving_average` ⭐ | 최근 1초 원본 행의 단순 평균 | 원본 시각 |
| `raw_exponential` | 지수 평균 $\alpha = 1 - e^{-2\Delta t / T}$ (최근 값일수록 비중 큼) | 원본 시각 |
| `moving_average` | 최근 20개 격자점 평균 | 격자 (이전 모델 호환용) |
| `exponential` | 지수 평균 $\alpha = 2/(N+1)$ | 격자 (이전 모델 호환용) |

- $\mathbf{u}$는 vertical · horizontal 특징에만 쓰임 (⑤ 표의 ✅)
- 평가 · 추론 때 `gravity_method`가 학습 때와 다르면 **에러** → 같은 가중치라도 입력값이 달라지기 때문

### ⑤ 특징 계산 (`features`)

| `features` | 센서당 | 3개 센서 | 채널 예 |
|---|---:|---:|---|
| `raw_xyz` | 6 | 18 | `bno_ax` … (격자 없이 원본 행 그대로) |
| `xyz` | 6 | 18 | `bno_ax` … (20 Hz 격자) |
| `magnitude` | 2 | 6 | `bno_acc_magnitude`, `bno_gyro_magnitude` |
| `gravity_based` | 6 | 18 | `bno_acc_magnitude`, `bno_acc_vertical`, `bno_acc_horizontal`, `bno_gyro_…` |
| `combined` ⭐ | 12 | **36** | `xyz` + `gravity_based` |

채널 순서 = **센서(bno → i1 → i2) → 가속도 → 자이로**

#### 📋 `combined` 특징 12개 (센서 하나 기준)

| # | 특징 | 뜻 | 단위 | $\mathbf{u}$ 사용 |
|---|---|---|---|:---:|
| 1~3 | `ax` · `ay` · `az` | 센서 축 기준 가속도 (중력 포함 · 원본 그대로) | g | ❌ |
| 4 | `acc_magnitude` | 가속도 전체 크기 | g | ❌ |
| 5 | `acc_vertical` | 위아래 방향 가속도 · 정지 중 **1** | g | ✅ |
| 6 | `acc_horizontal` | 수평 방향 가속도 크기 | g | ✅ |
| 7~9 | `gx` · `gy` · `gz` | 센서 축 기준 각속도 (bias 보정 후) | dps | ❌ |
| 10 | `gyro_magnitude` | 전체 회전 속도 | dps | ❌ |
| 11 | `gyro_vertical` | 몸을 트는 회전 · **반시계 + / 시계 −** | dps | ✅ |
| 12 | `gyro_horizontal` | 기울이거나 흔드는 회전 크기 | dps | ✅ |

→ `bno` · `i1` · `i2`가 같은 순서로 반복 → 총 **36개**

| | xyz 6개 | 중력 기준 6개 |
|---|---|---|
| 기준 | 센서 몸체의 축 | 실제 위쪽 방향 $\mathbf{u}$ |
| 착용 방향을 바꾸면 | 값이 바뀜 | 거의 그대로 ✅ |
| 고유 정보 | **자세** (센서 기울기) · 수평면 안 방향 (앞 / 옆) | **회전 방향** (CW / CCW) · 위아래 / 수평 분리 |

> 📌 `acc_vertical`은 서 있든 앉아 있든 정지 중이면 약 1 → 자세 정보는 xyz가 보완

#### 🧮 중력 방향 u를 특징에 적용하는 방법

같은 시점의 $\mathbf{u}$를 가속도 $\mathbf{a}$ · 각속도 $\mathbf{g}$에 각각 적용 ($\mathbf{v} = \mathbf{a}$ 또는 $\mathbf{g}$)

$$\underbrace{\lVert\mathbf{v}\rVert}_{\text{magnitude}},\qquad \underbrace{\mathbf{v}\cdot\mathbf{u}}_{\text{vertical}},\qquad \underbrace{\lVert\mathbf{v} - (\mathbf{v}\cdot\mathbf{u})\,\mathbf{u}\rVert}_{\text{horizontal}}$$

```text
           ↑ u (위쪽, 길이 1)
           │
  vertical ├──────● a
  = a·u    │     ╱
           │    ╱
           │   ╱ θ
           │  ╱
           │ ╱
           ●──────┤
           horizontal = 남은 옆 방향 길이
```

- 내적 = 축끼리 곱해서 더하기 → $\mathbf{a}\cdot\mathbf{u} = a_x u_x + a_y u_y + a_z u_z = \lVert\mathbf{a}\rVert\cos\theta$
- vertical = $\mathbf{a}$를 위아래 축에 내린 **그림자 길이** (**부호 유지** · 위 + / 아래 −)
- horizontal = $\mathbf{a}$에서 위아래 부분을 빼고 남은 길이 → $\lVert\mathbf{a}\rVert^2 = \text{vertical}^2 + \text{horizontal}^2$
- 정지 중엔 $\mathbf{a} = \mathbf{u}$ → vertical **1** · horizontal **0**
- 움직이면 vertical = 1 + 위로 가속하는 정도 → 밀어 올릴 때 1보다 큼 · 떨어지는 순간 1보다 작음
- 센서를 돌려 차도 값이 거의 같음 → **착용 방향에 강함**
- 각속도에 적용하면 vertical = **수직축 중심 회전 속도** (몸을 트는 회전)

#### 📌 예시 · `subject002/TRN0008` (CW 회전 보행) · `bno` · 11.32초

$\mathbf{u}$ = (−0.977, 0.092, −0.193) → 센서 −x축이 거의 위쪽 (x축이 아래를 향하게 착용)

| | 원본 벡터 | magnitude | vertical | horizontal |
|---|---|---:|---:|---:|
| 가속도 (g) | (−0.913, 0.058, −0.294) | 0.961 | **0.954** | 0.116 |
| 각속도 (dps) | (56.04, 3.71, 3.68) | 56.3 | **−55.1** | 11.4 |

각속도 vertical 계산

$$(56.04)(-0.977) + (3.71)(0.092) + (3.68)(-0.193) = -55.1$$

- `gx`는 **+56**인데 `gyro_vertical`은 **−55** → 센서가 뒤집혀 있어 축 부호가 실제 회전 방향과 반대
- $\mathbf{u}$를 곱하면 **"시계 방향으로 초당 55° 회전 중"**이라는 실제 의미가 나옴
- 센서를 반대로 차도 `gx` = −56 · $u_x$ = +0.977 → vertical은 똑같이 **−55**
- 가속도는 vertical 0.954 · horizontal 0.116 → 대부분 위아래 방향
- 이 파일 전체 `gyro_vertical` 평균 −25.4 · 76%의 시점이 음수

#### 📊 동작별 특징 차이 (학습 70개 파일 · `bno`)

| | CW | CCW | 오르기 | 내려가기 | 앉았다 일어나기 |
|---|---:|---:|---:|---:|---:|
| `gyro_vertical` 평균 | **−26** | **+28** | −0.3 | 0.8 | 0.4 |
| `gyro_vertical` 흔들림 | 28 | 27 | 20 | 23 | **8** |
| `gyro_horizontal` 평균 | 25 | 27 | 30 | **44** | **41** |
| `acc_magnitude` 평균 | 1.03 | 1.03 | 1.02 | 1.04 | 1.01 |
| `acc_magnitude` 흔들림 | 0.17 | 0.19 | 0.27 | **0.42** | 0.23 |

흔들림 = 파일 안 표준편차를 동작별로 평균한 값

- 🔄 회전 방향 → `gyro_vertical` **부호**로 구분 (나머지 동작은 거의 0)
- 🪜 가속도 평균은 모두 약 1 g (중력) → 차이는 **흔들림** (내려가기 충격이 가장 큼)
- 🪑 앉았다 일어나기 → 트는 회전은 거의 없고 (8) 기울이는 회전이 큼 (41)
- 모델은 평균 하나가 아니라 5초 동안의 **파형 모양**을 보고 판단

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

`subject002/TRN0015.CSV` (계단 오르기) · `bno` 센서 하나가 전처리 단계를 거치며 바뀌는 모습

가로축 = 녹화 시작 후 시간 (ms)

![전처리 과정](docs/images/preprocessing.png)

#### 1️⃣ Raw XYZ (g) · 원본 가속도

- 파랑 = x · 주황 = y · 초록 = z
- **0~4초** 거의 평평 → 녹화 시작 정지 구간
- 정지 중 x ≈ −1 g → 중력이 센서 x축에 걸림 (x축이 세로가 되게 착용)
- **4초 이후** 계단 오르기 시작 → 발을 디딜 때마다 x가 −2 g까지 출렁임

#### 2️⃣ Resampled XYZ · 20 Hz 격자 보간

- 모양은 1번과 같고 값만 50 ms 간격 격자점에 맞춘 것
- **3.1초부터 시작** → 앞 3초는 자이로 보정 구간이라 분류에 쓰지 않음

#### 3️⃣ Up XYZ · 추정한 위쪽 방향 $\mathbf{u}$

- 최근 1초 가속도 평균의 방향
- x ≈ −1로 **걷는 중에도 거의 일정** → 걸음마다 생기는 출렁임은 1초 평균에서 상쇄
- 4.5~5.5초의 작은 변화 → 걷기 시작하며 몸(센서)이 조금 기울어진 것

#### 4️⃣ Acc features · 중력 기준 가속도 특징

- 파랑 = 크기 $\lVert\mathbf{a}\rVert$ · 주황 = 수직 $\mathbf{a}\cdot\mathbf{u}$ · 초록 = 수평
- 정지 중 크기 = 수직 = **1 g** (중력) · 수평 ≈ 0
- 걷는 중 **약 0.5초마다 봉우리** → 한 걸음에 하나
- 파랑과 주황이 거의 겹침 → 계단 오르기 가속도는 **대부분 수직 방향** (수평은 0.6 g 이하)
- 1번에서 3축에 흩어져 있던 값이 **착용 방향과 상관없는 값**으로 정리됨

#### 5️⃣ before / after · 정규화 전후

- 첫 번째 입력 채널 `bno_ax` (1번의 파랑 x축)를 zscore로 바꾼 결과
- 이 채널의 학습 평균 **−0.9596** · 표준편차 **0.2286**

$$z = \frac{x - (-0.9596)}{0.2286}\quad\Rightarrow\quad -1.0\text{ g} \to -0.18,\qquad -2.0\text{ g} \to -4.55$$

- 정지 중 −1 g → **0 근처** · 발을 디딜 때 −2 g → **−4.5 근처**로 크게 벌어짐
- 모양은 그대로 두고 **값의 범위만** 평균 0 · 표준편차 1 기준으로 변환
- 채널마다 단위와 크기가 달라도 모델이 비슷한 범위로 받도록 하기 위함

#### 6️⃣ Missing / windows · 결측과 윈도우

- 가로선이 계속 **0** → 결측 격자점 없음 (행 간격 40~60 ms)
- 파란 음영 = **윈도우가 차지하는 구간**
- 5초 윈도우가 0.1초씩 이동하며 겹침 → 가운데는 최대 50개가 겹쳐 진하고 양 끝은 연함
- 첫 윈도우 = 3.15~8.1초 → **첫 판정은 약 8초**

#### 💡 그림에서 읽을 수 있는 것

- **보정 구간 3초**는 버리고 3.1초부터 사용
- **중력 방향 추정이 안정적** → 걷는 중에도 수직 · 수평이 잘 분리됨
- 3.1~4초는 실제로는 **서 있는 구간**이지만 파일 라벨이 계단 오르기라서 그대로 계단 오르기로 학습됨 → 앞쪽 몇 개 윈도우에 정지 구간이 섞임
- 그림은 `bno` 센서 하나의 일부 채널만 표시 → 센서 3개 × (xyz 6 + 중력 기준 6) = 실제 입력 **36채널** (`combined`)

> 💡 `config.yaml`의 `output.preview_file`에 학습 파일 경로를 넣으면 학습할 때 이 그림이 `results/<실행 ID>/training/preprocessing.png`로 저장

### ⚙️ 전처리 설정 (`config.yaml`)

```yaml
preprocessing:
  sensors: [bno, i1, i2]
  features: combined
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
| `features` | `combined` | 입력 특징 종류 (⑤ 표) |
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

입력 `(B, 100, 36)` = 윈도우 B개 × 100 시점 × 36 채널 (`combined`)

| 단계 | 출력 크기 | 처리 |
|---|---|---|
| 축 바꾸기 | `(B, 36, 100)` | 시간축을 따라 합성곱하도록 |
| 블록 1 | `(B, 32, 50)` | Conv1d(k=5) → BatchNorm → ReLU → MaxPool(2) |
| 블록 2 | `(B, 64, 25)` | 〃 |
| 블록 3 | `(B, 128, 12)` | 〃 |
| 전역 평균 풀링 | `(B, 128)` | 시간축 평균 → 윈도우당 128개 값 |
| Dropout → Linear | `(B, 5)` | 5개 동작 점수 (로짓) |

**파라미터 58,277개**

```text
Conv 36→32   5,792  |  Conv 32→64   10,304  |  Conv 64→128   41,088
BatchNorm      448  |  Linear 128→5    645
```

**특징**

- 🔍 **합성곱**: 연속된 5 시점을 함께 봄 → 걸음 · 회전 같은 짧은 파형 패턴 학습
- 📉 **풀링**: 블록마다 시간을 절반으로 → 뒤로 갈수록 더 긴 구간의 패턴
- ⚖️ **BatchNorm**: 블록마다 값 범위를 맞춤 → 학습이 빠르고 안정적
- 🌐 **전역 평균 풀링**: 패턴이 윈도우의 어디에 있든 같은 결과
- 🪶 **작은 모델**: 약 6만 개 → 데이터가 적어도 과적합이 덜하고 빠름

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

[2/3] 윈도우 생성 · 입력 combined__zscore · 판정 간격 0.1초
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
  입력: 윈도우당 100시점 × 36채널 → 출력: 동작 5종
  파라미터: 전체 58,277개, 학습 대상 58,277개
  최적 모델 기준: 검증 손실 (낮을수록 좋음)
에폭  1/100 | 학습 손실 0.1324 | 검증 손실 0.0082 | 검증 정확도 100.0% | 검증 Macro F1 1.0000 | ★ 최적 모델 저장
에폭  2/100 | 학습 손실 0.0089 | 검증 손실 0.0028 | 검증 정확도 100.0% | 검증 Macro F1 1.0000 | ★ 최적 모델 저장
에폭  3/100 | 학습 손실 0.0040 | 검증 손실 0.0014 | 검증 정확도 100.0% | 검증 Macro F1 1.0000 | ★ 최적 모델 저장
...
에폭 97/100 | 학습 손실 1.15e-06 | 검증 손실 6.39e-07 | 검증 정확도 100.0% | 검증 Macro F1 1.0000 | ★ 최적 모델 저장
에폭 98/100 | 학습 손실 1.13e-06 | 검증 손실 6.99e-07 | 검증 정확도 100.0% | 검증 Macro F1 1.0000
에폭 99/100 | 학습 손실 8.66e-07 | 검증 손실 7.19e-07 | 검증 정확도 100.0% | 검증 Macro F1 1.0000
에폭 100/100 | 학습 손실 8.89e-07 | 검증 손실 6.47e-07 | 검증 정확도 100.0% | 검증 Macro F1 1.0000
최적 모델: 97에폭 · 검증 손실 6.39e-07
모델 저장 폴더: outputs\checkpoints\combined__zscore__gait_classification__cnn_1d_20261208_075332
에폭별 점수: outputs\logs\combined__zscore__gait_classification__cnn_1d_20261208_075332\training_log.csv
정확도 그래프: outputs\results\combined__zscore__gait_classification__cnn_1d_20261208_075332\training\accuracy_curve.png
파일별 사용·제외 내역: outputs\results\combined__zscore__gait_classification__cnn_1d_20261208_075332
```

<p align="center">
  <img src="docs/images/loss_curve.png" width="48%" alt="손실 곡선">
  <img src="docs/images/accuracy_curve.png" width="48%" alt="정확도 곡선">
</p>

| 관찰 | 내용 |
|---|---|
| 🏁 1에폭 | 학습 정확도 97.2% · 검증 **100%** (학습에서 회전 방향 14개, 계단 오르기 ↔ 내려가기 11개 혼동) |
| ✅ 2에폭부터 | 학습 · 검증 모두 **100%** |
| 📉 손실 | 0.13 → **약 1e-6**까지 계속 감소 |
| 🏆 최적 모델 | **97에폭** (검증 손실 6.39e-07) |
| 🔁 학습률 | 0.001 **유지** (최저치 갱신 없이 지나간 에폭이 최대 4개 → 5에폭 기준에 안 걸림) |
| ⏹️ 조기 종료 | 없음 (100에폭 모두 진행) |
| ⏱️ 학습 시간 | 약 **26초** (GPU, 에폭당 약 0.26초) |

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

**test 30개 파일 · 윈도우 3,420개 · 97에폭 최적 모델 (`combined`)**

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
- 오른쪽: `REC0012` (계단 내려가기) → 처음부터 끝까지 **정답 유지**
  - 약 14초까지 확률 거의 1
  - 끝으로 갈수록 계단 내려가기 확률이 **0.56**까지 떨어지고 앉았다 일어나기(5번)가 **0.33**까지 오름
  - 이 0.56이 test 3,420개 윈도우 중 **가장 낮은 확률** → 틀리지는 않았지만 가장 헷갈린 구간

### 🔬 입력 특징별 비교 (`features`)

`features`만 바꿔 학습 · 평가 (seed 42 · 같은 학습 / 검증 / test 파일)

| | `raw_xyz` | `xyz` | `gravity_based` | `combined` ⭐ |
|---|---:|---:|---:|---:|
| 입력 | 원본 행 18채널 | 20 Hz 격자 18채널 | 20 Hz 격자 18채널 | 20 Hz 격자 36채널 |
| 보정 구간 3초 | ❌ (`raw_xyz`는 사용 불가) | ✅ | ✅ | ✅ |
| 파라미터 | 55,397 | 55,397 | 55,397 | 58,277 |
| 1에폭 학습 정확도 | 96.4% | 97.5% | 97.5% | 97.2% |
| 학습 100% 도달 | 11에폭 | 2에폭 | 2에폭 | 2에폭 |
| 최적 모델 (검증 손실) | 23에폭 · 2.05e-03 | 99에폭 · 6.98e-07 | 98에폭 · 8.60e-07 | 97에폭 · 6.39e-07 |
| 진행 | **38에폭 조기 종료** · 학습률 2번 감소 | 100에폭 | 100에폭 | 100에폭 |
| test 윈도우 | 4,345 | 3,420 | 3,420 | 3,420 |
| **test 정확도** | **89.2%** | **99.7%** | **100%** | **100%** |
| 균형 정확도 · Macro F1 | 81.9% · 0.859 | 99.3% · 0.996 | 100% · 1.000 | 100% · 1.000 |
| 정답 확률 평균 / 최저 | 0.884 / **0.000** | 0.996 / **0.005** | 1.000 / **0.964** | 0.999 / **0.555** |
| 정답 확률 0.9 미만 윈도우 | 767개 | 19개 | 0개 | 7개 |
| 파일 단위 오분류 | **3 / 30** | 0 | 0 | 0 |

**❌ `raw_xyz`가 틀린 방식**

- 틀린 윈도우 469개 중 **450개를 앉았다 일어나기로 예측**
- 계단 내려가기 재현율 **38.8%** · 파일 단위로 틀린 3개(`REC0012` · `0014` · `0029`)도 **모두 계단 내려가기**
- 틀린 윈도우의 약 64%가 각 파일의 **처음 3초 윈도우**에 몰림 → 보정 구간을 버리지 않아 시작 정지 구간이 많이 섞인 탓으로 추정
- 회전 방향(1 ↔ 2) · 계단 방향(3 ↔ 4) 혼동은 **0개**

**🔍 `xyz`가 틀린 방식**

- 틀린 윈도우 **11개** 모두 앉았다 일어나기로 예측
- `REC0012` (계단 내려가기) 마지막 10개 윈도우 (14.7 ~ 15.6초) + `REC0019` (CW) 1개 (14.6초) → 모두 **파일 끝부분**
- 파일 단위 다수결로는 30개 모두 정답

**⚖️ 중력 기준 특징의 효과**

- `xyz` vs `gravity_based` → 채널 수 · 파라미터 · 격자 · 보정이 모두 같고 **기준 축만 다름** → 가장 공정한 비교
  - 센서 축 기준 99.7% (11개 틀림) → 중력 기준 **100%**
- `gravity_based` vs `combined` → 둘 다 100% · 확신도는 `gravity_based`가 높음
- 같은 `REC0012` 끝부분 정답 확률 → `xyz` **0.005** · `combined` **0.555** · `gravity_based` **0.964**
- 현재 test에서는 `gravity_based`가 가장 안정적 · xyz를 더해도 나아지지 않음
- 검증 손실은 `raw_xyz` 외 셋 다 0에 가까워 비교 의미 없음

> ⚠️ `raw_xyz`는 특징 외에도 격자 · 보정 구간 · bias 보정이 함께 달라짐 → 차이를 특징 하나 탓으로 볼 수 없음\
> 설정마다 seed 1개 · 1번 실행 결과

### ⚠️ 결과 해석 시 주의

- test 피험자(subject000 · 001)가 **학습에도 포함** → 같은 사람의 **다른 녹화**로 평가한 결과
- 처음 보는 사람에 대한 성능은 아직 **확인 안 됨** → 새 피험자 데이터 + `cross_subject`로 확인 필요
- `gravity_based` · `combined` 모두 점수가 1.0 → 이 test로는 정확도 우열 비교가 어렵고 확신도로만 차이 확인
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

---

## Reference

Jun-geun Park, Ami Patel, Dorothy Curtis, Seth Teller, Jonathan Ledlie (2012)\
*Online Pose Classification and Walking Speed Estimation using Handheld Devices*\
UbiComp 2012, 113–122쪽 · [DOI](https://doi.org/10.1145/2370216.2370235)

식 (4)~(8)은 3축 가속도의 평균 벡터로 수직 방향을 추정하고 가속도를 수직·수평 성분으로 분해하는 과정을 설명함 · [논문 PDF 3쪽](https://people.csail.mit.edu/teller/misc/ubicomp2012.pdf#page=3)
