# 웨어러블 IMU 보행 분류

몸에 착용한 IMU 3개의 가속도와 각속도로 다섯 가지 동작을 분류

센서 녹화 → CSV 파일 분리 → 입력 특징 선택 → 정규화 선택 → 윈도우 생성 → 1D CNN 학습 → 별도 녹화로 평가

## 원본 데이터로 학습 · 평가

프로젝트 폴더에서 실행

```bash
conda activate wearable_team
python train.py --input raw
python evaluate.py --input raw
```

이미 학습했다면 마지막 줄만 실행\
평가 화면에서 전체 정확도 · 동작별 점수 · CSV별 5개 예측 비율 확인

## 정규화 선택

학습과 평가 명령 뒤에 **같은 옵션**을 붙이기

| 입력 | 옵션 | 결과 폴더 이름 시작 |
|---|---|---|
| 원본 XYZ 그대로 | `--input raw` | `raw_xyz__none` |
| 원본 XYZ에 정규화 | `--input raw --normalization zscore` | `raw_xyz__zscore` |
| 중력 특징 그대로 | `--normalization none` | `gravity_based__none` |
| 중력 특징에 정규화 | `--normalization zscore` | `gravity_based__zscore` |

기본 설정은 중력 특징과 zscore\
평가는 같은 실험·입력 설정으로 저장한 최신 모델을 선택

## 프로젝트 구조와 코드 역할

```text
wearable_teamproject/
├── data/
│   ├── train/
│   │   ├── raw/                 # 피험자별 학습용 CSV → 학습과 검증으로 분리
│   │   └── processed/           # 학습용 CSV에서 만든 파일별 특징 캐시
│   └── test/
│       ├── raw/                 # 피험자별 테스트 CSV
│       └── processed/           # 테스트용 CSV에서 만든 파일별 특징 캐시
├── configs/
│   └── config.yaml              # 피험자 · 센서 · 윈도우 · 모델 · 학습 설정
├── models/
│   ├── __init__.py              # 모델 이름을 클래스로 연결하고 모델 생성
│   └── cnn_1d.py                # 시간축 합성곱과 다섯 동작 분류기
├── utils/
│   ├── metrics.py               # 정확도 · 클래스별 지표 · 혼동 행렬 계산
│   ├── visualization.py         # 전처리 미리보기 · 학습 곡선 · 예측 그래프
│   └── seed.py                  # 모델 초기화와 배치 셔플에 쓰는 난수 설정
├── HW/
│   ├── imu_logger_v1.ino        # 동작 라벨과 센서값을 SD 카드에 녹화
│   ├── imu_recorder_v1.ino      # PC 없이 라벨 없는 센서 녹화
│   └── imu_label_gui_v2.py      # 수집 중 PC에서 선택한 동작 번호를 장치로 전송
├── tests/
│   └── test_pipeline.py         # 전처리 · 윈도우 · 학습 재개 · 평가 · 추론 검증
├── outputs/
│   ├── checkpoints/             # 실험별 최적 모델과 마지막 모델
│   ├── logs/                    # 에폭별 학습 및 검증 기록
│   └── results/                 # 파일 분할 · 평가 점수 · 예측 CSV · 그래프
├── preprocessing.py             # CSV 검증 · 센서 특징 계산 · 캐시 저장
├── dataset.py                   # 파일 분리 · 정규화 통계 · 윈도우와 배치 생성
├── experiment.py                # 공통 실행 옵션 · 설정 검증 · 체크포인트 선택과 복원
├── train.py                     # 학습과 검증을 반복하고 모델 저장
├── evaluate.py                  # 라벨이 있는 테스트 CSV로 성능 평가
├── inference.py                 # 새 CSV 또는 순서대로 도착하는 센서 행으로 추론
├── requirements.txt             # 학습 및 평가에 사용하는 패키지 버전
├── .gitignore                   # 원본 CSV · 캐시 · 학습 결과의 Git 제외 규칙
├── README.md                    # 실행 방법과 데이터 처리 과정
└── TASK.md                      # 전체 개발 요구사항
```

처음 내려받으면 원본 CSV를 `data/train/raw/subject번호/`와 `data/test/raw/subject번호/`에 배치

`processed/`와 `outputs/`의 실험 폴더는 실행할 때 자동 생성

## 1단계 · 센서 CSV 읽기

CSV 하나는 녹화 한 번이고 한 행은 `time_ms` 시각에 기록한 센서값

| 열 | 역할 |
|---|---|
| `time_ms` | 밀리초 단위 시각으로 행의 순서와 기록 간격 확인 |
| `bno` · `i1` · `i2` | 센서마다 가속도 XYZ와 각속도 XYZ를 읽어 총 18채널 구성 |
| `bno_mx` · `bno_my` · `bno_mz` | CSV에 함께 기록된 자력계 값으로 현재 모델 입력에서 제외 |
| `label` | 각 시점의 정답 동작으로 학습·평가에 사용 |

예를 들어 `bno_ax`는 첫 센서의 X축 가속도이며 단위는 g\
`bno_gx`는 같은 축의 각속도이며 단위는 °/s

`#`로 시작하는 장치 설명을 건너뛰고 필수 열과 라벨을 확인\
값이 비었거나 시각이 중복·역순이면 해당 파일에서 오류를 표시

| 원본 라벨 | 동작 | 테스트 녹화 번호 |
|---:|---|---|
| 1 | 시계 방향 회전 보행 | REC0004 ~ REC0006 |
| 2 | 반시계 방향 회전 보행 | REC0007 ~ REC0009 |
| 3 | 계단 오르기 | REC0011 · REC0013 · REC0015 |
| 4 | 계단 내려가기 | REC0010 · REC0012 · REC0014 |
| 5 | 앉았다 일어나기 | REC0001 ~ REC0003 |

학습은 라벨 1~5를 클래스 인덱스 0~4로 변환\
평가 표에는 다시 원본 번호와 동작 이름을 표시

## 2단계 · 녹화 파일을 학습 · 검증 · 테스트로 분리

현재 설정은 `data/train`의 세 피험자 중 `subject000`과 `subject002`를 선택\
먼저 녹화 파일을 나눠서 같은 녹화의 겹치는 윈도우가 학습과 검증 양쪽에 들어가는 일을 방지

| 용도 | 이번 실험의 피험자와 녹화 수 | 윈도우 | 사용 시점 |
|---|---|---:|---|
| 학습 | subject000 15개 + subject002 9개 | 670 | 정규화 통계 계산과 모델 가중치 학습 |
| 검증 | subject002 6개 | 158 | 매 에폭 성능 비교와 최적 모델 선택 |
| 테스트 | subject001 15개 | 453 | 학습 후 최종 모델 평가 |

현재 분리는 파일 단위이므로 subject002는 학습과 검증 모두에 등장\
테스트의 subject001은 이번 학습과 검증에서 제외된 피험자

수집 기록상 subject000의 학습 자료는 세션 A이고 subject002의 학습용 자료와 subject001의 테스트 자료는 기기를 다시 착용한 세션 B\
이 테스트 점수에는 피험자 차이와 착용 조건이 함께 반영되므로 재착용만의 영향을 따로 측정하려면 같은 사람의 세션별 비교가 필요

## 3단계 · 모델이 볼 신호 선택

### 원본 XYZ를 사용할 때

`--input raw`는 각 센서의 `ax, ay, az, gx, gy, gz`를 기록된 순서와 단위로 읽음\
중간 행을 보간하거나 축을 회전하지 않고 판정 시각까지 들어온 최근 60행을 선택

실제 기록 간격이 불규칙하므로 60행이 차지하는 시간도 윈도우마다 달라짐\
센서가 돌아가면 같은 움직임도 다른 축에 나타날 수 있지만 각 축의 부호와 변화는 그대로 보존

### 중력 기준 특징을 사용할 때

기본 설정인 `gravity_based`는 착용 방향이 달라져도 비교할 수 있도록 센서별로 수직 기준을 추정

| 순서 | 기본 동작 | 예시 또는 이유 |
|---|---|---|
| 시간 맞추기 | 파일 시작부터 50 ms 간격의 20 Hz 격자 생성 | 인접한 실측 간격이 100 ms 미만이면 축별로 선형 보간하고 라벨은 직전 값을 유지 |
| 기록 공백 처리 | 100 ms 이상 공백 내부의 격자점은 결측 처리 | 500 ms 이상이면 새 구간을 시작해서 공백 양쪽 데이터를 한 윈도우에 섞지 않음 |
| 수직 방향 추정 | 각 센서의 최근 1초 실측 가속도 벡터를 평균내고 길이를 1로 맞춤 | 격자 사이 실측도 포함하며 결측 격자 하나를 만나도 직전 1초의 기록을 유지 |
| 특징 계산 | 가속도와 각속도를 각각 전체 크기 · 수직 성분 · 수평 성분 크기로 변환 | 센서당 6개 × 센서 3개 = 18채널 |

벡터를 `v`, 추정한 수직 단위벡터를 `u`라고 하면 수직 성분은 두 벡터의 내적\
수평 성분 크기는 `v`에서 수직 방향 벡터를 뺀 나머지의 길이

수직 각속도는 회전 방향에 따라 부호가 바뀌고 수평 성분에는 크기만 남음\
이 변환은 가속도를 수직 방향으로 투영하므로 정지 상태에서도 수직 가속도에는 중력이 포함\
빠르게 움직이는 동안에는 평균 가속도의 방향과 실제 수직 방향 사이에 오차가 생길 수 있음

| 설정의 `features` | 센서 3개 기준 채널 수 | 한 시점의 입력 |
|---|---:|---|
| `raw_xyz` | 18 | 원래 시각의 실측 축 값 |
| `xyz` | 18 | 20 Hz 격자에 맞춘 축 값 |
| `magnitude` | 6 | 센서마다 가속도 크기와 각속도 크기 |
| `gravity_based` | 18 | 가속도와 각속도의 크기 · 수직 · 수평 성분 |
| `combined` | 36 | 격자 XYZ와 중력 기준 특징을 함께 사용 |

위 채널 수는 `channels: all` · `use_mask: false` 기준\
자이로 영점 보정은 기본 꺼짐이며 보정 옵션을 켜면 시작 정지 구간을 확인해 센서별 각속도 오프셋을 추정\
파일별로 시각 · 특징 · 결측 표시 · 구간 · 라벨을 정규화 전 상태의 NPZ에 저장

## 4단계 · 정규화하고 윈도우 만들기

**정규화는 이미 선택한 각 채널의 값 범위를 바꾸는 단계**\
`none`은 값을 유지하고 `zscore`는 채널별로 `(값 − 학습 평균) / 학습 표준편차`를 계산

평균과 표준편차는 윈도우를 자르기 전 **학습 파일의 유효 시점**으로 한 번 계산\
겹치는 윈도우에 같은 시점이 여러 번 들어가도 통계에서는 한 번만 집계\
검증 · 테스트 · 새 파일 추론에는 체크포인트에 저장한 학습 통계를 재사용

모델 입력 한 개를 **윈도우**라고 부름\
기본 설정은 한 번에 60시점을 보고 500 ms마다 동작을 판정

| 예시 · 계단 내려가기 `REC0010.CSV` | 첫 판정에 들어간 데이터 |
|---|---|
| 공통 판정 시각 | 녹화 시작 후 2,950 ms |
| 원본 XYZ | 287 ~ 2,842 ms에 기록된 실제 60행 · 다음 행은 2,999 ms라 두 번째 판정부터 사용 가능 |
| 중력 특징 | 0 ~ 2,950 ms의 50 ms 격자 60개 · 실측 80 ms와 247 ms 사이의 100 · 150 · 200 ms 격자점은 결측 |
| 정답 | 기본 `last` 방식으로 윈도우 마지막 라벨 4 사용 |

**윈도우 사용과 제외 기준**

- 연속 구간 전체가 60시점보다 짧으면 후보를 만들 수 없는 구간으로 집계
- 원본 모드에서 판정 시각까지 실측 60행이 모이지 않았으면 해당 판정을 건너뜀
- 격자 모드는 결측 시점을 모델 입력에서 0으로 채우고 결측 비율이 80%를 **초과**하면 윈도우 제외 → 60점 중 48개 결측은 사용 · 49개 결측은 제외
- `use_mask: true`는 결측 여부를 별도 채널로 추가 · `pure`는 라벨이 섞인 윈도우를 제외 · `majority`는 가장 자주 등장한 라벨을 선택

## 5단계 · 1D CNN이 동작을 분류하는 과정

입력 `(B, 60, 18)`에서 `B`는 한 번에 처리할 윈도우 수 · 60은 시간 순서 · 18은 시점당 센서 특징 수\
윈도우 안의 시점 순서를 유지하므로 모델은 여러 축에서 연달아 나타나는 파형의 변화를 학습할 수 있음

| 단계 | 출력 크기 | 처리 내용 |
|---|---|---|
| 입력 축 전환 | `(B, 18, 60)` | PyTorch 합성곱이 시간축을 따라 이동하도록 시간과 채널 축 교환 |
| 합성곱 블록 1 | `(B, 32, 30)` | 18채널의 이웃한 5시점을 함께 보고 필터 32개의 반응 계산 후 풀링 |
| 합성곱 블록 2 | `(B, 64, 15)` | 앞 단계의 반응을 조합해 더 긴 구간의 패턴을 추출 |
| 합성곱 블록 3 | `(B, 128, 7)` | 필터 128개로 패턴을 조합하고 시간 위치를 7개로 축소 |
| 전역 평균 풀링 | `(B, 128)` | 필터마다 7개 위치의 반응을 평균내어 윈도우당 값 하나로 요약 |
| Dropout → Linear | `(B, 5)` | 학습 중 특징의 30%를 확률적으로 끄고 다섯 동작의 점수 계산 |

각 블록은 **Conv1d → BatchNorm1d → ReLU → MaxPool1d** 순서\
합성곱은 양쪽에 2칸씩 패딩해 길이를 유지하고 MaxPool은 이웃한 두 시점에서 큰 반응을 선택\
BatchNorm은 블록 안의 필터 출력을 조정하므로 입력 데이터의 `--normalization none` 설정에서도 작동

기본 18채널 모델의 학습 파라미터는 **55,397개**\
학습 시에는 다섯 점수인 로짓을 손실 함수에 전달하고 예측 시에는 softmax로 확률을 계산해 가장 큰 동작을 선택

## 6단계 · 학습하고 최적 모델 선택

| `train.py` 실행 순서 | 화면에서 확인할 내용 |
|---|---|
| 파일 분리와 윈도우 생성 | 피험자별 파일 수 · 동작별 윈도우 수 · 제외 사유 |
| 학습 | 윈도우 순서를 섞어 최대 64개씩 입력 → 교차 엔트로피 손실 계산 → AdamW로 가중치 갱신 |
| 검증 | 매 에폭마다 검증 158개 윈도우를 예측해 손실 · 정확도 · Macro F1 기록 |
| 모델 저장 | 검증 Macro F1이 가장 높아진 에폭을 `best.pth`에 저장하고 매 에폭 마지막 상태를 `last.pth`에 저장 |

`tqdm` 막대는 현재 에폭의 배치 진행률을 표시\
기본 학습률은 `0.001`이고 검증 점수가 정체되면 학습률을 절반으로 낮춤\
최대 100에폭 중 15에폭 연속으로 최적 점수가 개선되지 않으면 조기 종료

## 7단계 · 테스트 결과 읽기

`python evaluate.py --input raw`는 원본 무정규화 체크포인트와 저장된 통계를 불러와 테스트 녹화를 윈도우 단위로 예측\
예측할 때는 센서값을 입력하고 예측이 끝나면 CSV의 `label`과 대조

- **정확도**는 전체 테스트 윈도우 중 맞힌 비율
- **Macro F1**은 각 동작의 정밀도와 재현율로 F1을 계산한 뒤 다섯 값을 같은 비중으로 평균한 점수
- **파일별 예측 비율**은 그 파일에서 각 동작으로 판정된 윈도우 수를 전체 유효 윈도우 수로 나눈 값

예를 들어 원본 무정규화 모델은 `REC0010.CSV`의 15개 윈도우 중 14개를 계단 내려가기, 1개를 반시계 방향 보행으로 예측\
파일별 표의 `4(%)`는 93.3%, `2(%)`는 6.7%이며 각 윈도우의 개별 확률은 `predictions.csv`에서 확인

## 실행 결과 예시

subject001 테스트 15개 파일 · 동일한 453개 판정 시각 · seed 42\
체크포인트는 검증 Macro F1 기준으로 선택

| 입력 | 정규화 | 맞힌 윈도우 | 정확도 | Macro F1 |
|---|---|---:|---:|---:|
| 원본 XYZ | 끔 | 414 / 453 | 91.39% | 0.8600 |
| 원본 XYZ | 켬 | 158 / 453 | 34.88% | 0.3660 |
| 중력 특징 | 끔 | 401 / 453 | 88.52% | 0.8237 |
| 중력 특징 | 켬 | 377 / 453 | 83.22% | 0.7113 |

원본 무정규화 모델은 계단 오르기 52개 중 27개 · 내려가기 47개 중 40개 정답\
테스트 피험자 한 명에서 얻은 결과

| 확인할 내용 | 저장 위치 |
|---|---|
| 학습된 모델 | `outputs/checkpoints/<실험>/best.pth` |
| 에폭별 기록 | `outputs/logs/<실험>/training_log.csv` |
| 학습 그래프 | `outputs/results/<실험>/training/` |
| 전체 점수 | `outputs/results/<실험>/evaluation/test_*/metrics.csv` |
| CSV별 5개 예측 비율 | 같은 평가 폴더의 `file_prediction_percentages.csv` |
| 계단 오르기와 내려가기를 혼동한 횟수 | 같은 평가 폴더의 `confusion_matrix.png`에서 세로축 정답 · 가로축 예측 확인 |
| 특정 시각의 정답 · 예측 · 동작별 확률 | 같은 평가 폴더의 `predictions.csv`에서 파일명과 `end_ms`로 확인 |
| 사용한 파일 · 정규화 통계 · 채널 순서 | `outputs/results/<실험>/`의 `dataset_split.json` · `normalization_stats.npz` · `feature_names.json` |

**라벨 없는 새 녹화**는 학습 때의 입력 옵션으로 `python inference.py --input raw --csv "새로운_기록.csv"` 실행\
윈도우별 판정 시각 · 동작 · 다섯 확률을 `outputs/results/<실험>/inference_*/predictions.csv`에 저장\
센서 행이 실시간으로 도착할 때는 `WindowBuffer.push`가 같은 규칙으로 윈도우를 생성

<details>
<summary>설치 · 설정 · 학습 재개</summary>

```bash
conda activate wearable_team
python -m pip install -r requirements.txt
```

새 환경은 `conda create -n wearable_team python=3.10`으로 생성\
CPU 전용 PyTorch는 `python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu`로 먼저 설치

CUDA 12.8은 같은 주소의 마지막 경로를 `cu128`로 지정

설정 파일은 `configs/config.yaml`\
피험자는 `data.train_subjects` · `data.test_subjects`에서 선택\
센서는 `preprocessing.sensors` · 축은 `channels`에서 선택\
격자 특징은 `xyz` · `magnitude` · `gravity_based` · `combined` 지원\
파일별 정규화 전 특징은 `data/{train,test}/processed`에 NPZ로 저장

같은 분할 재사용은 `data.validation.manifest`에 이전 `dataset_split.json` 경로 지정\
특정 체크포인트를 사용할 때는 `<실험>`을 실제 폴더 이름으로 교체

```bash
python train.py --input raw --resume "outputs/checkpoints/<실험>/last.pth" --epochs 120
python evaluate.py --input raw --checkpoint "outputs/checkpoints/<실험>/best.pth"
python -m unittest discover -s tests -v
```

GPU와 라이브러리 버전에 따라 같은 seed에서도 점수 차이 가능

</details>

<details>
<summary>새 모델 추가 예시</summary>

예시 모델을 `models/gru.py`에 작성

```python
from torch import nn


class GaitGRU(nn.Module):
    def __init__(self, input_channels, window_size, num_classes, hidden_size):
        super().__init__()
        self.encoder = nn.GRU(input_channels, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, num_classes)

    def forward(self, waveform):
        # 마지막 시점의 은닉 상태로 동작을 분류
        _, hidden = self.encoder(waveform)
        return self.head(hidden[-1])
```

`models/__init__.py`에서 클래스 등록

```python
from .gru import GaitGRU

MODELS["gru"] = GaitGRU
```

`configs/config.yaml`의 모델 설정을 변경한 뒤 `python train.py --input raw` 실행

```yaml
model:
  name: gru
  params:
    hidden_size: 32
```

</details>
