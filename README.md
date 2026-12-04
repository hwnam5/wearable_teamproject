# 웨어러블 IMU 보행 분류

센서 3개의 가속도와 각속도로 회전 보행 · 계단 · 앉았다 일어나기를 분류

## 원본 데이터로 학습 · 평가

프로젝트 폴더에서 실행

```bash
conda activate wearable_team
python train.py --input raw
python evaluate.py --input raw
```

이미 학습했다면 마지막 줄만 실행  
평가 화면에서 전체 정확도 · 동작별 점수 · CSV별 5개 예측 비율 확인

## 정규화 선택

학습과 평가 명령 뒤에 **같은 옵션**을 붙이기

| 입력 | 옵션 | 결과 폴더 이름 시작 |
|---|---|---|
| 원본 XYZ 그대로 | `--input raw` | `raw_xyz__none` |
| 원본 XYZ에 정규화 | `--input raw --normalization zscore` | `raw_xyz__zscore` |
| 중력 특징 그대로 | `--normalization none` | `gravity_based__none` |
| 중력 특징에 정규화 | `--normalization zscore` | `gravity_based__zscore` |

기본 설정은 중력 특징과 zscore  
평가는 같은 실험·입력 설정으로 저장한 최신 모델을 선택

## 데이터 · 전처리 · 모델

- 학습 원본은 `data/train/raw/subject000`과 `subject002` · 테스트는 `data/test/raw/subject001`
- 학습용 녹화 30개를 파일 단위로 학습 24개 · 검증 6개로 분리
- **원본 XYZ**는 매 판정 시각까지 도착한 실측 60행을 입력 → 보간과 중력 변환 생략 · 실제 시간 길이는 기록 간격에 따라 달라짐
- **중력 특징**은 20 Hz로 보간 → 최근 1초의 실측 가속도로 수직 방향 추정 → 크기 · 수직 · 수평 성분 → 3초 윈도우
- 두 방식 모두 반초 간격으로 판정 · 500 ms 이상 공백에서 새 구간 시작
- **zscore**는 채널마다 학습 데이터의 평균과 표준편차를 저장해 검증과 테스트에도 적용
- **1D CNN**은 `(배치, 60, 18)` → 합성곱 블록 3개 → 평균 풀링 → `(배치, 5)`
- 라벨 순서는 ① 시계 방향 ② 반시계 방향 ③ 계단 오르기 ④ 계단 내려가기 ⑤ 앉았다 일어나기

## 실행 결과 예시

subject001 테스트 15개 파일 · 동일한 453개 판정 시각 · seed 42  
체크포인트는 검증 Macro F1 기준으로 선택

| 입력 | 정규화 | 맞힌 윈도우 | 정확도 | Macro F1 |
|---|---|---:|---:|---:|
| 원본 XYZ | 끔 | 414 / 453 | 91.39% | 0.8600 |
| 원본 XYZ | 켬 | 158 / 453 | 34.88% | 0.3660 |
| 중력 특징 | 끔 | 401 / 453 | 88.52% | 0.8237 |
| 중력 특징 | 켬 | 377 / 453 | 83.22% | 0.7113 |

원본 무정규화 모델은 계단 오르기 52개 중 27개 · 내려가기 47개 중 40개 정답  
테스트 피험자 한 명에서 얻은 결과

| 확인할 내용 | 저장 위치 |
|---|---|
| 학습된 모델 | `outputs/checkpoints/<실험>/best.pth` |
| 에폭별 기록 | `outputs/logs/<실험>/training_log.csv` |
| 학습 그래프 | `outputs/results/<실험>/training/` |
| 전체 점수 | `outputs/results/<실험>/evaluation/test_*/metrics.csv` |
| CSV별 5개 예측 비율 | 같은 평가 폴더의 `file_prediction_percentages.csv` |

<details>
<summary>설치 · 설정 · 학습 재개</summary>

```bash
conda activate wearable_team
python -m pip install -r requirements.txt
```

새 환경은 `conda create -n wearable_team python=3.10`으로 생성  
CPU 전용 PyTorch는 `python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu`로 먼저 설치

CUDA 12.8은 같은 주소의 마지막 경로를 `cu128`로 지정

설정 파일은 `configs/config.yaml`  
피험자는 `data.train_subjects` · `data.test_subjects`에서 선택  
센서는 `preprocessing.sensors` · 축은 `channels`에서 선택  
격자 특징은 `xyz` · `magnitude` · `gravity_based` · `combined` 지원  
파일별 정규화 전 특징은 `data/{train,test}/processed`에 NPZ로 저장

같은 분할 재사용은 `data.validation.manifest`에 이전 `dataset_split.json` 경로 지정  
재개와 개별 파일 추론에서 `<실험>`은 실제 폴더 이름으로 교체

```bash
python train.py --input raw --resume "outputs/checkpoints/<실험>/last.pth" --epochs 120
python inference.py --input raw --csv "새로운_기록.csv"
python -m unittest discover -s tests -v
```

GPU와 라이브러리 버전에 따라 같은 seed에서도 점수 차이 가능

</details>

<details>
<summary>코드 위치 · 새 모델 추가</summary>

`preprocessing.py` 센서 변환 · `dataset.py` 파일 분리와 윈도우  
`experiment.py` 실행 옵션과 체크포인트 · `models/` 모델 등록  
`utils/` 지표와 그래프 · `tests/` 검증 · `HW/` 수집기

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
