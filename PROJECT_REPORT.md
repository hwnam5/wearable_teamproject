## 과제 제출 항목 위치  
### 1. 데이터 수집에 필요한 모든 소스코드  
> HW/데이터 수집에 필요한 모든 소스코드가 있습니다.
```text
wearable_teamproject/
│
...
├── HW/
│   ├── imu_logger_v2.ino    # 라벨과 센서값 녹화 (아두이노)
│   ├── imu_recorder_v2.ino  # 라벨 없이 센서값만 녹화
│   └── imu_label_gui_v3.py  # 수집 중 PC에서 동작 번호 전송
```
### 2. 추론(Inference)에 필요한 모든 소스코드
> 추론에 필요한 모든 소스코드 입니다 (학습 코드 포함)
```text
wearable_teamproject/
├── configs/
│   └── config.yaml          # 모든 설정 (데이터 · 전처리 · 모델 · 학습 · 평가)
├── data/
│   ├── train/raw/subjectXXX/   # 학습용 CSV (학습 + 검증으로 나뉨)
│   ├── test/raw/subjectXXX/    # 테스트용 CSV
├── models/
│   ├── __init__.py          # 모델 등록부 (config의 model.name → 클래스)
│   └── cnn_1d.py            # 1D CNN 분류기
├── utils/
│   ├── metrics.py           # 정확도 · F1 · 혼동 행렬
│   ├── visualization.py     # 학습 곡선 · 혼동 행렬 · 전처리 그림
│   └── seed.py              # 난수 고정
├── outputs/                 # 학습 결과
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
### 3. 학습된 모델 파라미터 및 가중치
> 최종 사용하는 모델 파라미터 및 가중치 경로입니다.
> ```outputs\checkpoints\combined__zscore__gait_classification__cnn_1d_20261208_075332\best.pth```

#### ✅ 이 가중치로 평가 · 추론하는 방법

학습 때 저장된 설정(`--config`) + 가중치(`--checkpoint`)를 함께 지정

```bash
# 📊 평가 (data/test 전체 · 라벨 필요)
python evaluate.py --config outputs/results/combined__zscore__gait_classification__cnn_1d_20261208_075332/config.yaml --checkpoint outputs/checkpoints/combined__zscore__gait_classification__cnn_1d_20261208_075332/best.pth

# 🔮 추론 (CSV 1개 · 라벨 없어도 됨 · --csv만 바꿔서 사용)
python inference.py --config outputs/results/combined__zscore__gait_classification__cnn_1d_20261208_075332/config.yaml --checkpoint outputs/checkpoints/combined__zscore__gait_classification__cnn_1d_20261208_075332/best.pth --csv "data/test/raw/subject001/REC0012.CSV"
```
