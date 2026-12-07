"""실행 파일들이 공유하는 설정 검증, 경로 및 체크포인트 처리."""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import torch
import yaml

from models import build_model
from preprocessing import feature_names, preprocessing_version

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs/config.yaml"

# 기본 YAML을 직접 편집해도 검증 기준이 함께 바뀌지 않도록 자료형을 고정한다.
NUMBER = (float, int)
PATH = (str, type(None))
SELECTION = (str, list)
SCHEMA = {
    "experiment": {"name": str, "device": str, "seed": int},
    "data": {
        "train_dir": str, "test_dir": str, "train_subjects": SELECTION,
        "test_subjects": SELECTION, "dates": dict,
        "validation": {"enabled": bool, "ratio": NUMBER, "split_by": str, "manifest": PATH},
    },
    "preprocessing": {
        "sensors": SELECTION, "channels": SELECTION, "features": str,
        "sampling_rate": NUMBER, "max_gap_ms": NUMBER, "segment_gap_ms": NUMBER,
        "max_missing_ratio": NUMBER, "use_mask": bool, "bias_correction": bool,
        "calibration_seconds": NUMBER, "gravity_method": str, "gravity_seconds": NUMBER,
        "normalization": str, "duration": NUMBER, "stride": NUMBER,
        "label_method": str, "reuse_cache": bool,
    },
    "model": {"name": str, "params": dict},
    "training": {
        "epochs": int, "batch_size": int, "learning_rate": NUMBER, "weight_decay": NUMBER,
        "optimizer": str, "loss": str, "class_weight": bool, "monitor": str,
        "scheduler": bool, "scheduler_patience": int, "scheduler_factor": NUMBER,
        "early_stopping": bool, "patience": int, "resume_path": PATH,
    },
    "evaluation": {"checkpoint_path": PATH, "protocol": str},
    "inference": {"checkpoint_path": PATH},
    "output": {"checkpoint_dir": str, "log_dir": str, "result_dir": str,
               "plots": bool, "preview_file": PATH},
    "labels": dict, "label_mapping": dict,
}


def check_settings(value, schema, key: str) -> None:
    """설정 경로를 오류에 포함해 오타 및 누락을 찾는다."""
    if isinstance(schema, dict):
        if not isinstance(value, dict):
            raise ValueError(f"{key}: 설정 매핑 필요")
        different = value.keys() ^ schema.keys()
        if different:
            raise ValueError(f"{key}: 누락되거나 알 수 없는 키 {different}")
        for field, expected in schema.items():
            check_settings(value[field], expected, f"{key}.{field}")
        return
    types = schema if isinstance(schema, tuple) else (schema,)
    if type(value) not in types or (type(value) is float and not math.isfinite(value)):
        raise ValueError(f"{key}: 유효하지 않은 값 {value!r}")
    if schema == SELECTION and value != "all":
        if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
            raise ValueError(f"{key}: all 또는 이름 목록 필요")


def arguments(mode: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"보행 분류 {mode}")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--input", choices=["raw", "processed"],
                        help="raw는 원본 XYZ 행, processed는 설정의 리샘플링 특징")
    parser.add_argument("--normalization", choices=["none", "zscore"],
                        help="none은 값 유지, zscore는 학습 데이터의 평균과 표준편차 사용")
    if mode == "train":
        parser.add_argument("--epochs", type=int)
        parser.add_argument("--resume")
    else:
        parser.add_argument("--checkpoint")
    if mode == "inference":
        parser.add_argument("--csv", required=True)
    return parser.parse_args()


def rooted(path: str) -> Path:
    return (ROOT / path).resolve()


def run_id(name: str) -> str:
    return f"{name}_{datetime.now():%Y%m%d_%H%M%S}"


def apply_input_options(config: dict, input_mode: str | None, normalization: str | None) -> None:
    """
    명시한 입력 옵션만 적용하고,
    원본 모드의 기본값은 무정규화로 둔다
    """
    settings = config["preprocessing"]
    # settings : config.yaml에서 preprocessing 설정 부분

    # --input : raw인 경우
    # 정규화 처리 없이 원본 센서데이터 사용
    if input_mode == "raw":
        settings.update(features="raw_xyz", normalization="none", bias_correction=False)

    # --input : processed인 경우
    # 정규화 처리 후 20 Hz 격자 특징 사용
    elif input_mode == "processed" and settings["features"] == "raw_xyz":
        settings.update(features="gravity_based", normalization="zscore")

    # --normalization : none 또는 zscore (입력 데이터 정규화 여부)
    if normalization is not None:
        settings["normalization"] = normalization

    validate(config)


def input_name(settings: dict) -> str:
    """결과 폴더와 터미널에 같은 입력 이름을 표시한다."""
    return f"{settings['features']}__{settings['normalization']}"


def checkpoint_for(config: dict, mode: str, explicit: str | None) -> str:
    """지정한 체크포인트가 없으면 같은 실험과 입력 설정의 최신 모델을 찾는다."""
    chosen = explicit or config[mode]["checkpoint_path"]
    if chosen:
        return chosen
    output = config["output"]
    weights = rooted(output["checkpoint_dir"])
    results = rooted(output["result_dir"])
    files = []
    for folder in weights.iterdir() if weights.is_dir() else ():
        snapshot = results / folder.name / "config.yaml"
        if not snapshot.is_file():
            continue
        saved = yaml.safe_load(snapshot.read_text(encoding="utf-8"))
        if (saved["experiment"]["name"] != config["experiment"]["name"]
                or saved["data"]["train_subjects"] != config["data"]["train_subjects"]
                or saved["model"] != config["model"]
                or saved["labels"] != config["labels"]
                or saved["label_mapping"] != config["label_mapping"]):
            continue
        if any(saved["preprocessing"].get(k) != value
               for k, value in config["preprocessing"].items() if k != "reuse_cache"):
            continue
        name = "last.pth" if saved["training"]["monitor"] == "last" else "best.pth"
        if (folder / name).is_file():
            files.append(folder / name)
    if not files:
        profile = input_name(config["preprocessing"])
        raise ValueError(f"{profile} 학습 모델이 없습니다 같은 옵션으로 train.py를 먼저 실행하세요")
    return str(max(files, key=lambda path: path.stat().st_mtime_ns))


def write_json(path: Path, data: dict | list) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def load_config(path: str) -> dict:
    """요구되는 설정 키, 자료형 및 데이터/모델 계약을 검사한다."""
    config = yaml.safe_load(rooted(path).read_text(encoding="utf-8"))
    check_settings(config, SCHEMA, "config")
    validate(config)

    data = config["data"]
    for key in ("train_dir", "test_dir"):
        data[key] = str(rooted(data[key]))

    a, b = map(Path, (data["train_dir"], data["test_dir"]))
    # a : data/train
    # b : data/test
    # 두 폴더가 동일하거나 서로의 부모 폴더에 있으면 오류
    if a == b or a in b.parents or b in a.parents:
        raise ValueError("train_dir와 test_dir는 독립 폴더여야 합니다.") 

    if data["validation"]["manifest"]:
        data["validation"]["manifest"] = str(rooted(data["validation"]["manifest"]))
    # manifest : 학습 후 저장된 dataset_split.json 파일 경로 넣어주면
    # 똑같은 datasplit으로 데이터셋 나누어 학습 가능

    return config


def validate(config: dict) -> None:
    """
    
    """
    p = config["preprocessing"]      # preprocessing 설정 부분
    t = config["training"]           # training 설정 부분
    v = config["data"]["validation"] # validation 설정 부분
    exp = config["experiment"]       # experiment 설정 부분
    
    # label mapping 부분에서 오류 확인
    if (set(config["labels"]) != set(range(1, 6))
            or set(config["label_mapping"]) != set(range(1, 6))
            or not all(isinstance(v, str) and v for v in config["labels"].values())):
        raise ValueError("원본 라벨 1~5와 클래스 이름을 확인하세요.")

    # feature_names(p) : preprocessing 설정 부분(features)에 따라 채널 이름과 열 번호를 결정
    feature_names(p)

    choices = [
        # features : 'raw_xyz' or 'xyz' or 'magnitude' or 'gravity_based' or 'combined' 인 경우
        # 'raw_xyz' : 원본 센서데이터 그대로
        # 'xyz' : 센서가 측정한 x, y, z 축 값 그대로
        # 'magnitude' : 벡터 크기 sqrt(x^2 + y^2 + z^2)만 사용
        # 'gravity_based' : 최근 가속도 평균으로 추정한 중력(수직) 방향 기준으로 크기, 수직 성분, 수평 성분으로 나눈 값
        # 'combined' : xyz와 gravity_based를 함께 사용
        (p["features"], ("raw_xyz", "xyz", "magnitude", "gravity_based", "combined")),

        # label_method : 'pure' or 'majority' or 'last' 인 경우
        # last : 마지막 구간 라벨만 사용
        # majority : 가장 많은 구간 라벨 사용
        # pure : 라벨 하나뿐인 윈도우만 사용
        (p["label_method"], ("pure", "majority", "last")),

        # gravity_method : 'raw_moving_average' or 'raw_exponential' or 'moving_average' or 'exponential' 인 경우
        # 연속적인 중력 방향을 추정할 때 사용할 방법 선택
        # 'raw_moving_average' : 원본 시각 기준. 기존 모델은 moving_average 사용
        # 'raw_exponential' : 원본 시각 기준. 기존 모델은 exponential 사용 (최근 값일수록 비중이 큼)
        # 'moving_average' : 20 Hz 격자 기준. 기존 모델은 moving_average 사용
        # 'exponential' : 20 Hz 격자 기준. 기존 모델은 exponential 사용 (최근 값일수록 비중이 큼)
        (p["gravity_method"], ("raw_moving_average", "raw_exponential", "moving_average", "exponential")),

        # normalization : 'none' or 'zscore' 인 경우
        # 'none' : 정규화 처리 없이 원본 센서데이터 사용
        # 'zscore' : 학습 데이터의 평균과 표준편차 사용
        (p["normalization"], ("none", "zscore")),

        # device : 'auto' or 'cpu' or 'cuda' 인 경우
        # 'auto' : 자동 선택 (CUDA 사용 가능하면 CUDA, 아니면 CPU)
        # 'cpu' : CPU 사용
        # 'cuda' : CUDA 사용
        (exp["device"], ("auto", "cpu", "cuda")),

        # split_by : 'subject' or 'trial' 인 경우
        # 'subject' : 피험자 별 분리
        # 'trial' : 시도 별 분리
        (v["split_by"], ("subject", "trial")),

        # optimizer : 'Adam' or 'AdamW' 인 경우
        # 'Adam' : Adam 옵티마이저
        # 'AdamW' : AdamW 옵티마이저
        (t["optimizer"], ("Adam", "AdamW")),

        # loss : 'cross_entropy' or 'label_smoothing' 인 경우
        # 'cross_entropy' : 교차 엔트로피 손실
        # 'label_smoothing' : 라벨 스무딩 손실 (Ground Truth 라벨에 확률 분포를 부여하여 손실 계산)
        (t["loss"], ("cross_entropy", "label_smoothing")),
        
        # monitor : 'val_loss' or 'val_accuracy' or 'val_macro_f1' or 'last' 인 경우
        # best model 선택 기준 선택
        # 'val_loss' : 검증 데이터 손실
        # 'val_accuracy' : 검증 데이터 정확도
        # 'val_macro_f1' : 검증 데이터 F1 점수
        # 'last' : 마지막 체크포인트 사용
        (t["monitor"], ("val_loss", "val_accuracy", "val_macro_f1", "last")),

        # evaluation : 'cross_subject' or 'independent_files' 인 경우 (test 데이터 선택 방법)
        # 'independent_files' : train에 사용 안된 파일로 검증 데이터 사용
        # 'cross_subject' : 피험자 간 검증 데이터 사용 (train 데이터와 동일한 피험자 제외)
        (config["evaluation"]["protocol"], ("cross_subject", "independent_files")),
    ]

    # choices(선택 가능한 리스트) 안에 있는 값이 아닌 경우 오류 발생
    for value, allowed in choices:
        if value not in allowed:
            raise ValueError(f"{value}: 선택 가능 값 {allowed}")
    
    # features : 'raw_xyz' 인 경우 bias_correction을 false로 설정해야 함
    # raw 데이터를 사용할 경우, 데이터 전처리 과정이 없어야 하기 때문
    if p["features"] == "raw_xyz" and p["bias_correction"]:
        raise ValueError("원본 XYZ에서는 bias_correction을 false로 설정하세요")

    # label_mapping에는 중복 없는 0~4가 필요함
    if (set(config["label_mapping"].values()) != set(range(5))
            or not all(type(v) is int for v in config["label_mapping"].values())):
        raise ValueError("label_mapping에는 중복 없는 0~4가 필요합니다.")

    # v["ratio"] : 검증 데이터 비율 (0 < ratio < 1)
    # p["max_missing_ratio"] : 한 윈도우 안에서 결측 값이 차지할 수 있는 최대 비율 (0 <= max_missing_ratio <= 1)
    if not 0 < v["ratio"] < 1 or not 0 <= p["max_missing_ratio"] <= 1:
        raise ValueError("검증/결측 비율 범위 오류")
    
    # max_gap_ms : 두 값의 간격이 max_gap_ms 이상이면 그 사이를 격자점을 결측으로 처리
    # segment_gap_ms : 두 구간의 간격이 segment_gap_ms 이상이면 데이터를 끊고 새 구간으로 시작
    # ex) 간격  40 ms  → 보간, 간격 150 ms  → 결측 표시, 간격 700 ms  → 새 구간
    # 따라서, max_gap_ms < segment_gap_ms 이어야 함
    if not 0 < p["max_gap_ms"] <= p["segment_gap_ms"]:
        raise ValueError("결측/구간 분리 시간 범위 오류")

    # sampling_rate : 샘플링 주파수 (Hz) > 0
    # duration : 윈도우 길이 (초) > 0
    # stride : 윈도우 이동 간격 (초) > 0
    # gravity_seconds : 중력 방향 추정 기간 (초) > 0
    # calibration_seconds : 데이터 수집 시 초반 정지 자세 확보 기간 (초) -> 캘리브레이션 기간 > 0
    for key in ("sampling_rate", "duration", "stride", "gravity_seconds", "calibration_seconds"):
        if p[key] <= 0:
            raise ValueError(f"{key}는 양수여야 합니다.")
    
    # duration : 윈도우 길이 (초)
    # stride : 윈도우 이동 간격 (초)
    # sampling_rate : 샘플링 주파수 (Hz)
    # 따라서, duration * sampling_rate 또는 stride * sampling_rate 가 1 이상이어야 함
    if min(round(p[k] * p["sampling_rate"]) for k in ("duration", "stride")) < 1:
        raise ValueError("Window 또는 stride가 1샘플 미만입니다.")

    # scheduler_factor : 학습률 감소 인자 (0 < scheduler_factor < 1)
    # weight_decay : 가중치 감소 인자 (weight_decay >= 0)
    if not 0 < t["scheduler_factor"] < 1 or t["weight_decay"] < 0:
        raise ValueError("scheduler_factor 또는 weight_decay 범위 오류")

    # epochs : 학습 에폭 수 (epochs > 0)
    # batch_size : 배치 크기 (batch_size > 0)
    # learning_rate : 학습률 (learning_rate > 0)
    # patience : 조기 종료 기준 에폭 수 (patience > 0)
    # scheduler_patience : 학습률 감소 기준 에폭 수 (scheduler_patience > 0)
    for key in ("epochs", "batch_size", "learning_rate", "patience", "scheduler_patience"):
        if t[key] <= 0:
            raise ValueError(f"training.{key}는 양수여야 합니다.")
    
    # validation을 사용하지 않으면, (enabled : False)
    # monitor를 last로 설정해야 함
    if not v["enabled"] and t["monitor"] != "last":
        raise ValueError("Validation 비활성화 시 monitor를 last로 설정하세요.")
    
    # monitor를 last로 설정하면, (monitor : "last")
    # scheduler와 early_stopping을 꺼야 함
    if t["monitor"] == "last" and (t["scheduler"] or t["early_stopping"]):
        raise ValueError("last 기준에서는 scheduler와 early_stopping을 꺼야 합니다.")
    
    # seed : 실험 seed (0 <= seed < 2 ** 32)
    # name : 실험 이름 (name : str)
    # 둘 다 올바른 값이어야 함
    if not 0 <= exp["seed"] < 2 ** 32 or Path(exp["name"]).name != exp["name"]:
        raise ValueError("실험 seed 또는 이름 오류")


def device_for(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA 장치를 사용할 수 없습니다.")
    return torch.device(name)


def restore(path: str, config: dict, device: torch.device) -> tuple:
    """신뢰하는 체크포인트에서 모델을 복원하고 입력 계약을 확인한다."""
    if not path or not rooted(path).is_file():
        raise ValueError(f"학습 체크포인트 경로가 필요합니다: {path}")
    state = torch.load(rooted(path), map_location="cpu", weights_only=False)
    if state.get("preprocessing_version", 1) != preprocessing_version(state["config"]["preprocessing"]):
        raise ValueError("체크포인트의 전처리 구현 버전이 다릅니다.")
    for field in ("preprocessing", "labels", "label_mapping", "model"):
        current = config[field].copy()
        saved = state["config"][field].copy()
        if field == "preprocessing":
            current.pop("reuse_cache")
            saved.pop("reuse_cache")
        if current != saved:
            raise ValueError(f"체크포인트와 {field} 설정 불일치")
    settings = state["config"]["preprocessing"]
    names, _ = feature_names(settings)
    for key in ("mean", "std"):
        values = state["stats"][key]
        if len(values) != len(names) or not all(math.isfinite(x) for x in values):
            raise ValueError(f"체크포인트의 정규화 {key} 값/차원 오류")
    if min(state["stats"]["std"]) <= 0:
        raise ValueError("체크포인트의 표준편차는 양수여야 합니다.")
    if settings["use_mask"]:
        names.append("missing")
    steps = round(settings["duration"] * settings["sampling_rate"])
    if (names != state["feature_names"] or len(names) != state["input_channels"]
            or steps != state["window_size"] or state["num_classes"] != 5):
        raise ValueError("체크포인트의 특징 순서 또는 모델 입출력 차원 오류")
    model = build_model(state["config"]["model"], state["input_channels"], state["window_size"])
    model.load_state_dict(state["model_state"])
    return state, model.to(device)


def save_checkpoint(state: dict, path: Path) -> None:
    """불완전한 저장 파일이 마지막 체크포인트를 대체하지 않게 한다."""
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)
