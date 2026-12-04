"""실행 파일들이 공유하는 설정 검증, 경로 및 체크포인트 처리."""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from uuid import uuid4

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
        "test_subjects": SELECTION, "sessions": dict, "dates": dict,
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
    return f"{name}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"


def apply_input_options(config: dict, input_mode: str | None, normalization: str | None) -> None:
    """명시한 입력 옵션만 적용하고, 원본 모드의 기본값은 무정규화로 둔다."""
    settings = config["preprocessing"]
    if input_mode == "raw":
        settings.update(features="raw_xyz", normalization="none", bias_correction=False)
    elif input_mode == "processed" and settings["features"] == "raw_xyz":
        settings.update(features="gravity_based", normalization="zscore")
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
    if a == b or a in b.parents or b in a.parents:
        raise ValueError("train_dir와 test_dir는 독립 폴더여야 합니다.")
    if data["validation"]["manifest"]:
        data["validation"]["manifest"] = str(rooted(data["validation"]["manifest"]))
    return config


def validate(config: dict) -> None:
    """설정값 조합으로 인한 빈 Window와 검증 지표 오용을 방지한다."""
    p = config["preprocessing"]
    t = config["training"]
    v = config["data"]["validation"]
    exp = config["experiment"]
    if (set(config["labels"]) != set(range(1, 6))
            or set(config["label_mapping"]) != set(range(1, 6))
            or not all(isinstance(v, str) and v for v in config["labels"].values())):
        raise ValueError("원본 라벨 1~5와 클래스 이름을 확인하세요.")
    feature_names(p)
    choices = [
        (p["features"], ("raw_xyz", "xyz", "magnitude", "gravity_based", "combined")),
        (p["label_method"], ("pure", "majority", "last")),
        (p["gravity_method"], ("raw_moving_average", "raw_exponential",
                               "moving_average", "exponential")),
        (p["normalization"], ("none", "zscore")),
        (exp["device"], ("auto", "cpu", "cuda")),
        (v["split_by"], ("subject", "trial", "session")),
        (t["optimizer"], ("Adam", "AdamW")),
        (t["loss"], ("cross_entropy", "label_smoothing")),
        (t["monitor"], ("val_loss", "val_accuracy", "val_macro_f1", "last")),
        (config["evaluation"]["protocol"], ("cross_subject", "rewear", "independent_files")),
    ]
    for value, allowed in choices:
        if value not in allowed:
            raise ValueError(f"{value}: 선택 가능 값 {allowed}")
    if p["features"] == "raw_xyz" and p["bias_correction"]:
        raise ValueError("원본 XYZ에서는 bias_correction을 false로 설정하세요")
    if (set(config["label_mapping"].values()) != set(range(5))
            or not all(type(v) is int for v in config["label_mapping"].values())):
        raise ValueError("label_mapping에는 중복 없는 0~4가 필요합니다.")
    if not 0 < v["ratio"] < 1 or not 0 <= p["max_missing_ratio"] <= 1:
        raise ValueError("검증/결측 비율 범위 오류")
    if not 0 < p["max_gap_ms"] <= p["segment_gap_ms"]:
        raise ValueError("결측/구간 분리 시간 범위 오류")
    for key in ("sampling_rate", "duration", "stride", "gravity_seconds", "calibration_seconds"):
        if p[key] <= 0:
            raise ValueError(f"{key}는 양수여야 합니다.")
    if min(round(p[k] * p["sampling_rate"]) for k in ("duration", "stride")) < 1:
        raise ValueError("Window 또는 stride가 1샘플 미만입니다.")
    if not 0 < t["scheduler_factor"] < 1 or t["weight_decay"] < 0:
        raise ValueError("scheduler_factor 또는 weight_decay 범위 오류")
    for key in ("epochs", "batch_size", "learning_rate", "patience", "scheduler_patience"):
        if t[key] <= 0:
            raise ValueError(f"training.{key}는 양수여야 합니다.")
    if not v["enabled"] and t["monitor"] != "last":
        raise ValueError("Validation 비활성화 시 monitor를 last로 설정하세요.")
    if t["monitor"] == "last" and (t["scheduler"] or t["early_stopping"]):
        raise ValueError("last 기준에서는 scheduler와 early_stopping을 꺼야 합니다.")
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
