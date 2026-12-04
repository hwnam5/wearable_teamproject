"""학습용 CSV에서 그룹을 분리하고 에폭별 모델과 검증 결과를 저장한다."""
import copy
import platform
import random
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from tqdm import tqdm

from dataset import (
    WindowDataset, discover, file_id, fit_stats, make_loader, record_identity,
    split_records, trials_for,
)
from experiment import (
    apply_input_options, arguments, device_for, input_name, load_config, restore,
    rooted, run_id, save_checkpoint, validate, write_json,
)
from models import build_model
from preprocessing import feature_names, preprocessing_version
from utils.metrics import scores
from utils.seed import set_seed
from utils.visualization import preview, training_curves


MONITOR_NAMES = {
    "val_macro_f1": "검증 Macro F1",
    "val_accuracy": "검증 정확도",
    "val_loss": "검증 손실",
}


def progress(items, description: str, unit: str) -> tqdm:
    """터미널에서는 한 줄을 갱신하고 로그로 리디렉션하면 요약만 남긴다."""
    return tqdm(
        items, desc=description, unit=unit, file=sys.stdout, dynamic_ncols=True,
        ascii=True, leave=False, disable=None, miniters=1,
        mininterval=0 if len(items) <= 100 else 0.1,
    )


def epoch_pass(model: nn.Module, loader, criterion, device, config: dict,
               optimizer=None) -> tuple:
    """optimizer가 있으면 업데이트하고, 검증 시에는 미분 기록을 생략한다."""
    model.train(optimizer is not None)
    total_loss = 0.0
    total_weight = 0.0
    targets, predictions = [], []
    with torch.set_grad_enabled(optimizer is not None):
        for wave, target in loader:
            wave, target = wave.to(device), target.to(device)
            if optimizer is not None:
                optimizer.zero_grad()
            logits = model(wave)
            if logits.shape != (len(target), 5):
                raise ValueError(f"로짓 Shape 오류: {logits.shape}")
            loss = criterion(logits, target)
            if not torch.isfinite(loss):
                raise ValueError("학습/검증 Loss가 유한하지 않습니다.")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            weight = len(target)
            if criterion.weight is not None:
                weight = criterion.weight[target].sum().item()
            total_weight += weight
            total_loss += loss.item() * weight
            targets.extend(target.cpu().tolist())
            predictions.extend(logits.detach().argmax(1).cpu().tolist())
    metrics, classes, matrix = scores(np.array(targets), np.array(predictions), config)
    metrics["loss"] = total_loss / total_weight
    return metrics, classes, matrix


def setup_data(config: dict, result: Path) -> tuple:
    """파일을 분리한 뒤 학습 시점으로만 정규화하고 양쪽 Window를 생성한다."""
    settings = config["preprocessing"]
    print("[1/3] 학습용 CSV를 읽고 학습·검증 데이터를 나눕니다.", flush=True)
    records = discover(config, "train")
    split = split_records(records, config)
    write_json(result / "dataset_split.json", split)
    unit = {"trial": "녹화 파일", "subject": "피험자", "session": "수집 세션"}
    print(f"  총 {len(records)}개 파일 · 분리 단위: {unit[split['split_by']]}")
    roles = {"train": "학습", "validation": "검증"}
    for role, name in roles.items():
        subjects = Counter(records[key]["subject"] for key in split[role])
        counts = ", ".join(f"{subject} {n}개" for subject, n in sorted(subjects.items()))
        print(f"  {name} 파일 {len(split[role])}개" + (f" ({counts})" if counts else ""))

    print(f"\n[2/3] 윈도우 생성 · 입력 {input_name(settings)} · 판정 간격 {settings['stride']:g}초")
    if settings["features"] == "raw_xyz":
        size = round(settings["duration"] * settings["sampling_rate"])
        print(f"  매 판정 시각까지 기록된 최근 {size}행의 XYZ를 사용합니다")
        print(f"  같은 연속 구간에서 {size}행이 모인 판정 시각부터 사용합니다")
    else:
        print(f"  {settings['duration']:g}초 분량을 채운 연속 구간에서 윈도우를 만듭니다")
        print(f"  {settings['max_gap_ms']:g}ms 이상 기록이 빈 간격 내부 등의 시점은 결측으로 표시합니다")
        print(f"  제외 기준: 한 윈도우에서 결측 시점이 "
              f"{settings['max_missing_ratio'] * 100:g}%를 초과하면 제외합니다")
    if settings["label_method"] == "pure":
        print("  단일 라벨 모드: 서로 다른 동작 라벨이 섞인 윈도우도 제외합니다.")
    datasets = {}
    for role, name in roles.items():
        if not split[role]:
            continue
        with progress(split[role], f"{name} 파일 전처리", "파일") as files:
            trials = trials_for(config, "train", records, files)
        if role == "train":
            stats = fit_stats(trials, settings)
            np.savez(result / "normalization_stats.npz", **stats)
        dataset = WindowDataset(trials, settings, config["label_mapping"], stats)
        print(f"  {name} 윈도우: {dataset.summary(settings)}")
        if set(dataset.counts) != set(config["labels"]):
            raise ValueError(f"{role}: Window 생성 후 누락 클래스. 분포 {dataset.counts}")
        datasets[role] = dataset
        write_json(result / f"{role}_counts.json", dataset.reports)
        pd.DataFrame(dataset.metadata).to_csv(result / f"{role}_windows.csv", index=False)

    print("  동작별 윈도우 수 (학습 / 검증)")
    validation = datasets.get("validation")
    for label, class_name in config["labels"].items():
        val_count = validation.counts[label] if validation is not None else 0
        print(f"    {class_name:<16} {datasets['train'].counts[label]:>4} / {val_count}")

    chosen = config["output"]["preview_file"]
    if config["output"]["plots"] and chosen:
        paths = {file_id(records[k]["file"]): records[k]["file"] for k in split["train"]}
        if file_id(chosen) not in paths:
            raise ValueError(f"preview_file은 이번 학습 분할 안에서 선택하세요: {chosen}")
        chosen = paths[file_id(chosen)]
        metadata = [m for m in datasets["train"].metadata if m["file"] == chosen]
        preview(Path(config["data"]["train_dir"]) / chosen, settings, config["label_mapping"],
                stats, metadata, result / "training/preprocessing.png")
    return split, stats, datasets


def training_components(model: nn.Module, options: dict, dataset: WindowDataset,
                        config: dict, device: torch.device) -> tuple:
    """학습 Window 수로 클래스 가중치를 계산하고 최적화 도구를 만든다."""
    optimizer_type = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}[options["optimizer"]]
    optimizer = optimizer_type(model.parameters(), lr=options["learning_rate"],
                               weight_decay=options["weight_decay"])
    monitor = options["monitor"]
    direction = "min" if monitor == "val_loss" else "max"
    scheduler = None
    if options["scheduler"]:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=direction, factor=options["scheduler_factor"],
            patience=options["scheduler_patience"],
        )
    weights = None
    if options["class_weight"]:
        order = sorted(config["labels"], key=config["label_mapping"].get)
        counts = torch.tensor([dataset.counts[k] for k in order], device=device)
        weights = counts.sum() / (5 * counts)
    criterion = nn.CrossEntropyLoss(
        weight=weights, label_smoothing=0.1 if options["loss"] == "label_smoothing" else 0,
    )
    return optimizer, scheduler, criterion, monitor, direction


def resume_state(config: dict, model: nn.Module, optimizer, scheduler, device,
                 split: dict, stats: dict, direction: str, checkpoint: Path) -> tuple:
    """분할과 설정이 같은 경우에만 학습 및 RNG 상태를 이어받는다."""
    options = config["training"]
    monitor = options["monitor"]
    seed = config["experiment"]["seed"]
    history = []
    best = float("inf") if direction == "min" else -float("inf")
    stale = 0
    best_state = None
    start_epoch = 1
    resume = options["resume_path"]
    if resume:
        previous, restored = restore(resume, config, device)
        saved = previous["split"]
        same_groups = all(saved[key] == split[key] for key in ("train", "validation", "split_by"))
        same_files = record_identity(saved["records"]) == record_identity(split["records"])
        if not same_groups or not same_files or previous["stats"] != stats:
            raise ValueError("재개 시 분리/정규화 통계 불일치")
        for key, value in options.items():
            changed = previous["config"]["training"][key] != value
            if key not in ("epochs", "resume_path") and changed:
                raise ValueError(f"재개 시 training.{key} 변경")
        if seed != previous["config"]["experiment"]["seed"]:
            raise ValueError("재개 시 seed 불일치")
        model.load_state_dict(restored.state_dict())
        optimizer.load_state_dict(previous["optimizer_state"])
        if scheduler:
            scheduler.load_state_dict(previous["scheduler_state"])
        start_epoch = previous["epoch"] + 1
        best, stale, history = previous["best"], previous["stale"], previous["history"]
        if options["epochs"] < start_epoch:
            raise ValueError(f"재개 목표 epochs는 {start_epoch} 이상이어야 합니다.")
        if monitor != "last":
            best_state = previous.pop("best_state", None)
            if best_state is None and stale == 0:
                best_state = copy.deepcopy(previous)
            if best_state is None:
                raise ValueError("재개 체크포인트에 이전 최적 모델 상태가 없습니다.")
            save_checkpoint(best_state, checkpoint / "best.pth")
        random.setstate(previous["python_rng"])
        np.random.set_state(previous["numpy_rng"])
        torch.set_rng_state(previous["torch_rng"])
        if device.type == "cuda" and previous["cuda_rng"]:
            torch.cuda.set_rng_state_all(previous["cuda_rng"])
    return history, best, stale, start_epoch, best_state


def train(config: dict) -> Path:
    """새 실행 폴더에서 학습하거나 이전 실행의 난수/최적화 상태를 복원한다."""
    options = config["training"]
    exp = config["experiment"]
    seed = exp["seed"]
    set_seed(seed)
    device = device_for(exp["device"])
    profile = input_name(config["preprocessing"])
    identifier = run_id(f"{profile}__{exp['name']}__{config['model']['name']}")
    checkpoint, logs, result = [
        rooted(config["output"][key]) / identifier
        for key in ("checkpoint_dir", "log_dir", "result_dir")
    ]
    for folder in (checkpoint, logs, result):
        folder.mkdir(parents=True, exist_ok=False)
    resolved = yaml.safe_dump(config, allow_unicode=True)
    (result / "config.yaml").write_text(resolved, encoding="utf-8")
    write_json(result / "versions.json", {
        "python": platform.python_version(), "torch": str(torch.__version__),
        "numpy": np.__version__, "pandas": pd.__version__, "yaml": yaml.__version__,
        "matplotlib": matplotlib.__version__, "device": str(device),
    })

    start_time = time.perf_counter()
    split, stats, datasets = setup_data(config, result)
    names, _ = feature_names(config["preprocessing"])
    if config["preprocessing"]["use_mask"]:
        names.append("missing")
    write_json(result / "feature_names.json", names)
    window = datasets["train"].size
    model = build_model(config["model"], len(names), window).to(device)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[3/3] {config['model']['name']} 학습 · 장치 {device} · 최대 {options['epochs']}에폭")
    print(f"  입력: 윈도우당 {window}시점 × {len(names)}채널 → 출력: 동작 5종")
    print(f"  파라미터: 전체 {total:,}개, 학습 대상 {trainable:,}개")
    write_json(result / "model.json", {"parameters": total, "trainable": trainable,
                                       "input_channels": len(names), "window_size": window})

    optimizer, scheduler, criterion, monitor, direction = training_components(
        model, options, datasets["train"], config, device,
    )
    history, best, stale, start_epoch, best_state = resume_state(
        config, model, optimizer, scheduler, device, split, stats, direction, checkpoint,
    )
    if monitor != "last":
        goal = "낮을수록" if direction == "min" else "높을수록"
        print(f"  최적 모델 기준: {MONITOR_NAMES[monitor]} ({goal} 좋음)")
    if start_epoch > 1:
        print(f"  체크포인트를 불러왔습니다. {start_epoch}에폭부터 이어갑니다.")

    for epoch in range(start_epoch, options["epochs"] + 1):
        tick = time.perf_counter()
        row = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"]}
        details = None
        for role, dataset in datasets.items():
            training = role == "train"
            loader = make_loader(dataset, options["batch_size"], training, seed + epoch)
            phase = "학습" if training else "검증"
            description = f"에폭 {epoch}/{options['epochs']} · {phase}"
            with progress(loader, description, "배치") as batches:
                metrics, classes, matrix = epoch_pass(
                    model, batches, criterion, device, config, optimizer if training else None,
                )
            prefix = "train" if training else "val"
            row.update({f"{prefix}_{key}": value for key, value in metrics.items()})
            if not training:
                details = (classes, matrix)
        row["seconds"] = time.perf_counter() - tick
        history.append(row)
        score = row.get(monitor, epoch)
        improved = score < best if direction == "min" else score > best
        if scheduler:
            scheduler.step(score)
        if improved:
            best, stale = score, 0
            if details:
                details[0].to_csv(result / "best_validation_classes.csv", index=False)
                np.savetxt(
                    result / "best_validation_confusion.csv", details[1],
                    fmt="%d", delimiter=",",
                )
        else:
            stale += 1
        state = {
            "preprocessing_version": preprocessing_version(config["preprocessing"]),
            "config": config, "run_id": identifier, "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(), "epoch": epoch,
            "scheduler_state": scheduler.state_dict() if scheduler else None,
            "best": best, "stale": stale, "history": history, "stats": stats,
            "feature_names": names, "input_channels": len(names), "window_size": window,
            "num_classes": 5, "split": split, "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
        }
        if improved and monitor != "last":
            best_state = copy.deepcopy(state)
            save_checkpoint(state, checkpoint / "best.pth")
        save_checkpoint(dict(state, best_state=best_state), checkpoint / "last.pth")
        pd.DataFrame(history).to_csv(logs / "training_log.csv", index=False)
        line = f"에폭 {epoch:>2}/{options['epochs']} | 학습 손실 {row['train_loss']:.4f}"
        if "val_loss" in row:
            line += (f" | 검증 손실 {row['val_loss']:.4f} | 검증 정확도 {row['val_accuracy']:.1%}"
                     f" | 검증 Macro F1 {row['val_macro_f1']:.4f}")
        if improved and monitor != "last":
            line += " | ★ 최적 모델 저장"
        print(line)
        with (logs / "training.log").open("a", encoding="utf-8") as stream:
            print(line, file=stream)
        if options["early_stopping"] and stale >= options["patience"]:
            print(f"조기 종료: {stale}에폭 연속 {MONITOR_NAMES[monitor]} 개선이 없었습니다.")
            break
    write_json(result / "timing.json", {"elapsed_seconds": time.perf_counter() - start_time})
    if config["output"]["plots"]:
        training_curves(pd.DataFrame(history), result / "training")
    if monitor != "last":
        select = min if direction == "min" else max
        best_row = select(history, key=lambda row: row[monitor])
        print(f"최적 모델: {best_row['epoch']}에폭 · {MONITOR_NAMES[monitor]} {best:.4f}")
    print("모델 저장 폴더:", checkpoint)
    print("에폭별 점수:", logs / "training_log.csv")
    if config["output"]["plots"]:
        print("정확도 그래프:", result / "training" / "accuracy_curve.png")
    print("파일별 사용·제외 내역:", result)
    return checkpoint


def main() -> None:
    args = arguments("train")
    config = load_config(args.config)
    apply_input_options(config, args.input, args.normalization)
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.resume:
        config["training"]["resume_path"] = args.resume
    validate(config)
    train(config)


if __name__ == "__main__":
    main()
