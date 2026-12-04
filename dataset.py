"""피험자/Trial 분리, 학습 통계량 및 시간순 Window Dataset."""
import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from preprocessing import Trial, process, read_csv
from utils.seed import seed_worker


def discover(config: dict, mode: str) -> dict:
    """raw/와 기존 subject 폴더를 검색하고 파일별 출처를 고정한다."""
    data = config["data"]
    root = Path(data[f"{mode}_dir"])
    if not root.is_dir():
        raise ValueError(f"{mode} 데이터 경로 없음: {root}")
    chosen = data[f"{mode}_subjects"]
    records = {}
    fingerprints = set()
    for base in (root, root / "raw"):
        for path in sorted(base.glob("subject*/*")):
            if path.suffix.lower() != ".csv":
                continue
            subject = path.parent.name
            if chosen != "all" and subject not in chosen:
                continue
            trial = path.stem
            key = f"{subject}/{trial}"
            frame = read_csv(path, config["preprocessing"], config["label_mapping"], True)
            # 파일명이 달라도 시각 및 원시 측정값이 같은 기록의 누출을 확인한다.
            waveform = pd.read_csv(path, comment="#").drop(columns=["label"])
            content = waveform.sort_index(axis=1).to_numpy(dtype="<f8").tobytes()
            fingerprint = hashlib.sha256(content).hexdigest()
            if key in records or fingerprint in fingerprints:
                raise ValueError(f"중복 파일 또는 Trial: {path}")
            fingerprints.add(fingerprint)
            relative = path.relative_to(root).as_posix()
            session_key = f"{mode}/{subject}"
            file_key = f"{mode}/{key}"
            records[key] = {
                "file": relative, "subject": subject, "trial": trial,
                "session": data["sessions"].get(file_key, data["sessions"].get(session_key)),
                "date": data["dates"].get(file_key, data["dates"].get(session_key)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "signal_hash": fingerprint, "labels": sorted(map(int, frame.label.unique())),
                "raw_counts": {str(k): int(v) for k, v in frame.label.value_counts().items()},
            }
            if records[key]["date"] is not None:
                records[key]["date"] = str(records[key]["date"])
    if chosen != "all":
        absent = set(chosen) - {r["subject"] for r in records.values()}
        if absent:
            raise ValueError(f"{root}: 피험자 데이터 없음 {absent}")
    if not records:
        raise ValueError(f"{root}: 선택한 CSV 없음")
    return records


def file_id(relative_path: str) -> str:
    """raw/ 이동 전후에 동일한 피험자/파일 식별자를 반환한다."""
    return Path(relative_path).as_posix().removeprefix("raw/")


def record_identity(records: dict) -> dict:
    """배치 폴더만 정규화하고 내용 해시, 라벨, 세션 등은 그대로 비교한다."""
    return {
        key: dict(record, file=file_id(record["file"]))
        for key, record in records.items()
    }


def split_records(records: dict, config: dict) -> dict:
    """Window를 생성하기 전에 완전한 그룹을 하나의 분할에만 배정한다."""
    options = config["data"]["validation"]
    group_type = options["split_by"]
    groups = {}
    for key, record in records.items():
        group = key if group_type == "trial" else record[group_type]
        if group is None and options["enabled"]:
            raise ValueError(f"{key}: {group_type} 메타데이터 필요")
        groups[key] = group
    keys = sorted(records)
    mapping = set(config["labels"])

    def covered(ids: list) -> bool:
        return {label for key in ids for label in records[key]["labels"]} == mapping

    if options["manifest"]:
        manifest = json.loads(Path(options["manifest"]).read_text(encoding="utf-8"))
        train, val = manifest["train"], manifest["validation"]
        if (record_identity(manifest["records"]) != record_identity(records)
                or sorted(train + val) != keys
                or bool(val) != options["enabled"]
                or {groups[k] for k in train} & {groups[k] for k in val}):
            raise ValueError("분리 파일의 원본/그룹/검증 설정 불일치")
    elif options["enabled"]:
        unique = sorted(set(groups.values()))
        count = max(1, min(len(unique) - 1, round(options["ratio"] * len(unique))))
        rng = np.random.default_rng(config["experiment"]["seed"])
        for _ in range(1000):
            held = set(rng.choice(unique, count, replace=False))
            train = [key for key in keys if groups[key] not in held]
            val = [key for key in keys if groups[key] in held]
            if covered(train) and covered(val):
                break
        else:
            raise ValueError("그룹 분리 후 5종 라벨 확보 실패. 피험자/비율/분리 단위를 확인하세요.")
    else:
        train, val = keys, []
    if not covered(train) or (val and not covered(val)):
        raise ValueError("선택된 분할에 5종 라벨이 모두 필요합니다.")
    return {"train": train, "validation": val, "records": records, "split_by": group_type}


def trials_for(config: dict, mode: str, records: dict, ids: Iterable[str]) -> list[Trial]:
    """선택된 Trial만 전처리한다."""
    root = Path(config["data"][f"{mode}_dir"])
    return [
        process(root / records[key]["file"], config["preprocessing"], config["label_mapping"],
                records[key], root / "processed")
        for key in ids
    ]


def fit_stats(trials: list[Trial], settings: dict) -> dict:
    """중첩 Window에 의한 중복 가중을 피하려고 유효 Train 시점으로만 적합한다."""
    samples = np.concatenate([t.x[~t.missing] for t in trials])
    if not len(samples):
        raise ValueError("정규화에 필요한 유효 학습 샘플 없음")
    mean = np.zeros(samples.shape[1])
    std = np.ones_like(mean)
    if settings["normalization"] == "zscore":
        mean = samples.mean(axis=0, dtype=np.float64)
        std = samples.std(axis=0, dtype=np.float64)
        std[std < 1e-6] = 1
    return {"mean": mean.tolist(), "std": std.tolist()}


def normalize(x: np.ndarray, missing: np.ndarray, stats: dict, use_mask: bool) -> np.ndarray:
    """결측 격자점은 정규화 후 0으로 채우고 선택적으로 별도 마스크를 붙인다."""
    result = (np.asarray(x, dtype=np.float32) - stats["mean"]) / stats["std"]
    result[missing] = 0
    if use_mask:
        result = np.column_stack((result, missing))
    return np.ascontiguousarray(result, dtype=np.float32)


class RawWindowClock:
    """기본 전처리와 같은 판정 시각마다 직전 실측 행들로 윈도우를 만든다."""

    def __init__(self, settings: dict):
        self.step_ms = 1000 / settings["sampling_rate"]
        self.size = round(settings["duration"] * settings["sampling_rate"])
        self.stride = round(settings["stride"] * settings["sampling_rate"])
        self.origin = None
        self.tick = self.size - 1

    def due(self, time_ms: float):
        """새 행이 도착하면 확정된 판정 시각과 그 행을 포함할지 반환한다."""
        if self.origin is None:
            self.origin = time_ms
        deadline = self.origin + self.tick * self.step_ms
        while deadline <= time_ms:
            yield deadline, deadline == time_ms
            self.tick += self.stride
            deadline = self.origin + self.tick * self.step_ms


def window_bounds(times, first, last, settings, size, stride):
    """구간 안에서 시작 인덱스와 판정 시각을 반환한다."""
    if settings["features"] != "raw_xyz":
        for start in range(first, last + 2 - size, stride):
            yield start, times[start + size - 1]
        return
    clock = RawWindowClock(settings)
    for index in range(first, last + 1):
        for deadline, include_current in clock.due(times[index]):
            end = index + int(include_current)
            yield end - size, deadline


class WindowDataset(Dataset):
    """시간 순서의 (T,C) 파형과 학습 라벨을 반환한다."""

    def __init__(self, trials: list[Trial], settings: dict, mapping: dict, stats: dict):
        self.size = round(settings["duration"] * settings["sampling_rate"])
        stride = round(settings["stride"] * settings["sampling_rate"])
        self.arrays = []
        self.windows = []
        self.metadata = []
        self.counts = Counter()
        self.reports = []
        for index, trial in enumerate(trials):
            identifier = file_id(trial.meta["file"])
            self.arrays.append(normalize(trial.x, trial.missing, stats, settings["use_mask"]))
            excluded = Counter()
            accepted = Counter()
            if not len(trial.time):
                excluded["short"] += 1
            for segment in np.unique(trial.segment):
                positions = np.flatnonzero(trial.segment == segment)
                if len(positions) < self.size:
                    excluded["short"] += 1
                    continue
                bounds = window_bounds(trial.time, positions[0], positions[-1], settings,
                                       self.size, stride)
                for start, deadline in bounds:
                    if start < positions[0]:
                        excluded["too_few_rows"] += 1
                        continue
                    end = start + self.size
                    labels = trial.label[start:end]
                    if trial.missing[start:end].mean() > settings["max_missing_ratio"]:
                        excluded["missing"] += 1
                        continue
                    original = int(labels[-1])
                    method = settings["label_method"]
                    if method == "pure" and np.any(labels != original):
                        excluded["mixed"] += 1
                        continue
                    if method == "majority":
                        votes = Counter(labels)
                        # 동률이면 동률 후보 중 가장 최근 라벨을 택한다.
                        maximum = max(votes.values())
                        original = next(int(v) for v in reversed(labels) if votes[v] == maximum)
                    target = mapping[original] if original != -1 else -1
                    self.windows.append((index, start, target))
                    metadata_keys = ("subject", "trial", "file", "session", "date")
                    # 같은 판정 시각의 원본/전처리 윈도우를 같은 ID로 대조한다.
                    nominal_start = trial.time[start]
                    if settings["features"] == "raw_xyz":
                        nominal_start = deadline - (self.size - 1) * (1000 / settings["sampling_rate"])
                    self.metadata.append({
                        "window_id": f"{identifier}@{nominal_start:.9f}",
                        **{k: trial.meta.get(k) for k in metadata_keys},
                        "start_ms": trial.time[start], "end_ms": deadline,
                        "last_sample_ms": trial.time[end - 1],
                        "ground_truth": original,
                    })
                    accepted[original] += 1
            self.counts.update(accepted)
            self.reports.append({
                "file": trial.meta["file"], "subject": trial.meta.get("subject"),
                "accepted": dict(accepted), "excluded": dict(excluded),
            })
        if not self.windows:
            raise ValueError(f"사용 가능한 윈도우가 없습니다. {self.summary(settings)}")

    def summary(self, settings: dict) -> str:
        """길이 부족 구간과 실제 후보 윈도우의 탈락 수를 구분해 표시한다."""
        rejected = Counter()
        for report in self.reports:
            rejected.update(report["excluded"])
        dropped = rejected["missing"] + rejected["mixed"] + rejected["too_few_rows"]
        text = f"후보 {len(self) + dropped}개 → 사용 {len(self)}개, 제외 {dropped}개"
        reasons = []
        if rejected["missing"]:
            limit = settings["max_missing_ratio"]
            reasons.append(f"결측 비율 {limit * 100:g}% 초과 {rejected['missing']}개")
        if rejected["mixed"]:
            reasons.append(f"여러 동작 라벨이 섞임 {rejected['mixed']}개")
        if rejected["too_few_rows"]:
            reasons.append(f"판정 시각까지 원본 {self.size}행 미만 {rejected['too_few_rows']}개")
        if reasons:
            text += " (" + ", ".join(reasons) + ")"
        if rejected["short"]:
            text += (
                f". {self.size}개 시점을 확보하지 못해 후보를 만들지 못한 "
                f"기록 구간 {rejected['short']}개"
            )
        return text

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> tuple:
        trial, start, label = self.windows[index]
        return torch.from_numpy(self.arrays[trial][start:start + self.size]), label


def make_loader(dataset: WindowDataset, batch_size: int, shuffle: bool,
                seed: int) -> DataLoader:
    """에폭별 결정적 셔플로 재개 시에도 같은 배치를 만든다."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed), worker_init_fn=seed_worker)
