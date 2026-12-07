"""CSV 수신과 무관한 추론 함수, 스트리밍 버퍼 및 CSV 진입점."""
import time
from collections import deque

import numpy as np
import pandas as pd
import torch

from dataset import RawWindowClock, WindowDataset, make_loader, normalize
from experiment import (
    apply_input_options, arguments, checkpoint_for, device_for, input_name, load_config,
    restore, rooted,
)
from preprocessing import SignalStream, process, raw_columns


@torch.inference_mode()
def probabilities(model: torch.nn.Module, wave: torch.Tensor, device: torch.device) -> np.ndarray:
    """(B,T,C) 입력에 대한 클래스별 확률을 학습 인덱스 순서로 반환한다."""
    model.eval()
    logits = model(wave.to(device))
    if logits.shape != (len(wave), 5) or not torch.isfinite(logits).all():
        raise ValueError(f"유효하지 않은 모델 출력: {logits.shape}")
    return logits.softmax(dim=1).cpu().numpy()


def predict_windows(model, dataset: WindowDataset, state: dict, device,
                    batch_size: int) -> pd.DataFrame:
    """시간/출처/원본 라벨과 추론 시간을 포함한 예측 표를 만든다."""
    rows = pd.DataFrame(dataset.metadata)
    predictions = []
    elapsed = []
    for wave, _ in make_loader(dataset, batch_size, False, 0):
        tick = time.perf_counter()
        predictions.append(probabilities(model, wave, device))
        elapsed.extend([1000 * (time.perf_counter() - tick) / len(wave)] * len(wave))
    prob = np.concatenate(predictions)
    config = state["config"]
    labels = config["labels"]
    order = sorted(labels, key=config["label_mapping"].get)
    rows["prediction"] = np.array(order)[prob.argmax(1)]
    rows["class_name"] = rows.prediction.map(labels)
    rows["ground_truth_name"] = rows.ground_truth.map(labels)
    rows["correct"] = rows.prediction.eq(rows.ground_truth).where(rows.ground_truth != -1)
    rows["inference_ms"] = elapsed
    for i, label in enumerate(order):
        rows[f"prob_{label}"] = prob[:, i]
    return rows


class WindowBuffer:
    """Trial마다 생성한다. 원본 측정 한 행을 받아 완성된 (T,C) 입력을 방출한다."""

    def __init__(self, state: dict):
        self.settings = state["config"]["preprocessing"]
        self.signal = SignalStream(self.settings)
        self.points = deque(maxlen=state["window_size"])
        self.stride = round(self.settings["stride"] * self.settings["sampling_rate"])
        self.stats = state["stats"]
        self.segment = None
        self.count = 0
        self.columns = raw_columns(self.settings)
        self.raw_clock = None

    def push(self, row: dict) -> list:
        """각 (종료 ms, 모델 입력) 쌍을 반환한다. 하드웨어 I/O는 호출자가 담당한다."""
        values = np.array([row[k] for k in self.columns], dtype=float).reshape(-1, 6)
        time_ms = float(row["time_ms"])
        if not np.isfinite(values).all() or not np.isfinite(time_ms):
            raise ValueError("버퍼 입력에 NaN/Inf")
        windows = []
        for time_ms, x, mask, segment, _ in self.signal.push(time_ms, values):
            if self.segment != segment:
                self.points.clear()
                self.count = 0
                self.segment = segment
                if self.settings["features"] == "raw_xyz":
                    self.raw_clock = RawWindowClock(self.settings)
            if self.raw_clock is not None:
                # 판정 시각 이후 도착한 행은 그 판정의 입력에 포함하지 않는다.
                for deadline, include_current in self.raw_clock.due(time_ms):
                    rows = list(self.points)
                    if include_current:
                        rows = (rows + [(x, mask)])[-self.points.maxlen:]
                    if len(rows) == self.points.maxlen:
                        samples, missing = map(np.asarray, zip(*rows))
                        prepared = normalize(samples, missing, self.stats, self.settings["use_mask"])
                        windows.append((deadline, torch.from_numpy(prepared)))
                self.points.append((x, mask))
                continue
            self.points.append((x, mask))
            self.count += 1
            if len(self.points) < self.points.maxlen:
                continue
            if (self.count - self.points.maxlen) % self.stride:
                continue
            samples, missing = map(np.asarray, zip(*self.points))
            if missing.mean() <= self.settings["max_missing_ratio"]:
                prepared = normalize(samples, missing, self.stats, self.settings["use_mask"])
                windows.append((time_ms, torch.from_numpy(prepared)))
        return windows


def print_prediction_shares(rows: pd.DataFrame, labels: dict, name: str) -> None:
    """파일 전체 윈도우의 동작별 예측 비율과 가장 많이 분류된 최종 동작을 출력한다."""
    counts = rows["prediction"].value_counts().reindex(sorted(labels), fill_value=0)
    total = int(counts.sum())
    print(f"\n[예측 비율] {name} · 윈도우 {total}개 (해당 동작으로 분류한 윈도우 수 / 전체 윈도우 수)")
    width = max(len(f"{k} {v}") for k, v in labels.items())
    for label, count in counts.items():
        print(f"  {f'{label} {labels[label]}':<{width}}  {count:>5}개  {count / total:>6.1%}")
    # 가장 많이 분류된 동작이 최종 결과. 개수가 같으면 확률 합이 큰 동작을 고른다.
    tied = counts[counts == counts.max()].index
    final = max(tied, key=lambda k: rows[f"prob_{k}"].sum())
    print(f"\n[최종 분류] {final} {labels[final]} ({counts[final] / total:.1%})")


def main() -> None:
    args = arguments("inference")
    config = load_config(args.config)
    apply_input_options(config, args.input, args.normalization)
    device = device_for(config["experiment"]["device"])
    checkpoint = checkpoint_for(config, "inference", args.checkpoint)
    state, model = restore(checkpoint, config, device)
    print(f"입력 {input_name(config['preprocessing'])} · 추론 모델 {checkpoint}", flush=True)
    path = rooted(args.csv)
    settings = state["config"]["preprocessing"]
    meta = {"file": path.name, "subject": path.parent.name, "trial": path.stem}
    trial = process(path, settings, config["label_mapping"], meta, require_labels=False)
    dataset = WindowDataset([trial], settings, config["label_mapping"], state["stats"])
    if len(dataset) == 0:
        print(f"{path.name}: 분류할 윈도우가 없습니다. 녹화 길이와 결측 구간을 확인하세요.")
        return
    rows = predict_windows(model, dataset, state, device, 1)
    print_prediction_shares(rows, state["config"]["labels"], path.name)


if __name__ == "__main__":
    main()
