"""화면 없는 환경에서도 PNG를 저장하는 시각화 함수."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def training_curves(log: pd.DataFrame, folder: Path) -> None:
    """에폭별 로그에서 학습 및 검증 곡선을 저장한다."""
    for metric in ("loss", "accuracy", "macro_f1", "learning_rate"):
        columns = [k for k in (metric, "train_" + metric, "val_" + metric) if k in log]
        ax = log.plot(x="epoch", y=columns, marker=".")
        save(ax.figure, folder / f"{metric}_curve.png")


def evaluation_charts(folder: Path, classes: pd.DataFrame, matrix: np.ndarray,
                      subjects: pd.DataFrame, predictions: pd.DataFrame) -> None:
    """혼동, 클래스/피험자별 지표 및 동일 시각의 정답과 확률을 표시한다."""
    names = [f"{r.label}. {r.class_name}" for r in classes.itertuples()]
    for normalized in (False, True):
        values = matrix
        filename = "confusion_matrix.png"
        if normalized:
            values = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
            filename = "normalized_confusion_matrix.png"
        fig, ax = plt.subplots(figsize=(7, 5))
        image = ax.imshow(values, cmap="Blues")
        fig.colorbar(image, ax=ax)
        ax.set(xticks=range(5), yticks=range(5), xlabel="Prediction", ylabel="Ground truth")
        ax.set_xticklabels(names, rotation=35, ha="right")
        ax.set_yticklabels(names)
        for (row, col), value in np.ndenumerate(values):
            ax.text(col, row, f"{value:.2f}" if normalized else str(value), ha="center")
        save(fig, folder / filename)
    ax = classes.plot.bar(x="class_name", y=["precision", "recall", "f1"])
    save(ax.figure, folder / "class_metrics.png")
    ax = subjects.plot.bar(x="subject", y=["accuracy", "macro_f1"])
    save(ax.figure, folder / "subject_metrics.png")
    for (subject, trial), part in predictions.groupby(["subject", "trial"]):
        fig, axes = plt.subplots(2, 1, sharex=True)
        part.plot(x="end_ms", y=["ground_truth", "prediction"], drawstyle="steps-post", ax=axes[0])
        part.plot(x="end_ms", y=list(part.filter(regex="^prob_")), ax=axes[1])
        axes[0].set_yticks(classes.label, labels=names)
        save(fig, folder / "timelines" / f"{subject}_{trial}.png")


def preview(path: Path, settings: dict, mapping: dict, stats: dict,
            metadata: list, output: Path) -> None:
    """선택된 Train 파일의 첫 센서에서 전처리 과정을 확인한다."""
    from dataset import normalize
    from preprocessing import SignalStream, process, raw_columns, read_csv, sensors

    if settings["features"] == "raw_xyz":
        trial = process(path, settings, mapping, {"file": path.name})
        wave = normalize(trial.x, trial.missing, stats, False)
        fig, axes = plt.subplots(2, 1, sharex=True)
        axes[0].plot(trial.time, trial.x[:, 0])
        axes[0].set_ylabel(trial.meta["features"][0])
        axes[1].plot(trial.time, wave[:, 0])
        axes[1].set(xlabel="time (ms)", ylabel="Model input")
        for item in metadata:
            axes[1].axvspan(item["start_ms"], item["last_sample_ms"], alpha=0.035)
        save(fig, output)
        return

    frame = read_csv(path, settings, mapping, True)
    view = dict(settings, channels="all", features="gravity_based")
    stream = SignalStream(view)
    trace = []
    stream.trace = trace
    values = frame[raw_columns(settings)].to_numpy().reshape(len(frame), -1, 6)
    for time, row in zip(frame.time_ms, values):
        stream.push(time, row)
    if not trace:
        raise ValueError(f"전처리 미리보기 샘플 없음: {path}")
    times, raw, up, features, mask = map(np.asarray, zip(*trace))
    fig, axes = plt.subplots(6, 1, sharex=True, figsize=(11, 12))
    axes[0].plot(frame.time_ms, values[:, 0, :3])
    axes[0].set_ylabel("Raw XYZ (g)")
    axes[1].plot(times, raw)
    axes[1].set_ylabel("Resampled XYZ")
    axes[2].plot(times, up)
    axes[2].set_ylabel("Up XYZ")
    axes[3].plot(times, features[:, :3])
    axes[3].set_ylabel("Acc features")
    trial = process(path, settings, mapping, {"file": path.name})
    z = normalize(trial.x, trial.missing, stats, False)
    axes[4].plot(trial.time, trial.x[:, 0], label="before")
    axes[4].plot(trial.time, z[:, 0], label="after")
    axes[4].legend()
    axes[5].plot(times, mask, label="missing")
    for item in metadata:
        axes[5].axvspan(item["start_ms"], item["end_ms"], alpha=0.035)
    axes[5].set(xlabel="time (ms)", ylabel="Missing / windows")
    fig.suptitle(f"{path.name} / {sensors(settings)[0]}")
    save(fig, output)
