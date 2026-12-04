"""학습 시 저장한 설정과 모델로 독립된 라벨 CSV를 평가한다."""
from pathlib import Path
from unicodedata import combining, east_asian_width

import pandas as pd
import yaml

from dataset import WindowDataset, discover, trials_for
from experiment import (
    apply_input_options, arguments, checkpoint_for, device_for, input_name,
    load_config, restore, rooted, run_id, write_json,
)
from inference import predict_windows
from utils.metrics import scores
from utils.visualization import evaluation_charts


def check_protocol(records: dict, split: dict, protocol: str) -> None:
    """원시 신호 중복, 교차 피험자 및 동일인 재착용 실험 조건을 검사한다."""
    previous = split["records"]
    used = {r["signal_hash"] for r in previous.values()}
    for key, info in records.items():
        if info["signal_hash"] in used:
            raise ValueError(f"{key}: Train/Validation과 동일한 원본 측정")
        same = [r for r in previous.values() if r["subject"] == info["subject"]]
        if protocol == "cross_subject" and same:
            raise ValueError(f"{key}: 학습/검증 피험자와 중복")
        if protocol == "rewear":
            seen_in_train = any(previous[k]["subject"] == info["subject"] for k in split["train"])
            if (not seen_in_train or not info["session"]
                    or any(r["session"] in (None, info["session"]) for r in same)):
                raise ValueError(f"{key}: 같은 학습 피험자와 독립된 재착용 세션 필요")


def report(rows: pd.DataFrame, config: dict) -> tuple:
    """원본 라벨에서 지표 함수의 인덱스로 변환한다."""
    mapping = config["label_mapping"]
    target = rows.ground_truth.map(mapping).to_numpy()
    prediction = rows.prediction.map(mapping).to_numpy()
    return scores(target, prediction, config)


def file_prediction_shares(rows: pd.DataFrame, records: dict, labels: dict) -> pd.DataFrame:
    """파일별 유효 윈도우의 최종 예측을 집계해 클래스별 백분율을 구한다."""
    counts = pd.crosstab(rows["file"], rows["prediction"])
    metadata = pd.DataFrame(records.values()).set_index("file")
    counts = counts.reindex(index=metadata.index, columns=sorted(labels), fill_value=0)
    totals = counts.sum(axis=1)

    summary = metadata[["subject", "trial"]].copy()
    summary["ground_truth"] = metadata["labels"].map(
        lambda ids: ", ".join(labels[label] for label in ids)
    )
    summary["windows"] = totals
    for label in sorted(labels):
        # 유효 윈도우가 없는 파일은 0%와 구분해 빈 값으로 저장한다.
        summary[f"{labels[label]} (%)"] = counts[label] * 100 / totals.where(totals > 0)
    return summary.reset_index()


def display_width(text: str) -> int:
    """한글·전각 문자는 두 칸, 결합 문자는 0칸으로 센다."""
    return sum(2 if east_asian_width(char) in ("W", "F") else 1
               for char in text if not combining(char))


def print_file_shares(summary: pd.DataFrame, labels: dict) -> None:
    """좁은 터미널에서도 한 파일의 정답과 다섯 예측 비율을 함께 표시한다."""
    print("\n[파일별 예측 비율] 해당 동작으로 분류한 윈도우 수 / 파일의 평가 윈도우 수")
    columns = {f"{labels[k]} (%)": f"{k}(%)" for k in sorted(labels)}
    print("  " + " · ".join(f"{k} = {labels[k]}" for k in sorted(labels)))
    for subject, files in summary.groupby("subject"):
        print(f"  피험자 {subject}")
        rows = [["파일", "정답 동작", "윈도우", *columns.values()]]
        for _, file in files.iterrows():
            ratios = [f"{file[k]:.1f}" if pd.notna(file[k]) else "-" for k in columns]
            rows.append([Path(file["file"]).name, file["ground_truth"],
                         str(file["windows"]), *ratios])

        widths = [max(map(display_width, column)) for column in zip(*rows)]
        for index, row in enumerate(rows):
            cells = []
            for col, value in enumerate(row):
                padding = " " * (widths[col] - display_width(value))
                cells.append(value + padding if col < 2 else padding + value)
            print(" | ".join(cells))
            if index == 0:
                print("-+-".join("-" * width for width in widths))


def evaluate(config: dict, checkpoint: str) -> pd.DataFrame:
    device = device_for(config["experiment"]["device"])
    state, model = restore(checkpoint, config, device)
    print(f"입력 {input_name(config['preprocessing'])} · 평가 모델 {checkpoint}", flush=True)
    records = discover(config, "test")
    check_protocol(records, state["split"], config["evaluation"]["protocol"])
    trials = trials_for(config, "test", records, list(records))
    dataset = WindowDataset(
        trials, state["config"]["preprocessing"], config["label_mapping"], state["stats"],
    )
    rows = predict_windows(model, dataset, state, device, config["training"]["batch_size"])

    result = rooted(config["output"]["result_dir"]) / state["run_id"]
    folder = result / "evaluation" / run_id("test")
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "test_split.json", records)
    write_json(folder / "test_counts.json", dataset.reports)
    resolved = yaml.safe_dump(config, allow_unicode=True)
    (folder / "config.yaml").write_text(resolved, encoding="utf-8")
    write_json(folder / "checkpoint.json", {
        "path": str(rooted(checkpoint)), "epoch": state["epoch"],
    })
    rows.to_csv(folder / "predictions.csv", index=False)
    metrics, classes, matrix = report(rows, config)
    pd.DataFrame([metrics]).to_csv(folder / "metrics.csv", index=False)
    classes.to_csv(folder / "class_metrics.csv", index=False)
    correct = int(rows["prediction"].eq(rows["ground_truth"]).sum())
    print(f"[전체 테스트 성능] CSV {len(records)}개 · 윈도우 {len(rows)}개")
    print(f"  정확도 {metrics['accuracy']:.2%} ({correct}/{len(rows)})"
          f" · 균형 정확도 {metrics['balanced_accuracy']:.2%}")
    print(f"  Macro F1 {metrics['macro_f1']:.4f} · Weighted F1 {metrics['weighted_f1']:.4f}")
    print("\n[동작별 성능]")
    print(classes.to_string(index=False, float_format="{:.3f}".format))
    shares = file_prediction_shares(rows, records, config["labels"])
    share_path = folder / "file_prediction_percentages.csv"
    shares.to_csv(share_path, index=False, encoding="utf-8-sig")
    print_file_shares(shares, config["labels"])
    subjects = None
    for keys in (["subject"], ["subject", "trial"]):
        summaries = []
        grouping = keys[0] if len(keys) == 1 else keys
        for _, part in rows.groupby(grouping):
            group, _, _ = report(part, config)
            summaries.append({**part.iloc[0][keys].to_dict(), "windows": len(part), **group})
        table = pd.DataFrame(summaries)
        name = keys[-1]
        table.to_csv(folder / f"{name}_metrics.csv", index=False)
        if name == "subject":
            subjects = table
            print("\n[피험자별 성능]")
            print(table[["subject", "windows", "accuracy", "macro_f1"]].to_string(
                index=False, float_format="{:.3f}".format,
            ))
    if config["output"]["plots"]:
        evaluation_charts(folder, classes, matrix, subjects, rows)
    print("\n파일별 예측 비율 저장:", share_path)
    return rows


def main() -> None:
    args = arguments("evaluate")
    config = load_config(args.config)
    apply_input_options(config, args.input, args.normalization)
    evaluate(config, checkpoint_for(config, "evaluation", args.checkpoint))


if __name__ == "__main__":
    main()
