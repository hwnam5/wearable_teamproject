"""고정된 다섯 클래스 순서로 혼동 행렬과 분류 지표를 계산한다."""
import numpy as np
import pandas as pd


def scores(target: np.ndarray, prediction: np.ndarray, config: dict) -> tuple:
    """0~4 인덱스를 받아 전체 지표, 원본 라벨별 표, 혼동 행렬을 반환한다."""
    matrix = np.zeros((5, 5), dtype=int)
    np.add.at(matrix, (target, prediction), 1)
    support = matrix.sum(axis=1)
    actual = support > 0
    hits = matrix.diagonal()
    precision = hits / np.maximum(matrix.sum(axis=0), 1)
    recall = hits / np.maximum(support, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    original = sorted(config["labels"], key=config["label_mapping"].get)
    table = pd.DataFrame({
        "label": original, "class_name": [config["labels"][k] for k in original],
        "support": support, "precision": precision, "recall": recall, "f1": f1,
    })
    metrics = {
        "accuracy": hits.sum() / support.sum(), "balanced_accuracy": recall[actual].mean(),
        "macro_f1": f1.mean(), "weighted_f1": np.average(f1, weights=support),
    }
    for a, b in ((1, 2), (2, 1), (3, 4), (4, 3)):
        index = config["label_mapping"]
        metrics[f"errors_{a}_to_{b}"] = matrix[index[a], index[b]]
    return metrics, table, matrix
