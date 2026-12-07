"""합성 Trial로 누출, 회전 불변성, 온라인 동등성과 공개 진입점을 검증한다."""
import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from dataset import WindowDataset, discover, fit_stats, split_records
from evaluate import check_protocol, evaluate, file_prediction_shares
from experiment import apply_input_options, checkpoint_for, load_config, restore
from inference import WindowBuffer, main as infer
from models import MODELS
from preprocessing import SignalStream, Trial, process, project, raw_columns, read_csv
from train import train


def synthetic(settings: dict, seed: int) -> pd.DataFrame:
    """연속된 5개 동작 및 주기적 결측이 있는 결정적 측정 예시."""
    rng = np.random.default_rng(seed)
    time = np.arange(0, 25000, 50)
    columns = raw_columns(settings)
    frame = pd.DataFrame(rng.normal(0, 0.02, (len(time), len(columns))), columns=columns)
    frame["time_ms"] = time
    frame["label"] = 1 + time // 5000
    for name in ("bno", "i1", "i2"):
        frame[name + "_az"] += 1
        frame[name + "_gz"] += 10 * frame.label
    return frame.drop(index=[21, 22, 23])


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = load_config("configs/config.yaml")
        self.config["experiment"]["device"] = "cpu"
        self.config["training"].update(epochs=1, batch_size=32)
        for key in ("checkpoint_dir", "log_dir", "result_dir"):
            self.config["output"][key] = str(self.root / key)
        for role in ("train", "test"):
            self.config["data"][role + "_dir"] = str(self.root / role)
            self.config["data"][role + "_subjects"] = "all"
        self.settings = self.config["preprocessing"]
        self.mapping = self.config["label_mapping"]
        self.frame = synthetic(self.settings, 4)
        self.path = self.root / "trial.csv"
        self.frame.to_csv(self.path, index=False)
        self.meta = {"file": "trial.csv", "subject": "subjectA", "trial": "trial"}

    def test_window_exclusion_summary(self):
        settings = dict(self.settings, sampling_rate=4, duration=1, stride=1,
                        max_missing_ratio=0.5, label_method="pure")
        # 결측이 정확히 절반이면 사용한다. 결측과 혼합 라벨이 겹치면 한 번만 센다.
        trial = Trial(
            time=np.arange(14) * 250, x=np.ones((14, 1)),
            missing=np.array([1, 1, 0, 0, 1, 1, 1, 0] + [0] * 6, dtype=bool),
            segment=np.array([1] * 12 + [2] * 2),
            label=np.array([1] * 5 + [2] * 4 + [3] * 5), meta=self.meta,
        )
        dataset = WindowDataset([trial], settings, self.mapping, {"mean": [0], "std": [1]})
        summary = dataset.summary(settings)
        self.assertIn("후보 3개 → 사용 1개, 제외 2개", summary)
        self.assertIn("결측 비율 50% 초과 1개", summary)
        self.assertIn("여러 동작 라벨이 섞임 1개", summary)
        self.assertIn("후보를 만들지 못한 기록 구간 1개", summary)

    def test_raw_rows_and_normalization(self):
        # 격자와 다른 시각의 측정 및 긴 중단 구간도 포함한다.
        self.frame["time_ms"] += np.arange(len(self.frame)) % 3
        self.frame.loc[self.frame.time_ms > 14000, "time_ms"] += 700
        self.frame.to_csv(self.path, index=False)
        raw = self.frame[raw_columns(self.settings)].to_numpy(dtype=np.float32)
        for normalization in (None, "zscore"):
            apply_input_options(self.config, "raw", normalization)
            trial = process(self.path, self.settings, self.mapping, self.meta)
            np.testing.assert_array_equal(trial.x, raw)
            np.testing.assert_array_equal(trial.time, self.frame.time_ms)
            self.assertFalse(trial.missing.any())
            stats = fit_stats([trial], self.settings)
            data = WindowDataset([trial], self.settings, self.mapping, stats)
            buffer = WindowBuffer({"config": self.config, "window_size": 60, "stats": stats})
            online = [entry for row in self.frame.to_dict("records") for entry in buffer.push(row)]
            self.assertGreater(len(data), 0)
            self.assertEqual(len(data), len(online))
            for i, (deadline, wave) in enumerate(online):
                end = np.searchsorted(trial.time, deadline, side="right")
                expected = raw[end-60:end]
                if normalization == "zscore":
                    expected = (expected - raw.mean(0, dtype=float)) / raw.std(0, dtype=float)
                np.testing.assert_allclose(data[i][0], expected, atol=1e-6)
                torch.testing.assert_close(wave, data[i][0], atol=2e-5, rtol=1e-5)
                self.assertEqual(data.metadata[i]["end_ms"], deadline)
                self.assertEqual(trial.segment[end-60], trial.segment[end-1])

    def test_latest_checkpoint_matches_input(self):
        cfg = self.config
        for name, input_mode, norm in (("processed", "processed", "zscore"),
                                       ("raw", "raw", None), ("raw_zscore", "raw", "zscore")):
            apply_input_options(cfg, input_mode, norm)
            result = Path(cfg["output"]["result_dir"]) / name
            folder = Path(cfg["output"]["checkpoint_dir"]) / name
            result.mkdir(parents=True)
            folder.mkdir(parents=True)
            (result / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
            (folder / "best.pth").touch()
        for mode, norm, expected in (("raw", None, "raw"), ("raw", "zscore", "raw_zscore"),
                                     ("processed", "zscore", "processed")):
            apply_input_options(cfg, mode, norm)
            chosen = checkpoint_for(cfg, "evaluation", None)
            self.assertEqual(Path(chosen).parent.name, expected)
        apply_input_options(cfg, "processed", "none")
        with self.assertRaisesRegex(ValueError, "학습 모델이 없습니다"):
            checkpoint_for(cfg, "evaluation", None)

    def test_file_prediction_shares(self):
        files = ["subject001/A.csv", "subject002/A.csv", "subject002/B.csv"]
        records = {
            path: {"subject": path.split("/")[0], "file": path, "trial": Path(path).stem,
                   "labels": [5]}
            for path in files
        }
        predictions = pd.DataFrame({
            "file": [files[0]] * 4 + [files[1]], "prediction": [5, 5, 5, 1, 2],
        })
        table = file_prediction_shares(predictions, records, self.config["labels"])
        self.assertEqual(table.windows.tolist(), [4, 1, 0])
        pct = table.filter(like="(%)")
        np.testing.assert_allclose(pct.iloc[0], [25, 0, 0, 0, 75])
        np.testing.assert_allclose(pct.iloc[1], [0, 100, 0, 0, 0])
        self.assertTrue(pct.iloc[2].isna().all())

    def test_rotation_and_calibration(self):
        up = np.array([0., 0., 1.])
        vector = np.array([1., 2., -3.])
        rot, _ = np.linalg.qr(np.random.default_rng(42).normal(size=(3, 3)))
        np.testing.assert_allclose(project(vector, up), project(rot @ vector, rot @ up))
        self.assertEqual(project(vector, up)[1], -3)
        stream = SignalStream(dict(self.settings, bias_correction=True))
        sample = np.tile([0., 0., 1., 1., -2., 3.], (3, 1))
        for t in range(0, 2150, 50):
            points = stream.push(t, sample)
        np.testing.assert_allclose(stream.bias, sample[:, 3:])
        self.assertTrue(stream.calibration["bno"]["applied"])
        self.assertEqual(points[-1][1][4], 0)

    def test_waveforms_masks_cache_and_buffer(self):
        ids = None
        for kind, channels in (("xyz", 18), ("magnitude", 6), ("gravity_based", 18), ("combined", 36)):
            p = dict(self.settings, features=kind, use_mask=True)
            cache = self.root / "processed"
            trial = process(self.path, p, self.mapping, self.meta, cache)
            again = process(self.path, p, self.mapping, self.meta, cache)
            np.testing.assert_array_equal(trial.x, again.x)
            self.assertEqual(trial.x.shape[1], channels)
            self.assertEqual(trial.missing.sum(), 3)
            stats = fit_stats([trial], p)
            np.testing.assert_allclose(stats["mean"], trial.x[~trial.missing].mean(0, dtype=float))
            data = WindowDataset([trial], p, self.mapping, stats)
            current = [item["window_id"] for item in data.metadata]
            if ids is not None:
                self.assertEqual(ids, current)
            ids = current
            buffer = WindowBuffer({"config": {"preprocessing": p}, "window_size": 60, "stats": stats})
            online = []
            for row in self.frame.to_dict("records"):
                online.extend(buffer.push(row))
            self.assertEqual(len(data), len(online))
            for i, (time_ms, x) in enumerate(online):
                self.assertEqual(x.shape, (60, channels + 1))
                self.assertEqual(time_ms, data.metadata[i]["end_ms"])
                torch.testing.assert_close(x, data[i][0], atol=2e-4, rtol=1e-5)
        changed = dict(self.settings, sensors=["i2"], channels=["i2_gyro_vertical"])
        self.assertEqual(process(self.path, changed, self.mapping, self.meta).x.shape[1], 1)

    def test_gravity_uses_timestamped_observations(self):
        # 20ms와 80ms는 출력 격자 사이의 실측. 50ms 방향에 80ms 값이 새면 안 된다.
        for method in ("raw_moving_average", "raw_exponential"):
            with self.subTest(method=method):
                settings = dict(self.settings, gravity_method=method)
                stream = SignalStream(settings)
                stream.trace = []
                samples = np.zeros((3, 6))
                samples[:, 2] = 1
                for stamp, x in [(0, 0), (20, 2), (80, 4), (250, 8)]:
                    samples[:, 0] = x
                    stream.push(stamp, samples.copy())
                trace = {t: (up, mask) for t, _, up, _, mask in stream.trace}
                if method == "raw_moving_average":
                    past_x, end_x = 1, 3.5
                else:
                    past_x = 2 * (1 - np.exp(-2 * 20 / 1000))
                    before_gap = past_x + (4 - past_x) * (1 - np.exp(-2 * 60 / 1000))
                    end_x = before_gap + (8 - before_gap) * (1 - np.exp(-2 * 170 / 1000))
                for t, expected in [(50, past_x), (250, end_x)]:
                    direction = np.array([expected, 0, 1])
                    np.testing.assert_allclose(trace[t][0], direction / np.linalg.norm(direction))
                for t in (100, 150, 200):
                    self.assertTrue(trace[t][1])
                # 실제 구간 경계에서는 이전 자세를 이어가지 않는다.
                samples[:, 0] = 0
                stream.push(750, samples)
                np.testing.assert_allclose(stream.trace[-1][2], [0, 0, 1])

    def test_gravity_expires_old_raw_samples(self):
        stream = SignalStream(dict(self.settings, gravity_method="raw_moving_average",
                                   gravity_seconds=0.1))
        stream.trace = []
        samples = np.zeros((3, 6))
        samples[:, 2] = 1
        for stamp, x in [(0, 10), (20, 4), (80, 2), (150, 0)]:
            samples[:, 0] = x
            stream.push(stamp, samples.copy())
        # 100ms 격자에서는 0ms가 만료되고 20, 80ms 두 측정만 남는다.
        up = {t: u for t, _, u, _, _ in stream.trace}
        np.testing.assert_allclose(up[100], np.array([3, 0, 1]) / np.sqrt(10))
        np.testing.assert_allclose(up[150], np.array([1, 0, 1]) / np.sqrt(2))

    def test_invalid_input_and_gaps(self):
        for col, value in (("time_ms", 0), ("label", 0), ("bno_ax", np.inf)):
            frame = self.frame.copy()
            frame.loc[1, col] = value
            frame.to_csv(self.path, index=False)
            with self.assertRaisesRegex(ValueError, "trial.csv"):
                read_csv(self.path, self.settings, self.mapping, True)
        frame = self.frame.copy()
        frame.loc[frame.time_ms >= 5000, "time_ms"] += 2000
        frame.to_csv(self.path, index=False)
        trial = process(self.path, self.settings, self.mapping, self.meta)
        self.assertEqual(len(np.unique(trial.segment)), 2)
        stats = fit_stats([trial], self.settings)
        for method in ("last", "pure", "majority"):
            data = WindowDataset([trial], dict(self.settings, label_method=method), self.mapping, stats)
            for i, meta in enumerate(data.metadata):
                self.assertFalse(meta["start_ms"] < 5000 < meta["end_ms"])
                self.assertEqual(data[i][1], self.mapping[meta["ground_truth"]])

    def test_registry_training_evaluation_resume_and_inference(self):
        class Tiny(nn.Module):
            def __init__(self, input_channels, window_size, num_classes):
                super().__init__()
                self.head = nn.Linear(input_channels, num_classes)

            def forward(self, x):
                return self.head(x.mean(dim=1))

        cfg = self.config
        cfg["model"] = {"name": "tiny", "params": {}}
        for i, role in enumerate(("train", "train", "test")):
            base = self.root / role
            if role == "test":
                base = base / "raw"
            folder = base / f"subject00{i}"
            folder.mkdir(parents=True)
            synthetic(self.settings, i).to_csv(folder / "T.csv", index=False)
        records = discover(cfg, "train")
        for group in ("subject", "trial"):
            cfg["data"]["validation"]["split_by"] = group
            split = split_records(discover(cfg, "train"), cfg)
            self.assertFalse(set(split["train"]) & set(split["validation"]))
        with self.assertRaisesRegex(ValueError, "동일한 원본"):
            check_protocol(records, {"records": records}, "independent_files")

        cfg["output"]["preview_file"] = split["train"][0] + ".csv"
        with patch.dict(MODELS, tiny=Tiny), contextlib.redirect_stdout(io.StringIO()) as output:
            folder = train(cfg)
            state, _ = restore(str(folder / "best.pth"), cfg, torch.device("cpu"))
            self.assertEqual(state["input_channels"], 18)
            first_result = Path(cfg["output"]["result_dir"]) / folder.name
            cfg["data"]["validation"]["manifest"] = str(first_result / "dataset_split.json")
            train_root = Path(cfg["data"]["train_dir"])
            for path in train_root.glob("subject*/*.csv"):
                moved = train_root / "raw" / path.relative_to(train_root)
                moved.parent.mkdir(parents=True, exist_ok=True)
                path.rename(moved)
            cfg["training"].update(epochs=2, resume_path=str(folder / "last.pth"))
            resumed = train(cfg)
            new_result = first_result.parent / resumed.name
            before = json.loads((first_result / "train_counts.json").read_text(encoding="utf-8"))
            after = json.loads((new_result / "train_counts.json").read_text(encoding="utf-8"))
            self.assertEqual([r["accepted"] for r in before], [r["accepted"] for r in after])
            self.assertTrue(all(r["file"].startswith("raw/") for r in after))
            altered = copy.deepcopy(discover(cfg, "train"))
            altered[split["train"][0]]["sha256"] = "changed"
            with self.assertRaisesRegex(ValueError, "불일치"):
                split_records(altered, cfg)
            checkpoint = str(resumed / "last.pth")
            state, _ = restore(checkpoint, cfg, torch.device("cpu"))
            self.assertEqual(state["epoch"], 2)
            rows = evaluate(cfg, checkpoint)
            np.testing.assert_allclose(rows.filter(regex="^prob_").sum(1), 1, atol=1e-6)
            self.assertTrue(list(self.root.rglob("normalized_confusion_matrix.png")))
            self.assertTrue(list(self.root.rglob("preprocessing.png")))
            config_path = self.root / "config.yaml"
            config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            self.frame.drop(columns="label").to_csv(self.path, index=False)
            with patch("sys.argv", ["inference.py", "--config", str(config_path), "--csv",
                                    str(self.path), "--checkpoint", checkpoint]):
                infer()
            self.assertIn("[최종 분류]", output.getvalue())
            self.assertFalse(list(self.root.glob("result_dir/*/inference*")))


if __name__ == "__main__":
    unittest.main()
