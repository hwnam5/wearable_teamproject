"""한 Trial 안에서만 리샘플링하고 정규화 전 특징을 NPZ로 캐시한다."""
import hashlib
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

SENSORS = ("bno", "i1", "i2")


def preprocessing_version(settings: dict) -> int:
    """기존 격자 기반 방식의 캐시와 체크포인트는 버전 1로 유지한다."""
    return 2 if settings["gravity_method"].startswith("raw_") else 1


def sensors(settings: dict) -> list[str]:
    """설정 순서대로 센서를 반환한다."""
    chosen = settings["sensors"]
    if chosen == "all":
        return list(SENSORS)
    if (not isinstance(chosen, list) or not chosen or len(set(chosen)) != len(chosen)
            or not set(chosen).issubset(SENSORS)):
        raise ValueError(f"센서 선택 오류: {chosen}, 가능: {SENSORS}")
    return chosen


def raw_columns(settings: dict) -> list[str]:
    """펌웨어 순서의 가속도(g), 각속도(dps) 열 이름."""
    return [f"{s}_{k}{axis}" for s in sensors(settings)
            for k in ("a", "g") for axis in "xyz"]


def feature_names(settings: dict) -> tuple[list[str], list[int]]:
    """
    전체 변환 결과에서 사용할 채널 이름과 열 번호를 결정한다
    config.yaml의 sensors, features, channels 설정에 따라 결정
    아래 예시는 sensors: [bno, i1, i2], channels: all 기준
    이름 순서: 센서(bno -> i1 -> i2) -> 가속도 -> 자이로

    features : xyz 인 경우 (raw_xyz도 같음) -> 18개
    - 의미 : 센서가 측정한 x, y, z 축 값 그대로 (raw_xyz는 원본 행, xyz는 20 Hz 격자에 맞춘 값)
    - names : bno_ax, bno_ay, bno_az, bno_gx, bno_gy, bno_gz,
              i1_ax ... i1_gz, i2_ax ... i2_gz
    - indices : 0 ~ 17

    features : magnitude 인 경우 -> 6개
    - 의미 : 벡터 크기 sqrt(x^2 + y^2 + z^2)만 사용, 착용 방향이 달라져도 값이 같음
    - names :bno_acc_magnitude, bno_gyro_magnitude,
              i1_acc_magnitude, i1_gyro_magnitude,
              i2_acc_magnitude, i2_gyro_magnitude
    - indices : 0 ~ 5

    features : gravity_based 인 경우 -> 18개
    - 의미 : 최근 가속도 평균으로 추정한 중력(수직) 방향 기준으로 크기, 수직 성분, 수평 성분으로 나눈 값
    - names :bno_acc_magnitude, bno_acc_vertical, bno_acc_horizontal,
              bno_gyro_magnitude, bno_gyro_vertical, bno_gyro_horizontal,
              i1_... , i2_... (같은 패턴)
    - indices : 0 ~ 17

    features : combined 인 경우 -> 36개
    - 의미 : xyz와 gravity_based를 함께 사용
    - names :bno_ax, bno_ay, bno_az, bno_acc_magnitude, bno_acc_vertical, bno_acc_horizontal,
              bno_gx, bno_gy, bno_gz, bno_gyro_magnitude, bno_gyro_vertical, bno_gyro_horizontal,
              i1_... , i2_... (같은 패턴)
    - indices : 0 ~ 35

    channels에 일부만 적으면 names는 적은 순서대로 반환되고,
    indices는 전체 이름 목록에서 각 이름의 위치가 된다
    예) gravity_based + channels: [i1_acc_vertical, bno_gyro_magnitude]
        -> names: [i1_acc_vertical, bno_gyro_magnitude], indices: [7, 3]
    """

    kind = settings["features"]
    if kind == "raw_xyz":
        kind = "xyz"
    
    names = []
    for sensor in sensors(settings):
        for short, quantity in (("a", "acc"), ("g", "gyro")):
            # kind : xyz or combined 인 경우
            # 축 이름 3개 추가 (예: bno_ax, bno_ay, bno_az / bno_gx, bno_gy, bno_gz)
            if kind in ("xyz", "combined"):
                names.extend(f"{sensor}_{short}{axis}" for axis in "xyz")
            # kind != "xyz" 인 경우
            # suffixes : magnitude
            if kind != "xyz":
                suffixes = ["magnitude"]
                # kind != "xyz" and kind != "magnitude" 인 경우
                # suffixes : vertical, horizontal
                if kind != "magnitude":
                    suffixes += ["vertical", "horizontal"]
                names.extend(f"{sensor}_{quantity}_{suffix}" for suffix in suffixes)

    # channels : all 또는 선택된 채널 이름 리스트
    # all 이면 names 리스트 그대로 사용
    selected = settings["channels"]
    if selected == "all":
        selected = names

    if (not isinstance(selected, list)
        or not selected
        or len(set(selected)) != len(selected)
        or not set(selected).issubset(names)):
        raise ValueError(f"채널 설정 오류. 선택 가능: {names}")

    return list(selected), [names.index(name) for name in selected]


def read_csv(path: Path, settings: dict, mapping: dict,
             require_labels: bool) -> pd.DataFrame:
    """헤더 주석을 건너뛰고 시간, 센서 및 범주형 원본 라벨을 검증한다."""
    frame = pd.read_csv(path, comment="#")
    columns = ["time_ms", *raw_columns(settings)]
    if require_labels or "label" in frame:
        columns.append("label")
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"{path}: 누락 열 {sorted(missing)}")
    frame = frame[columns]
    if "label" in frame:
        invalid = set(frame.label).difference(mapping)
        if invalid:
            raise ValueError(f"{path}: 정의되지 않은 label {invalid}")
    try:
        numeric = frame.to_numpy(dtype=float)
    except (ValueError, TypeError) as error:
        raise ValueError(f"{path}: 숫자로 읽을 수 없는 센서값 또는 시각") from error
    if frame.empty or not np.isfinite(numeric).all():
        raise ValueError(f"{path}: 빈 데이터 또는 NaN/Inf")
    if (np.diff(frame.time_ms) <= 0).any():
        raise ValueError(f"{path}: 시간 역순 또는 중복 time_ms")
    return frame


def project(vector: np.ndarray, up: np.ndarray) -> list[float]:
    """회전 방향 구분을 위해 수직 성분의 부호를 유지한다."""
    vertical = float(vector @ up)
    return [np.linalg.norm(vector), vertical, np.linalg.norm(vector - vertical * up)]


class SignalStream:
    """원본 행을 순서대로 받아 준비된 격자점만 반환하는 공통 전처리기."""

    def __init__(self, settings: dict):
        self.settings = settings
        self.names, self.indices = feature_names(settings)
        self.step = 1000 / settings["sampling_rate"]
        length = max(1, round(settings["gravity_seconds"] * settings["sampling_rate"]))
        self.history = deque(maxlen=length)
        self.raw_gravity = settings["gravity_method"].startswith("raw_")
        self.gravity_ms = 1000 * settings["gravity_seconds"]
        self.raw_history = deque()
        self.raw_sum = np.zeros((len(sensors(settings)), 3))
        self.smoothed = None
        self.previous = None
        self.origin = None
        self.tick = 0
        self.segment = 0
        self.calibrated = not settings["bias_correction"]
        self.prefix = []
        self.bias = np.zeros((len(sensors(settings)), 3))
        self.calibration = {}
        self.last_time = None
        self.trace = None

    def calibrate(self, time: float, values: np.ndarray) -> bool:
        """미리 확보한 시작 정지 구간만 검사하고 그 구간은 분류에서 제외한다."""
        if self.calibrated:
            return True
        self.prefix.append((time, values.copy()))
        start = self.prefix[0][0]
        if time - start < 1000 * self.settings["calibration_seconds"]:
            return False

        times, measurements = zip(*self.prefix)
        samples = np.asarray(measurements)
        coverage = len(samples) >= 5 and max(np.diff(times)) < self.settings["segment_gap_ms"]
        for i, name in enumerate(sensors(self.settings)):
            acc = samples[:, i, :3]
            gyro = samples[:, i, 3:]
            stable = (coverage and np.abs(np.linalg.norm(acc, axis=1) - 1).max() < 0.1
                      and np.std(acc, axis=0).max() < 0.025
                      and np.linalg.norm(gyro, axis=1).max() < 15
                      and np.std(gyro, axis=0).max() < 2)
            if stable:
                self.bias[i] = gyro.mean(axis=0)
            self.calibration[name] = {
                "start_ms": start, "end_ms": time, "applied": bool(stable),
                "bias_dps": self.bias[i].tolist(),
            }
        self.prefix.clear()
        self.calibrated = True
        return False

    def expire_raw(self, time: float) -> None:
        """현재 시각에서 평활 시간만큼 지난 원본 측정값을 제거한다."""
        while self.raw_history and self.raw_history[0][0] <= time - self.gravity_ms:
            _, expired = self.raw_history.popleft()
            self.raw_sum -= expired

    def observe_raw(self, time: float, acc: np.ndarray, elapsed_ms: float) -> None:
        """격자와 일치하지 않는 측정도 수직 방향 추정에 한 번씩 사용한다."""
        if self.settings["gravity_method"] == "raw_exponential":
            if self.smoothed is None:
                self.smoothed = acc.copy()
            else:
                alpha = -np.expm1(-2 * elapsed_ms / self.gravity_ms)
                self.smoothed += alpha * (acc - self.smoothed)
        else:
            self.expire_raw(time)
            self.raw_history.append((time, acc.copy()))
            self.raw_sum += acc

    def transform(self, sample: np.ndarray, missing: bool, time: float) -> tuple:
        """(센서, 6) 샘플에서 특징 벡터와 공통 유효성 마스크를 만든다."""
        if missing:
            if not self.raw_gravity:
                self.history.clear()
                self.smoothed = None
            return np.zeros(len(self.indices)), True
        acc = sample[:, :3]
        if self.raw_gravity:
            if self.settings["gravity_method"] == "raw_moving_average":
                self.expire_raw(time)
                if not self.raw_history:
                    return np.zeros(len(self.indices)), True
                self.smoothed = self.raw_sum / len(self.raw_history)
        else:
            # 기존 체크포인트는 학습 당시의 격자 기반 평활을 그대로 재현한다.
            self.history.append(acc)
            if self.settings["gravity_method"] == "moving_average":
                self.smoothed = np.mean(self.history, axis=0)
            elif self.smoothed is None:
                self.smoothed = acc.copy()
            else:
                alpha = 2 / (self.history.maxlen + 1)
                self.smoothed = self.smoothed + alpha * (acc - self.smoothed)

        lengths = np.linalg.norm(self.smoothed, axis=1)
        if np.any(lengths < 0.1):
            return np.zeros(len(self.indices)), True
        direction = self.smoothed / lengths[:, None]
        values = []
        kind = self.settings["features"]
        for i, up in enumerate(direction):
            for vector in (acc[i], sample[i, 3:] - self.bias[i]):
                if kind in ("xyz", "combined"):
                    values.extend(vector)
                if kind in ("combined", "gravity_based"):
                    values.extend(project(vector, up))
                elif kind == "magnitude":
                    values.append(np.linalg.norm(vector))
        return np.asarray(values)[self.indices], False

    def grid_point(self, grid: float, sample: np.ndarray, missing: bool, label: int) -> tuple:
        """한 격자점의 입력을 만들고 선택된 미리보기 신호도 기록한다."""
        features, mask = self.transform(sample, missing, grid)
        if self.trace is not None:
            up = np.full(3, np.nan)
            if not mask:
                up = self.smoothed[0] / np.linalg.norm(self.smoothed[0])
            raw = np.full(3, np.nan) if missing else sample[0, :3]
            self.trace.append((grid, raw, up, features, mask))
        self.tick += 1
        return grid, features, mask, self.segment, label

    def push(self, time: float, values: np.ndarray, label: int = -1) -> list:
        """다음 원본 샘플 도착 후 확정된 격자점들을 반환한다."""
        if self.last_time is not None and time <= self.last_time:
            raise ValueError(f"중복 또는 역순 time_ms: {time}")
        if self.settings["features"] == "raw_xyz":
            if self.last_time is None or time - self.last_time >= self.settings["segment_gap_ms"]:
                self.segment += 1
            self.last_time = time
            # 기록된 축 값과 시각을 보존한다. 파일·구간 경계만 구분한다.
            features = values.reshape(-1)[self.indices]
            return [(time, features, False, self.segment, label)]
        self.last_time = time
        if not self.calibrate(time, values):
            return []
        if self.previous is None or time - self.previous[0] >= self.settings["segment_gap_ms"]:
            self.segment += 1
            self.origin = time
            self.tick = 0
            self.history.clear()
            self.raw_history.clear()
            self.raw_sum.fill(0)
            self.smoothed = None
            self.previous = (time, values, label)
        prev_time, prev_values, prev_label = self.previous
        gap = time - prev_time
        points = []
        grid = self.origin + self.tick * self.step
        # 오른쪽 샘플은 파형 보간에만 쓴다. 그 시각 전의 수직 방향에는 섞지 않는다.
        while grid < time:
            missing = gap >= self.settings["max_gap_ms"]
            sample = values
            if not missing:
                sample = prev_values + (values - prev_values) * ((grid - prev_time) / gap)
            points.append(self.grid_point(grid, sample, missing, prev_label))
            grid = self.origin + self.tick * self.step
        if self.raw_gravity:
            self.observe_raw(time, values[:, :3], gap)
        if grid == time:
            points.append(self.grid_point(grid, values, False, label))
        self.previous = (time, values, label)
        return points


@dataclass
class Trial:
    """정규화 전의 한 기록. x는 (시간, 선택 채널)이다."""
    time: np.ndarray
    x: np.ndarray
    missing: np.ndarray
    segment: np.ndarray
    label: np.ndarray
    meta: dict


def process(path: Path, settings: dict, mapping: dict, meta: dict,
            cache_dir: Path | None = None, require_labels: bool = True) -> Trial:
    """원본 내용과 설정이 일치할 때만 파일별 캐시를 재사용한다."""
    cached_settings = dict(settings)
    cached_settings.pop("reuse_cache")
    version = preprocessing_version(settings)
    signature = json.dumps(
        [version, cached_settings, mapping, meta, require_labels], sort_keys=True,
    )
    key = hashlib.sha256(path.read_bytes() + signature.encode()).hexdigest()
    target = cache_dir / settings["features"] / (key + ".npz") if cache_dir else None
    if target and settings["reuse_cache"] and target.exists():
        with np.load(target, allow_pickle=False) as saved:
            trial = Trial(
                *(saved[k] for k in ("time", "x", "missing", "segment", "label")),
                json.loads(str(saved["metadata"])),
            )
        names, _ = feature_names(settings)
        if (trial.x.shape != (len(trial.time), len(names))
                or trial.meta["features"] != names or not np.isfinite(trial.x).all()
                or any(len(v) != len(trial.time) for v in (trial.label, trial.segment, trial.missing))):
            raise ValueError(f"{target}: 손상된 캐시. reuse_cache를 false로 재생성하세요.")
        return trial

    frame = read_csv(path, settings, mapping, require_labels)
    stream = SignalStream(settings)
    points = []
    values = frame[raw_columns(settings)].to_numpy().reshape(len(frame), -1, 6)
    labels = frame.label if "label" in frame else np.full(len(frame), -1)
    for time, row, label in zip(frame.time_ms, values, labels):
        points.extend(stream.push(float(time), row, int(label)))
    if points:
        time, x, missing, segment, label = map(np.asarray, zip(*points))
    else:
        time = segment = label = np.empty(0, dtype=int)
        missing = np.empty(0, dtype=bool)
        x = np.empty((0, len(stream.names)))
    if not np.isfinite(x).all():
        raise ValueError(f"{path}: 전처리 결과에 NaN/Inf")
    metadata = dict(meta, features=stream.names, settings=settings, version=version,
                    calibration=stream.calibration, raw_labels=sorted(set(map(int, labels))))
    trial = Trial(time, x.astype(np.float32), missing, segment, label, metadata)
    if target:
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent, suffix=".npz", delete=False) as tmp:
            np.savez_compressed(tmp, time=time, x=trial.x, missing=missing,
                                segment=segment, label=label, metadata=json.dumps(metadata))
        Path(tmp.name).replace(target)
    return trial
