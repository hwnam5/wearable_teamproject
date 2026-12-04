"""새 모델을 import한 후 아래 등록부에 이름을 추가한다."""
from torch import nn

from .cnn_1d import GaitCNN

MODELS = {"cnn_1d": GaitCNN}


def build_model(config: dict, input_channels: int, window_size: int,
                num_classes: int = 5) -> nn.Module:
    """공통 입력 계약으로 등록된 분류기를 생성한다."""
    name = config["name"]
    if name not in MODELS:
        raise ValueError(f"미등록 모델 {name}. 사용 가능: {list(MODELS)}")
    try:
        return MODELS[name](
            input_channels=input_channels, window_size=window_size,
            num_classes=num_classes, **config["params"],
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} 설정 오류 ({list(MODELS)}): {error}") from error
