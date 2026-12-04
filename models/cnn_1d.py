"""시간 순서를 보존하는 소형 보행 분류기."""
import torch
from torch import nn


class GaitCNN(nn.Module):
    """(B, T, C) 파형을 받아 (B, classes) 로짓을 반환한다."""

    def __init__(
        self, input_channels: int, num_classes: int, window_size: int,
        hidden_channels: list[int], kernel_size: int, dropout: float,
    ) -> None:
        super().__init__()
        if not hidden_channels or any(type(c) is not int or c < 1 for c in hidden_channels):
            raise ValueError("hidden_channels에는 양의 정수 목록이 필요합니다.")
        if type(kernel_size) is not int or kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size에는 양의 홀수가 필요합니다.")
        if not 0 <= dropout < 1 or window_size < 2 ** len(hidden_channels):
            raise ValueError("dropout 또는 Pooling 후 시간 길이를 확인하세요.")

        layers = []
        for channels in hidden_channels:
            layers.extend([
                nn.Conv1d(input_channels, channels, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(channels),
                nn.ReLU(),
                nn.MaxPool1d(2),
            ])
            input_channels = channels
        self.encoder = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(input_channels, num_classes)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """시간축을 Conv1d의 마지막 차원으로 이동한다."""
        encoded = self.encoder(waveform.transpose(1, 2))
        pooled = self.pool(encoded).squeeze(-1)
        return self.classifier(self.dropout(pooled))
