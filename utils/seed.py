"""연산 및 DataLoader의 난수 초기화."""
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """모델 초기화와 학습의 난수원을 맞춘다."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id: int) -> None:
    """PyTorch가 할당한 worker seed를 NumPy와 Python에도 적용한다."""
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)
