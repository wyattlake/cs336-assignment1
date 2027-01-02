import torch
import numpy.typing as npt
import numpy as np
from torch import Tensor


def get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    # (batch_size, 1)
    random_starts = np.random.randint(
        0, len(dataset) - context_length, size=batch_size)[:, None]

    # (1, context_length)
    indices = np.arange(0, context_length)[None, :]

    seq_splits = random_starts + indices
    return (torch.from_numpy(dataset[seq_splits]).long().to(device), torch.from_numpy(dataset[seq_splits + 1]).long().to(device))
