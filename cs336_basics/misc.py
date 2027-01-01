from collections.abc import Iterable
import torch


def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float, eps: float = 1e-6):
    sum = torch.zeros(1)
    for param in parameters:
        if param.grad is not None:
            sum += torch.sum(torch.square(param.grad))

    sqrt = torch.sqrt(sum)
    if sqrt.item() >= max_l2_norm:
        factor = max_l2_norm / (sqrt + eps)
        for param in parameters:
            if param.grad is not None:
                param.grad.mul_(factor)
