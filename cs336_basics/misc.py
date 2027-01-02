from collections.abc import Iterable
import torch
import os
import typing


def save_checkpoint(
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        iteration: int,
        out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
        config: dict | None = None):
    state_dict = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration
    }
    # the run's settings (e.g. vars(args)), so the model can be rebuilt without re-entering them
    if config is not None:
        state_dict["config"] = config
    torch.save(state_dict, out)


def load_checkpoint(
    src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer
):
    state_dict = torch.load(src)
    model.load_state_dict(state_dict["model"])
    optimizer.load_state_dict(state_dict["optimizer"])
    return state_dict["iteration"]


def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float, eps: float = 1e-6, device: torch.device | None = None):
    param_list = list(parameters)
    sum = torch.zeros(1, device=device)
    for param in param_list:
        if param.grad is not None:
            sum += torch.sum(torch.square(param.grad))

    sqrt = torch.sqrt(sum)
    if sqrt.item() >= max_l2_norm:
        factor = max_l2_norm / (sqrt + eps)
        for param in param_list:
            if param.grad is not None:
                param.grad.mul_(factor)
