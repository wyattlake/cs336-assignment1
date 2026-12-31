import torch
from torch.optim.optimizer import ParamsT
from collections.abc import Callable, Iterable
from typing import Optional
import math


class AdamW(torch.optim.Optimizer):
    def __init__(
            self,
            params: ParamsT,
            lr: float = 1e-3,
            weight_decay: float = 0.01,
            betas: tuple[float, float] = (0.9, 0.999),
            eps: float = 1e-8):
        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "betas": betas,
            "eps": eps
        }
        super().__init__(params, defaults=defaults)

    # fmt: off
    def step(self, closure: Optional[Callable] = None): # type: ignore[override]
        loss = None if closure is None else closure()
        for group in self.param_groups:
            alpha = group["lr"]
            weight_decay = group["weight_decay"]
            betas = group["betas"]
            eps = group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                g = p.grad.data
                t = state.get("t", 1)

                alpha_t = alpha * math.sqrt(1 - betas[1] ** t) / (1 - betas[0] ** t)
                p.data -= alpha * weight_decay * p.data

                state["m"] = betas[0] * state.get("m", 0.) + (1 - betas[0]) * g
                state["v"] = betas[1] * state.get("v", 0.) + (1 - betas[1]) * g * g

                p.data -= alpha_t * state["m"] / (torch.sqrt(state["v"]) + eps)
                state["t"] = t + 1
        return loss
