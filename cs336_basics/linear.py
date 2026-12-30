import torch
import math


class Linear(torch.nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None
    ):
        super().__init__()
        stdev = math.sqrt(2 / (in_features + out_features))
        self.W = torch.nn.Parameter(torch.empty(
            out_features, in_features, device=device, dtype=dtype))
        torch.nn.init.trunc_normal_(
            self.W, 0, stdev, - 3 * stdev, 3 * stdev)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.W.T
