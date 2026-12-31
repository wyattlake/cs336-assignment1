import torch


class RMSNorm(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None
    ):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(
            d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        xd = x.to(torch.float32)
        rms = torch.sqrt(
            (1. / self.d_model) * torch.sum(torch.square(xd), dim=-1, keepdim=True) + self.eps)
        return ((xd / rms) * self.weight).to(input_dtype)
