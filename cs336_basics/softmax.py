import torch
from jaxtyping import Float
from torch import Tensor


def softmax(in_features: Float[Tensor, " ..."], dim: int) -> Float[Tensor, " ..."]:
    x = in_features.to(torch.float32)
    maxes = torch.amax(x, dim=dim, keepdim=True)
    exp_subtracted = torch.exp(x - maxes)
    sums = torch.sum(exp_subtracted, dim=dim, keepdim=True)
    return (exp_subtracted / sums).to(in_features.dtype)
