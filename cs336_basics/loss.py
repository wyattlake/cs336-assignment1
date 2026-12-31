import torch
from jaxtyping import Float, Int
from torch import Tensor


def cross_entropy_logits(
    inputs: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]
) -> Float[Tensor, ""]:
    batch_size = inputs.size(dim=0)
    x = inputs.to(torch.float32)
    x_max = torch.amax(x, dim=-1, keepdim=True)
    x_less_x_max = x - x_max
    log_softmax = x_less_x_max - \
        torch.log(torch.sum(torch.exp(x_less_x_max), dim=-1, keepdim=True))
    return torch.mean(torch.gather(-log_softmax, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)).to(inputs.dtype)
