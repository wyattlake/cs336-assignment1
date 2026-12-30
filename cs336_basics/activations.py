import torch
from jaxtyping import Float
from torch import Tensor
from cs336_basics.init import linear_init


def swish(in_features: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
    return in_features * torch.sigmoid(in_features)


class SwiGLU(torch.nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()

        self.d_ff = d_ff
        self.d_model = d_model

        self.W_1 = torch.nn.Parameter(torch.empty(self.d_ff, self.d_model))
        self.W_2 = torch.nn.Parameter(torch.empty(self.d_model, self.d_ff))
        self.W_3 = torch.nn.Parameter(torch.empty(self.d_ff, self.d_model))

        linear_init(self.W_1)
        linear_init(self.W_2)
        linear_init(self.W_3)

    def forward(self, x: Float[Tensor, " ... d_model"]):
        return (swish(x @ self.W_1.T) * (x @ self.W_3.T)) @ self.W_2.T
