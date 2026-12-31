import torch
from jaxtyping import Float, Bool
from torch import Tensor
from cs336_basics.softmax import softmax
from cs336_basics.init import linear_init
from cs336_basics.rope import RoPE
import math


def dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... keys d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    raw_attention = Q @ K.transpose(-1, -2)
    scaled_attention = raw_attention / math.sqrt(Q.size(dim=-1))

    if mask is not None:
        scaled_attention = scaled_attention.masked_fill(~mask, -math.inf)

    return softmax(scaled_attention, dim=-1) @ V


class MHA(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, rope: RoPE | None = None, device: torch.device | None = None,
                 dtype: torch.dtype | None = None):
        super().__init__()

        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.Q = torch.nn.Parameter(torch.empty(
            self.head_dim * self.num_heads, d_model, device=device, dtype=dtype))
        self.K = torch.nn.Parameter(torch.empty(
            self.head_dim * self.num_heads, d_model, device=device, dtype=dtype))
        self.V = torch.nn.Parameter(torch.empty(
            self.head_dim * self.num_heads, d_model, device=device, dtype=dtype))
        self.O = torch.nn.Parameter(torch.empty(
            d_model, self.head_dim * self.num_heads, device=device, dtype=dtype))

        self.device = device
        self.rope = rope

        linear_init(self.Q)
        linear_init(self.K)
        linear_init(self.V)
        linear_init(self.O)

    def forward(self, x: Float[Tensor, " ... sequence_length d_model"]) -> Float[Tensor, " ... sequence_length d_model"]:
        Q_a = x @ self.Q.T

        K_a = x @ self.K.T
        V_a = x @ self.V.T

        # transform to ... num_heads seq head_dim
        Q_reshaped = Q_a.reshape(
            *Q_a.shape[:-1], self.num_heads, self.head_dim).transpose(-2, -3)
        K_reshaped = K_a.reshape(
            *K_a.shape[:-1], self.num_heads, self.head_dim).transpose(-2, -3)
        V_reshaped = V_a.reshape(
            *V_a.shape[:-1], self.num_heads, self.head_dim).transpose(-2, -3)

        seq_len = x.size(-2)
        if self.rope is not None:
            Q_reshaped = self.rope(Q_reshaped, torch.arange(seq_len))
            K_reshaped = self.rope(K_reshaped, torch.arange(seq_len))

        attention_mask = torch.tril(torch.ones(
            seq_len, seq_len, dtype=torch.bool, device=self.device))

        # ... num_heads seq head_dim
        attention_output = dot_product_attention(Q_reshaped, K_reshaped,
                                                 V_reshaped, attention_mask)
        heads_transposed = attention_output.transpose(-3, -2)
        heads_flattened = heads_transposed.reshape(
            *heads_transposed.shape[:-2], -1)

        # ... seq d_model @ ... d_model d_model
        return heads_flattened @ self.O.T
