import torch
from jaxtyping import Float, Bool
from torch import Tensor
from cs336_basics.softmax import softmax
from cs336_basics.linear import Linear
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

        self.q_proj = Linear(d_model, self.head_dim * self.num_heads, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, self.head_dim * self.num_heads, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, self.head_dim * self.num_heads, device=device, dtype=dtype)
        self.output_proj = Linear(self.head_dim * self.num_heads, d_model, device=device, dtype=dtype)

        self.rope = rope

    def forward(self, x: Float[Tensor, " ... sequence_length d_model"]) -> Float[Tensor, " ... sequence_length d_model"]:
        Q_a = self.q_proj(x)

        K_a = self.k_proj(x)
        V_a = self.v_proj(x)

        # transform to ... num_heads seq head_dim
        Q_reshaped = Q_a.reshape(
            *Q_a.shape[:-1], self.num_heads, self.head_dim).transpose(-2, -3)
        K_reshaped = K_a.reshape(
            *K_a.shape[:-1], self.num_heads, self.head_dim).transpose(-2, -3)
        V_reshaped = V_a.reshape(
            *V_a.shape[:-1], self.num_heads, self.head_dim).transpose(-2, -3)

        seq_len = x.size(-2)
        if self.rope is not None:
            positions = torch.arange(seq_len, device=x.device)
            Q_reshaped = self.rope(Q_reshaped, positions)
            K_reshaped = self.rope(K_reshaped, positions)

        attention_mask = torch.tril(torch.ones(
            seq_len, seq_len, dtype=torch.bool, device=x.device))

        # ... num_heads seq head_dim
        attention_output = dot_product_attention(Q_reshaped, K_reshaped,
                                                 V_reshaped, attention_mask)
        heads_transposed = attention_output.transpose(-3, -2)
        heads_flattened = heads_transposed.reshape(
            *heads_transposed.shape[:-2], -1)

        # ... seq d_model @ ... d_model d_model
        return self.output_proj(heads_flattened)
