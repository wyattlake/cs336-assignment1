import torch
from jaxtyping import Float, Int
from torch import Tensor
from cs336_basics.attention import MHA
from cs336_basics.rope import RoPE
from cs336_basics.activations import SwiGLU
from cs336_basics.norm import RMSNorm
from cs336_basics.embedding import Embedding
from cs336_basics.linear import Linear


class TransformerBlock(torch.nn.Module):
    def __init__(
            self,
            d_model: int,
            num_heads: int,
            d_ff: int,
            rope: RoPE | None = None,
            device: torch.device | None = None,
            dtype: torch.dtype | None = None
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads

        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.attn = MHA(d_model, num_heads, rope, device, dtype)
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device, dtype)

    def forward(self, x: Float[Tensor, " batch sequence_length d_model"]) -> Float[Tensor, " batch sequence_length d_model"]:
        x_1 = x + self.attn(self.ln1(x))
        x_2 = x_1 + self.ffn(self.ln2(x_1))
        return x_2


class Transformer(torch.nn.Module):
    def __init__(self,
                 d_model: int,
                 num_heads: int,
                 d_ff: int,
                 vocab_size: int,
                 context_length: int,
                 num_layers: int,
                 rope_theta: float,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None):
        super().__init__()
        self.token_embeddings = Embedding(
            vocab_size, d_model, device=device, dtype=dtype)
        self.rope = RoPE(rope_theta, d_model // num_heads,
                         context_length, device)
        self.layers = torch.nn.ModuleList(
            [TransformerBlock(d_model, num_heads, d_ff, self.rope, device, dtype)
             for _ in range(num_layers)]
        )
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device, dtype)

    def forward(self, in_indices: Int[Tensor, " batch_size sequence_length"]):
        x = self.token_embeddings(in_indices)
        for layer in self.layers:
            x = layer(x)

        return self.lm_head(self.ln_final(x))
