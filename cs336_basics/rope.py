import torch


class RoPE(torch.nn.Module):
    cos_table: torch.Tensor
    sin_table: torch.Tensor

    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | None = None
    ):
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len

        i_vals = torch.arange(
            0, max_seq_len, device=device, dtype=torch.float32)
        k_vals = torch.arange(
            1, d_k // 2 + 1, dtype=torch.float32, device=device)
        k_intermediate = 1 / theta ** ((2 * k_vals - 2) / d_k)
        theta_ik = i_vals.unsqueeze(-1) @ k_intermediate.unsqueeze(0)

        self.register_buffer("cos_table", torch.cos(
            theta_ik), persistent=False)
        self.register_buffer("sin_table", torch.sin(
            theta_ik), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        x_vals = x[..., 0::2]
        y_vals = x[..., 1::2]

        cos_vals = self.cos_table[token_positions]
        sin_vals = self.sin_table[token_positions]

        x_rotated = x_vals * cos_vals - y_vals * sin_vals
        y_rotated = x_vals * sin_vals + y_vals * cos_vals

        stacked = torch.stack([x_rotated, y_rotated], dim=-1)
        result = torch.flatten(stacked, start_dim=-2)

        return result.to(x.dtype)


if __name__ == "__main__":
    rope = RoPE(10, 100, 100)
    rope(torch.ones(100, 100), torch.arange(0, 100))
