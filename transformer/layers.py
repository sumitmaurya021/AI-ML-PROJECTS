import torch
import torch.nn as nn
import torch.nn.functional as F
from transformer.attention import GroupedQueryAttention


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization — LLaMA style.
    Faster than LayerNorm (no mean subtraction), same quality.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight


class SwiGLU(nn.Module):
    """
    SwiGLU Feed-Forward Network — used in LLaMA/PaLM.
    Better than vanilla ReLU FFN. Formula: SiLU(xW1) * xW2 → xW3
    """

    def __init__(self, d_model: int, d_ff: int, bias: bool = False):
        super().__init__()
        # Hidden dim scaled by 2/3 to keep param count same as standard FFN
        hidden = int(2 * d_ff / 3)
        hidden = self._round_to_multiple(hidden, 256)

        self.gate_proj = nn.Linear(d_model, hidden, bias=bias)
        self.up_proj = nn.Linear(d_model, hidden, bias=bias)
        self.down_proj = nn.Linear(hidden, d_model, bias=bias)

    def _round_to_multiple(self, x: int, multiple: int) -> int:
        return ((x + multiple - 1) // multiple) * multiple

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """
    Single Transformer block:
    Pre-RMSNorm → GQA → residual → Pre-RMSNorm → SwiGLU FFN → residual
    """

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int,
                 d_ff: int, dropout: float, bias: bool, max_seq_len: int):
        super().__init__()

        self.attn_norm = RMSNorm(d_model)
        self.attn = GroupedQueryAttention(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            dropout=dropout,
            bias=bias,
            max_seq_len=max_seq_len,
        )

        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, bias=bias)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # Attention with residual
        x = x + self.dropout(self.attn(self.attn_norm(x), mask))
        # FFN with residual
        x = x + self.dropout(self.ffn(self.ffn_norm(x)))
        return x
