import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RoPEEmbedding(nn.Module):
    """
    Rotary Position Embedding — LLaMA/Mistral style.
    Better length generalization than learned positional embeddings.
    """

    def __init__(self, dim: int, max_seq_len: int = 4096, base: int = 10000):
        super().__init__()
        self.dim = dim
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, device=self.inv_freq.device).float()
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :])
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :])

    def forward(self, x: torch.Tensor, seq_len: int):
        if seq_len > self.cos_cached.shape[2]:
            self._build_cache(seq_len)
        return (
            self.cos_cached[:, :, :seq_len, :].to(x.dtype),
            self.sin_cached[:, :, :seq_len, :].to(x.dtype),
        )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_emb(q, k, cos, sin):
    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)
    return q_rot, k_rot


class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention (GQA) — LLaMA 3 / Mistral style.
    n_kv_heads < n_heads → faster inference, less KV cache memory.
    Falls back to Multi-Head Attention when n_kv_heads == n_heads.
    """

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int = None,
                 dropout: float = 0.0, bias: bool = False, max_seq_len: int = 4096):
        super().__init__()
        assert d_model % n_heads == 0

        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        self.n_groups = self.n_heads // self.n_kv_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=bias)

        self.attn_dropout = nn.Dropout(dropout)
        self.rope = RoPEEmbedding(self.head_dim, max_seq_len)

        self.scale = math.sqrt(self.head_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        B, T, C = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE
        cos, sin = self.rope(q, T)
        q, k = apply_rotary_emb(q, k, cos, sin)

        # Expand KV heads for grouped query attention
        if self.n_groups > 1:
            k = k.unsqueeze(2).expand(B, self.n_kv_heads, self.n_groups, T, self.head_dim)
            k = k.reshape(B, self.n_heads, T, self.head_dim)
            v = v.unsqueeze(2).expand(B, self.n_kv_heads, self.n_groups, T, self.head_dim)
            v = v.reshape(B, self.n_heads, T, self.head_dim)

        # Flash Attention when available (PyTorch 2.x)
        if hasattr(F, "scaled_dot_product_attention"):
            attn_mask = None
            if mask is not None:
                attn_mask = mask.bool()
            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=self.attn_dropout.p if self.training else 0.0,
                is_causal=mask is None,
            )
        else:
            # Manual attention fallback
            scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale
            if mask is not None:
                scores = scores.masked_fill(mask == 0, float("-inf"))
            else:
                causal = torch.tril(torch.ones(T, T, device=x.device)).bool()
                scores = scores.masked_fill(~causal, float("-inf"))
            scores = F.softmax(scores, dim=-1)
            scores = self.attn_dropout(scores)
            out = torch.matmul(scores, v)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(out)
