import math
import torch
import torch.nn as nn
from transformer.config import TransformerConfig
from transformer.layers import TransformerBlock, RMSNorm


class LLM(nn.Module):
    """
    Decoder-only LLM — LLaMA 3 architecture:
    Token Embed → N x TransformerBlock → RMSNorm → LM Head
    Supports: RoPE, GQA, SwiGLU, RMSNorm, no bias
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_dropout = nn.Dropout(config.dropout)

        n_kv_heads = max(1, config.n_heads // 4)  # GQA: 4x reduction

        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=config.d_model,
                n_heads=config.n_heads,
                n_kv_heads=n_kv_heads,
                d_ff=config.d_ff,
                dropout=config.dropout,
                bias=config.bias,
                max_seq_len=config.context_length,
            )
            for _ in range(config.n_layers)
        ])

        self.norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying — token_emb aur lm_head same weights share karte hain
        self.lm_head.weight = self.token_emb.weight

        self._init_weights()
        print(f"LLM initialized | params: {self.count_params():.2f}M")

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_params(self) -> float:
        return sum(p.numel() for p in self.parameters()) / 1e6

    def forward(self, input_ids: torch.Tensor,
                targets: torch.Tensor = None,
                mask: torch.Tensor = None):
        """
        Args:
            input_ids: (B, T) token ids
            targets:   (B, T) next token targets for training
            mask:      (B, 1, T, T) attention mask (optional)

        Returns:
            logits: (B, T, vocab_size)
            loss:   scalar (only when targets provided)
        """
        B, T = input_ids.shape
        assert T <= self.config.context_length, \
            f"Sequence length {T} > context length {self.config.context_length}"

        x = self.emb_dropout(self.token_emb(input_ids))

        for block in self.blocks:
            x = block(x, mask)

        x = self.norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                targets.view(-1),
                ignore_index=-1,
            )

        return logits, loss

    @torch.inference_mode()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 200,
                 temperature: float = 0.8, top_p: float = 0.9,
                 top_k: int = 50, repetition_penalty: float = 1.1) -> torch.Tensor:
        """
        Autoregressive text generation with:
        - Temperature scaling
        - Top-p (nucleus) sampling
        - Top-k sampling
        - Repetition penalty
        """
        self.eval()

        for _ in range(max_new_tokens):
            # Crop to context length
            idx_cond = input_ids[:, -self.config.context_length:]

            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]  # Last token logits: (B, vocab_size)

            # Repetition penalty
            if repetition_penalty != 1.0:
                for token_id in set(input_ids[0].tolist()):
                    logits[:, token_id] /= repetition_penalty

            # Temperature
            logits = logits / temperature

            # Top-k filtering
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            # Top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(
                    nn.functional.softmax(sorted_logits, dim=-1), dim=-1
                )
                sorted_idx_to_remove = cumulative_probs - \
                    nn.functional.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits[sorted_idx_to_remove] = float("-inf")
                logits = torch.scatter(logits, 1, sorted_idx, sorted_logits)

            probs = nn.functional.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_token], dim=1)

        return input_ids
