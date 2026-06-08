from dataclasses import dataclass


@dataclass
class TransformerConfig:
    vocab_size: int = 50257
    context_length: int = 1024
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    d_ff: int = 3072        # 4 * d_model
    dropout: float = 0.1
    bias: bool = False      # GPT-NeoX style: no bias

    # Training
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup_steps: int = 2000
    max_steps: int = 100000

    @classmethod
    def small(cls):
        """~125M params — GPT-2 Small equivalent"""
        return cls(d_model=768, n_heads=12, n_layers=12, d_ff=3072)

    @classmethod
    def medium(cls):
        """~350M params"""
        return cls(d_model=1024, n_heads=16, n_layers=24, d_ff=4096)

    @classmethod
    def nano(cls):
        """~10M params — Colab/Kaggle free GPU pe chalega"""
        return cls(
            d_model=128,
            n_heads=4,
            n_layers=4,
            d_ff=512,
            context_length=256,
            batch_size=64,
        )
