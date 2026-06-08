import os
import math
import time
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from pathlib import Path
from tqdm import tqdm

from transformer.model import LLM
from transformer.config import TransformerConfig


class Trainer:
    """
    Production training loop with:
    - Mixed precision (FP16/BF16) training
    - Gradient accumulation (simulate large batch with small GPU)
    - Cosine LR schedule with warmup
    - Gradient clipping
    - Checkpoint saving/resuming
    - Perplexity logging
    """

    def __init__(self, model: LLM, config: TransformerConfig,
                 checkpoint_dir: str = "checkpoints"):
        self.model = model
        self.config = config
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True)

        self.device = next(model.parameters()).device
        self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.scaler = GradScaler(enabled=self.dtype == torch.float16)

        self.optimizer = self._build_optimizer()
        self.step = 0
        self.best_val_loss = float("inf")

        print(f"Trainer ready | device: {self.device} | dtype: {self.dtype}")

    def _build_optimizer(self) -> torch.optim.AdamW:
        """
        Weight decay sirf weight matrices pe — biases aur norms pe nahi.
        (GPT-3 paper style)
        """
        decay_params = [p for n, p in self.model.named_parameters()
                        if p.dim() >= 2 and p.requires_grad]
        no_decay_params = [p for n, p in self.model.named_parameters()
                           if p.dim() < 2 and p.requires_grad]

        param_groups = [
            {"params": decay_params, "weight_decay": self.config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

        fused = hasattr(torch.optim, "AdamW") and \
                "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
        return torch.optim.AdamW(
            param_groups,
            lr=self.config.learning_rate,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=fused,
        )

    def get_lr(self, step: int) -> float:
        """Cosine decay with linear warmup"""
        if step < self.config.warmup_steps:
            return self.config.learning_rate * step / self.config.warmup_steps
        if step > self.config.max_steps:
            return self.config.learning_rate * 0.1
        progress = (step - self.config.warmup_steps) / \
                   (self.config.max_steps - self.config.warmup_steps)
        return self.config.learning_rate * 0.1 + \
               0.5 * (1 + math.cos(math.pi * progress)) * self.config.learning_rate * 0.9

    def train(self, train_loader, val_loader=None,
              eval_interval: int = 500, save_interval: int = 1000,
              gradient_accumulation_steps: int = 4):

        self.model.train()
        total_tokens = 0
        t0 = time.time()

        for batch_idx, (x, y) in enumerate(train_loader):
            if self.step >= self.config.max_steps:
                break

            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)

            # Update learning rate
            lr = self.get_lr(self.step)
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr

            # Forward + backward with mixed precision
            with autocast(dtype=self.dtype):
                _, loss = self.model(x, targets=y)
                loss = loss / gradient_accumulation_steps

            self.scaler.scale(loss).backward()

            # Gradient accumulation
            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.step += 1

                total_tokens += x.numel()
                tokens_per_sec = total_tokens / (time.time() - t0)

                if self.step % 100 == 0:
                    real_loss = loss.item() * gradient_accumulation_steps
                    ppl = math.exp(min(real_loss, 20))
                    print(f"step {self.step:6d} | loss {real_loss:.4f} | "
                          f"ppl {ppl:.1f} | lr {lr:.2e} | "
                          f"tok/s {tokens_per_sec:,.0f}")

                if val_loader and self.step % eval_interval == 0:
                    val_loss = self.evaluate(val_loader)
                    print(f"  → val loss: {val_loss:.4f} | val ppl: {math.exp(min(val_loss,20)):.1f}")
                    if val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        self.save_checkpoint("best")
                    self.model.train()

                if self.step % save_interval == 0:
                    self.save_checkpoint(f"step_{self.step}")

    @torch.inference_mode()
    def evaluate(self, val_loader, max_batches: int = 50) -> float:
        self.model.eval()
        total_loss, count = 0.0, 0
        for i, (x, y) in enumerate(val_loader):
            if i >= max_batches:
                break
            x, y = x.to(self.device), y.to(self.device)
            with autocast(dtype=self.dtype):
                _, loss = self.model(x, targets=y)
            total_loss += loss.item()
            count += 1
        return total_loss / count

    def save_checkpoint(self, name: str):
        path = self.checkpoint_dir / f"ckpt_{name}.pt"
        torch.save({
            "step": self.step,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "config": self.config,
            "best_val_loss": self.best_val_loss,
        }, path)
        print(f"  Checkpoint saved → {path}")

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scaler.load_state_dict(ckpt["scaler"])
        self.step = ckpt["step"]
        self.best_val_loss = ckpt["best_val_loss"]
        print(f"Resumed from step {self.step} | best val loss: {self.best_val_loss:.4f}")
