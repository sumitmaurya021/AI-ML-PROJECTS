"""
Main training entry point.
Usage:
    python training/train.py --config nano       # Free GPU pe chalega (Kaggle/Colab)
    python training/train.py --config small      # ~125M params, bade GPU chahiye
    python training/train.py --resume checkpoints/ckpt_best.pt
"""

import argparse
import torch
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformer.model import LLM
from transformer.config import TransformerConfig
from training.trainer import Trainer
from training.dataset import DataPipeline


def main(args):
    # Device setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"Device: {device}")

    # Config select karo
    config_map = {
        "nano": TransformerConfig.nano(),
        "small": TransformerConfig.small(),
        "medium": TransformerConfig.medium(),
    }
    config = config_map[args.config]
    print(f"Config: {args.config} | d_model={config.d_model} | "
          f"n_layers={config.n_layers} | n_heads={config.n_heads}")

    # Data pipeline
    pipeline = DataPipeline()

    # Tokenizer: pehle check karo exist karta hai ya nahi
    if not os.path.exists("data/tokenizer/vocab.json"):
        print("Training tokenizer on TinyStories sample...")
        from datasets import load_dataset
        ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        sample_texts = [s["text"] for i, s in enumerate(ds) if i < 50000]
        pipeline.train_tokenizer(sample_texts, vocab_size=config.vocab_size)
    else:
        pipeline.load_tokenizer("data/tokenizer")

    # Dataset prepare karo agar nahi hai
    if not os.path.exists("data/train.bin"):
        pipeline.prepare_hf_dataset(
            dataset_name="roneneldan/TinyStories",
            split="train",
            max_samples=200_000,
            output_file="data/train.bin",
        )
    if not os.path.exists("data/val.bin"):
        pipeline.prepare_hf_dataset(
            dataset_name="roneneldan/TinyStories",
            split="validation",
            max_samples=5_000,
            output_file="data/val.bin",
        )

    train_loader, val_loader = pipeline.get_dataloaders(
        train_file="data/train.bin",
        val_file="data/val.bin",
        context_length=config.context_length,
        batch_size=config.batch_size,
        num_workers=2 if device == "cuda" else 0,
    )

    # Model
    model = LLM(config).to(device)

    # Trainer
    trainer = Trainer(model, config)

    if args.resume:
        trainer.load_checkpoint(args.resume)

    print(f"\nStarting training for {config.max_steps} steps...")
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        eval_interval=500,
        save_interval=1000,
        gradient_accumulation_steps=args.grad_accum,
    )

    print("\nTraining complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="nano",
                        choices=["nano", "small", "medium"])
    parser.add_argument("--resume", default=None,
                        help="Checkpoint path to resume from")
    parser.add_argument("--grad-accum", type=int, default=4,
                        help="Gradient accumulation steps")
    args = parser.parse_args()
    main(args)
