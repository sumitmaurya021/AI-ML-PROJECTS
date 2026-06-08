import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from tokenizers import ByteLevelBPETokenizer
from pathlib import Path
from tqdm import tqdm


class TokenizedDataset(Dataset):
    """
    Memory-mapped dataset for efficient large-scale training.
    Tokens pre-tokenized aur .bin file me store hote hain.
    Training ke time seedha disk se load hota hai — RAM overflow nahi hota.
    """

    def __init__(self, bin_file: str, context_length: int):
        self.context_length = context_length
        data = np.memmap(bin_file, dtype=np.uint16, mode="r")
        self.data = torch.from_numpy(data.astype(np.int64))
        print(f"Dataset loaded: {len(self.data):,} tokens from {bin_file}")

    def __len__(self):
        return len(self.data) - self.context_length

    def __getitem__(self, idx):
        chunk = self.data[idx : idx + self.context_length + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y


class DataPipeline:
    """
    End-to-end data pipeline:
    HuggingFace dataset → tokenize → save as .bin → DataLoader
    """

    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        self.tokenizer = None

    def train_tokenizer(self, texts: list, vocab_size: int = 32000,
                        save_path: str = "data/tokenizer"):
        """BPE tokenizer train karo apne data pe"""
        Path(save_path).mkdir(parents=True, exist_ok=True)

        # Temp file me texts save karo
        tmp_file = self.data_dir / "tmp_corpus.txt"
        with open(tmp_file, "w", encoding="utf-8") as f:
            f.write("\n".join(texts))

        tokenizer = ByteLevelBPETokenizer()
        tokenizer.train(
            files=[str(tmp_file)],
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=["<|endoftext|>", "<|pad|>", "<|unk|>",
                            "<|user|>", "<|assistant|>", "<|system|>"],
        )
        tokenizer.save_model(save_path)
        tmp_file.unlink()

        self.tokenizer = tokenizer
        print(f"Tokenizer trained | vocab size: {vocab_size} | saved to {save_path}")
        return tokenizer

    def load_tokenizer(self, path: str = "data/tokenizer"):
        """Pre-trained tokenizer load karo"""
        self.tokenizer = ByteLevelBPETokenizer(
            vocab=f"{path}/vocab.json",
            merges=f"{path}/merges.txt",
        )
        return self.tokenizer

    def prepare_hf_dataset(self, dataset_name: str = "roneneldan/TinyStories",
                           split: str = "train", text_col: str = "text",
                           max_samples: int = 100_000,
                           output_file: str = "data/train.bin"):
        """
        HuggingFace dataset download aur tokenize karo.
        Free datasets:
          - roneneldan/TinyStories  (simple stories, ~2GB)
          - HuggingFaceFW/fineweb-edu  (high quality web text)
          - wikitext (Wikipedia)
          - openwebtext
        """
        assert self.tokenizer is not None, "Load or train tokenizer first"

        print(f"Loading dataset: {dataset_name} [{split}]")
        ds = load_dataset(dataset_name, split=split, streaming=True)

        all_tokens = []
        eos_token = self.tokenizer.token_to_id("<|endoftext|>")

        for i, sample in enumerate(tqdm(ds, total=max_samples, desc="Tokenizing")):
            if i >= max_samples:
                break
            encoded = self.tokenizer.encode(sample[text_col])
            all_tokens.extend(encoded.ids + [eos_token])

        tokens_arr = np.array(all_tokens, dtype=np.uint16)
        tokens_arr.tofile(output_file)
        print(f"Saved {len(tokens_arr):,} tokens → {output_file}")
        return output_file

    def get_dataloaders(self, train_file: str, val_file: str,
                        context_length: int, batch_size: int,
                        num_workers: int = 4):
        train_ds = TokenizedDataset(train_file, context_length)
        val_ds = TokenizedDataset(val_file, context_length)

        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=True, drop_last=True,
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True, drop_last=True,
        )
        return train_loader, val_loader
