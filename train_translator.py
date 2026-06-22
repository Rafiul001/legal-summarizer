"""
Fine-tune shhossain/opus-mt-en-to-bn on the english_to_bangla.csv dataset.

  Input  : English sentence
  Target : Bengali sentence

Saves model + tokenizer to: core/models/legal_translator/

Usage:
  python core/train_translator.py
"""

import csv
import os
import random
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import MarianTokenizer, MarianMTModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "dataset", "english_to_bangla.csv")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "models", "legal_translator")

BASE_MODEL = "shhossain/opus-mt-en-to-bn"
EPOCHS = 3
BATCH_SIZE = 16
MAX_LEN = 128
LR = 2e-5
VAL_SPLIT = 0.05
SEED = 42


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def load_pairs(path: str):
    pairs = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            en = (row.get("en") or "").strip()
            bn = (row.get("bn") or "").strip()
            if en and bn:
                pairs.append((en, bn))
    return pairs


def split(pairs, val_ratio=VAL_SPLIT, seed=SEED):
    random.seed(seed)
    data = pairs[:]
    random.shuffle(data)
    cut = int(len(data) * (1 - val_ratio))
    return data[:cut], data[cut:]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class TranslationDataset(Dataset):
    def __init__(self, pairs, tokenizer):
        self.pairs = pairs
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        en, bn = self.pairs[idx]

        src = self.tokenizer(
            en,
            max_length=MAX_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        tgt = self.tokenizer(
            text_target=bn,
            max_length=MAX_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        labels = tgt.input_ids.squeeze().clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": src.input_ids.squeeze(),
            "attention_mask": src.attention_mask.squeeze(),
            "labels": labels,
        }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train():
    print(f"Loading dataset from: {DATA_PATH}")
    pairs = load_pairs(DATA_PATH)
    print(f"Total pairs: {len(pairs)}")

    train_pairs, val_pairs = split(pairs)
    print(f"Train: {len(train_pairs)} | Val: {len(val_pairs)}")

    print(f"Loading base model: {BASE_MODEL}")
    tokenizer = MarianTokenizer.from_pretrained(BASE_MODEL)
    model = MarianMTModel.from_pretrained(BASE_MODEL, low_cpu_mem_usage=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model.to(device)

    train_loader = DataLoader(
        TranslationDataset(train_pairs, tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    val_loader = DataLoader(
        TranslationDataset(val_pairs, tokenizer),
        batch_size=BATCH_SIZE,
        num_workers=4,
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS

    def lr_lambda(step):
        warmup = min(1.0, step / max(1, int(total_steps * 0.05)))
        decay = max(0.0, 1.0 - step / total_steps)
        return warmup * decay

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            loss = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            ).loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
            if step % 50 == 0 or step == len(train_loader):
                avg = running_loss / step
                print(
                    f"Epoch {epoch}/{EPOCHS} | Step {step}/{len(train_loader)} | "
                    f"Train Loss: {avg:.4f} | LR: {scheduler.get_last_lr()[0]:.2e}"
                )

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                val_loss += model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    labels=batch["labels"].to(device),
                ).loss.item()
        avg_val = val_loss / len(val_loader)
        print(f"Epoch {epoch}/{EPOCHS} | Val Loss: {avg_val:.4f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
            model.save_pretrained(MODEL_SAVE_PATH)
            tokenizer.save_pretrained(MODEL_SAVE_PATH)
            print(f"  -> Best model saved to: {MODEL_SAVE_PATH}")

    print("Training complete.")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Model saved at: {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    train()
