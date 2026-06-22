"""
Fine-tune t5-small on the Bangladesh Legal Acts Dataset for summarization.

Training strategy:
  Input  : "summarize: " + full section text
  Target : first sentence  +  any sentence containing a key legal obligation
           keyword (shall, shall not, liable, penalty, provided, unless…)

  This produces multi-sentence targets so the model learns to pull out
  the most important clauses, not just copy the first line.

Saves model + tokenizer to: core/models/legal_summarizer/

Usage:
  python core/train_summarizer.py
"""

import csv
import os
import re
import random
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import T5Tokenizer, T5ForConditionalGeneration

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "dataset", "Bangladesh Legal Acts Dataset.csv")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "models", "legal_summarizer")

BASE_MODEL = "t5-small"
EPOCHS = 5
BATCH_SIZE = 8
MAX_INPUT_LEN = 512
MAX_TARGET_LEN = 128
LR = 3e-4
VAL_SPLIT = 0.1
SEED = 42

# Keywords that signal a key legal obligation
LEGAL_KEYWORDS = re.compile(
    r'\b(shall not|shall be|shall have|shall pay|shall maintain|shall use|'
    r'liable|penalty|fine|imprisonment|provided that|notwithstanding|'
    r'unless|except|duty|obligation|entitled|prohibited|empowered|'
    r'authorized|forbidden|required)\b',
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _split_sentences(text: str):
    """Split text into sentences, stripping leading section numbers."""
    text = re.sub(r"^\d+\.\s*(\(\d+\)\s*)?", "", text.strip())
    # Split on . ! ? followed by whitespace or end of string
    raw = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in raw if len(s.strip()) > 20]


def _build_target(sentences: list[str]) -> str:
    """
    Pick:
      1. The first sentence (context / subject)
      2. Up to 2 sentences that contain key legal obligation keywords
    Deduplicate and join.
    """
    if not sentences:
        return ""

    selected = [sentences[0]]
    keyword_hits = 0
    for sent in sentences[1:]:
        if keyword_hits >= 2:
            break
        if LEGAL_KEYWORDS.search(sent) and sent not in selected:
            selected.append(sent)
            keyword_hits += 1

    return " ".join(selected)


def load_dataset(path: str):
    pairs = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            section = (row.get("section") or "").strip()
            if not section or len(section) < 100:
                continue
            sentences = _split_sentences(section)
            if len(sentences) < 2:
                continue
            target = _build_target(sentences)
            # Only keep pairs where target is meaningfully shorter than input
            if not target or len(target.split()) >= len(section.split()) * 0.80:
                continue
            pairs.append((section, target))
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

class SummarizationDataset(Dataset):
    def __init__(self, pairs, tokenizer):
        self.pairs = pairs
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src, tgt = self.pairs[idx]
        enc = self.tokenizer(
            "summarize: " + src,
            max_length=MAX_INPUT_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        dec = self.tokenizer(
            text_target=tgt,
            max_length=MAX_TARGET_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        labels = dec.input_ids.squeeze().clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        return {
            "input_ids": enc.input_ids.squeeze(),
            "attention_mask": enc.attention_mask.squeeze(),
            "labels": labels,
        }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train():
    print(f"Loading dataset from: {DATA_PATH}")
    pairs = load_dataset(DATA_PATH)
    print(f"Total usable pairs: {len(pairs)}")

    # Show a few example targets so we can verify quality
    print("\nSample training targets:")
    for src, tgt in pairs[:3]:
        print(f"  INPUT : {src[:100]}...")
        print(f"  TARGET: {tgt}")
        print()

    train_pairs, val_pairs = split(pairs)
    print(f"Train: {len(train_pairs)} | Val: {len(val_pairs)}")

    print(f"Loading base model: {BASE_MODEL}")
    tokenizer = T5Tokenizer.from_pretrained(BASE_MODEL, legacy=False)
    model = T5ForConditionalGeneration.from_pretrained(BASE_MODEL, low_cpu_mem_usage=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model.to(device)

    train_loader = DataLoader(
        SummarizationDataset(train_pairs, tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        SummarizationDataset(val_pairs, tokenizer),
        batch_size=BATCH_SIZE,
        num_workers=2,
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
            loss = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            ).loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
            if step % 20 == 0 or step == len(train_loader):
                print(
                    f"Epoch {epoch}/{EPOCHS} | Step {step}/{len(train_loader)} | "
                    f"Loss: {running_loss/step:.4f} | LR: {scheduler.get_last_lr()[0]:.2e}"
                )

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

    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
    print(f"Model saved at: {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    train()
