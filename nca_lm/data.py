"""Data pipeline for NCA-LM: corpus download, BPE tokenizer, sliding windows."""

import os
import urllib.request

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

# Multiple public-domain works from Project Gutenberg for a larger corpus.
# (Alice, Holmes, Austen, Melville, Shelley, Wells x2, Stoker, Dickens,
#  Twain, + expansion candidates — 404s are skipped, not fatal.)
CORPUS_URLS = [
    "https://www.gutenberg.org/cache/epub/11/pg11.txt",
    "https://www.gutenberg.org/cache/epub/1661/pg1661.txt",
    "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
    "https://www.gutenberg.org/cache/epub/2701/pg2701.txt",
    "https://www.gutenberg.org/cache/epub/84/pg84.txt",
    "https://www.gutenberg.org/cache/epub/35/pg35.txt",
    "https://www.gutenberg.org/cache/epub/36/pg36.txt",
    "https://www.gutenberg.org/cache/epub/345/pg345.txt",
    "https://www.gutenberg.org/cache/epub/160/pg160.txt",
    "https://www.gutenberg.org/cache/epub/74/pg74.txt",
    # Expansion batch.
    "https://www.gutenberg.org/cache/epub/76/pg76.txt",      # Huck Finn
    "https://www.gutenberg.org/cache/epub/1260/pg1260.txt",  # Jane Eyre
    "https://www.gutenberg.org/cache/epub/158/pg158.txt",    # Emma
    "https://www.gutenberg.org/cache/epub/161/pg161.txt",    # Sense & Sens.
    "https://www.gutenberg.org/cache/epub/141/pg141.txt",    # Middlemarch
    "https://www.gutenberg.org/cache/epub/205/pg205.txt",    # Walden
    "https://www.gutenberg.org/cache/epub/2600/pg2600.txt",  # War & Peace
    "https://www.gutenberg.org/cache/epub/1399/pg1399.txt",  # Anna Karenina
    "https://www.gutenberg.org/cache/epub/2554/pg2554.txt",  # Crime & Pun.
    "https://www.gutenberg.org/cache/epub/1184/pg1184.txt",  # Monte Cristo
    "https://www.gutenberg.org/cache/epub/135/pg135.txt",    # Les Misérables
    "https://www.gutenberg.org/cache/epub/43/pg43.txt",      # Dr. Jekyll
    "https://www.gutenberg.org/cache/epub/174/pg174.txt",    # Dorian Gray
    "https://www.gutenberg.org/cache/epub/120/pg120.txt",    # Treasure Isl.
    "https://www.gutenberg.org/cache/epub/55/pg55.txt",      # Wizard of Oz
    "https://www.gutenberg.org/cache/epub/16/pg16.txt",      # Peter Pan
    "https://www.gutenberg.org/cache/epub/1497/pg1497.txt",  # The Republic
    "https://www.gutenberg.org/cache/epub/2680/pg2680.txt",  # Meditations
    "https://www.gutenberg.org/cache/epub/1232/pg1232.txt",  # The Prince
    "https://www.gutenberg.org/cache/epub/3207/pg3207.txt",  # Leviathan
    "https://www.gutenberg.org/cache/epub/1952/pg1952.txt",  # Yellow Wallp.
    "https://www.gutenberg.org/cache/epub/2591/pg2591.txt",  # Grimms' tales
    "https://www.gutenberg.org/cache/epub/27827/pg27827.txt",# 12 Brothers G.
    "https://www.gutenberg.org/cache/epub/19033/pg19033.txt",# Petit Prince? no — see skip
]
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def _strip_gutenberg(text: str) -> str:
    """Remove the Gutenberg header/footer boilerplate."""
    start = text.find("*** START OF")
    end = text.find("*** END OF")
    if start != -1 and end != -1:
        text = text[text.find("\n", start) + 1 : end]
    return text


def download_corpus(path: str | None = None, force: bool = False) -> str:
    """Fetch and concatenate the corpus texts, or return the cached copy."""
    path = path or os.path.join(DATA_DIR, "corpus.txt")
    if os.path.exists(path) and not force:
        with open(path, encoding="utf-8") as f:
            return f.read()
    os.makedirs(DATA_DIR, exist_ok=True)
    parts = []
    for i, url in enumerate(CORPUS_URLS):
        raw_path = os.path.join(DATA_DIR, f"book_{i}.txt")
        if not os.path.exists(raw_path):
            try:
                urllib.request.urlretrieve(url, raw_path)
            except Exception as e:  # noqa: BLE001 — 404s/timeouts skip, not crash
                print(f"  corpus part {i+1} SKIPPED ({url.rsplit('/', 1)[-1]}): {e}")
                continue
        with open(raw_path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        text = _strip_gutenberg(text)
        if not text.strip():
            continue
        parts.append(text)
        print(f"  corpus part {i+1}/{len(CORPUS_URLS)}: {len(text):,} chars")
    text = "\n\n".join(parts)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return text


SPECIAL_TOKENS = ("<|unk|>", "<|bos|>", "<|eos|>")


def train_tokenizer(text: str, vocab_size: int = 4096,
                    path: str | None = None,
                    special_tokens=SPECIAL_TOKENS,
                    prefix_space: bool = True) -> Tokenizer:
    """Train a byte-level BPE tokenizer on the corpus.

    Every byte is in the alphabet from the start: without this the trainer
    keeps only the bytes the sample happens to contain, and anything else
    (rare symbols, emoji) silently decodes through <|unk|>.

    ``special_tokens`` opens the vocabulary. ``prefix_space`` is the byte
    level's: on, every stretch of text starts with a space token. Turn it
    off for a text cut into pieces by special tokens (ChatML), where each
    piece would otherwise start with one.
    """
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=prefix_space)
    tok.decoder = decoders.ByteLevel()  # turn 'Ġ' back into spaces on decode
    trainer = trainers.BpeTrainer(
        vocab_size=max(vocab_size, 259 + len(special_tokens) - 3), min_frequency=2,
        special_tokens=list(special_tokens),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator([text], trainer=trainer)
    if path:
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        tok.save(path)
    return tok


class SlidingWindowDataset(torch.utils.data.Dataset):
    """Yields (input, target) pairs of fixed-length token windows.

    Input is tokens [i : i+L], target is tokens [i+1 : i+L+1] — the standard
    next-token prediction setup, densely supervised at every position.
    """

    def __init__(self, ids: torch.Tensor, seq_len: int, stride: int | None = None):
        self.ids = ids
        self.seq_len = seq_len
        self.stride = stride or seq_len
        n_windows = max(0, (len(ids) - 1) // self.stride)
        self.n_windows = n_windows

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, i: int):
        start = i * self.stride
        x = self.ids[start : start + self.seq_len]
        y = self.ids[start + 1 : start + self.seq_len + 1]
        return x, y