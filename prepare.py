"""Load the UCI archive, remove duplicate messages, and split the corpus."""

import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
from sklearn.model_selection import train_test_split


DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms%2Bspam%2Bcollection.zip"
DATA_SHA256 = "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"
SPLIT_SEED = 2026
LABELS = {"ham": 0, "spam": 1}
URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
LONG_NUMBER = re.compile(r"\b\d{5,}\b")
TOKEN_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+|[^\w\s]", re.IGNORECASE)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def model_text(text):
    text = URL_PATTERN.sub(" urltoken ", text)
    return LONG_NUMBER.sub(" numtoken ", text)


def tokenize(text):
    return TOKEN_PATTERN.findall(text)


def load_corpus(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".part")
        urlretrieve(DATA_URL, temporary)
        temporary.replace(path)
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha256 != DATA_SHA256:
        raise ValueError(f"Archive SHA-256 mismatch for {path}: {sha256}")

    counts = Counter()
    messages = defaultdict(set)
    with ZipFile(path) as archive:
        rows = archive.read("SMSSpamCollection").decode("utf-8-sig").splitlines()
    for row in rows:
        if not row.strip():
            continue
        label, message = row.split("\t", maxsplit=1)
        counts[label] += 1
        messages[normalize(message)].add(LABELS[label])

    usable = [(text, next(iter(tags))) for text, tags in messages.items() if len(tags) == 1]
    texts, labels = zip(*usable)
    labels = np.asarray(labels, dtype=np.int64)
    indices = np.arange(len(texts))
    train, held_out = train_test_split(
        indices, test_size=0.20, stratify=labels, random_state=SPLIT_SEED
    )
    validation, test = train_test_split(
        held_out, test_size=0.50, stratify=labels[held_out], random_state=SPLIT_SEED
    )
    splits = {"train": train, "validation": validation, "test": test}
    stats = {
        "raw": {"ham": counts["ham"], "spam": counts["spam"]},
        "repeated_rows": sum(counts.values()) - len(messages),
        "conflicting_unique_messages": len(messages) - len(usable),
        "split_seed": SPLIT_SEED,
        "splits": {
            name: {"ham": int((labels[index] == 0).sum()), "spam": int((labels[index] == 1).sum())}
            for name, index in splits.items()
        },
        "archive_sha256": sha256,
    }
    return [model_text(text) for text in texts], labels, splits, stats


def build_vocabulary(texts, size):
    counts = Counter(token for text in texts for token in tokenize(text))
    terms = sorted(counts, key=lambda token: (-counts[token], token))
    return {term: index for index, term in enumerate(terms[:size - 2], start=2)}


def encode(texts, vocabulary, max_length):
    encoded = np.zeros((len(texts), max_length), dtype=np.int64)
    for index, text in enumerate(texts):
        tokens = tokenize(text)[:max_length]
        encoded[index, :len(tokens)] = [vocabulary.get(term, 1) for term in tokens]
    return encoded
