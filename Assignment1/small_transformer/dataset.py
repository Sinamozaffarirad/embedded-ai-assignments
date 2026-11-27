"""TREC coarse question classification and a training-only word tokenizer."""

from collections import Counter
from pathlib import Path
import random
import re
from urllib.request import urlopen

import torch
from torch.utils.data import DataLoader, TensorDataset


SOURCE = "https://cogcomp.seas.upenn.edu/Data/QA/QC/"
CLASSES = ("ABBR", "DESC", "ENTY", "HUM", "LOC", "NUM")
PAD, UNK, CLS = range(3)
SEQ_LEN = 32
VOCAB_SIZE = 2048
SEED = 42
TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")


def tokenize(text):
    return TOKEN_PATTERN.findall(text.lower())


def read_questions(root, filename, download):
    path = Path(root) / "trec" / filename
    if not path.is_file() and download:
        with urlopen(SOURCE + filename, timeout=45) as response:
            data = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    questions = []
    for row in path.read_bytes().splitlines():
        label, text = row.decode("latin-1").split(maxsplit=1)
        questions.append((CLASSES.index(label.split(":")[0]), text))
    return questions


def encode(text, vocab):
    ids = [CLS] + [vocab.get(token, UNK) for token in tokenize(text)[:SEQ_LEN - 1]]
    return ids + [PAD] * (SEQ_LEN - len(ids))


def encode_dataset(questions, vocab):
    tokens = torch.tensor([encode(text, vocab) for _, text in questions], dtype=torch.int64)
    labels = torch.tensor([label for label, _ in questions], dtype=torch.int64)
    return TensorDataset(tokens, labels)


def load_datasets(root, download=True):
    source_train = read_questions(root, "train_5500.label", download)
    test = read_questions(root, "TREC_10.label", download)
    rng = random.Random(SEED)
    train, validation = [], []
    for label in range(len(CLASSES)):
        group = [question for question in source_train if question[0] == label]
        rng.shuffle(group)
        subset = group[:600]
        held_out = len(subset) // 10
        validation.extend(subset[:held_out])
        train.extend(subset[held_out:])

    counts = Counter(token for _, text in train for token in tokenize(text))
    ordered = sorted(counts, key=lambda token: (-counts[token], token))
    vocab = {"<pad>": PAD, "<unk>": UNK, "<cls>": CLS}
    vocab.update({token: index for index, token in enumerate(ordered[:VOCAB_SIZE - 3], start=3)})
    return encode_dataset(train, vocab), encode_dataset(validation, vocab), encode_dataset(test, vocab), vocab


def get_dataloaders(root="./data", train_batch_size=64, test_batch_size=128,
                    num_workers=0, shuffle=True, seq_len=SEQ_LEN):
    if seq_len != SEQ_LEN:
        raise ValueError(f"TREC token sequences have fixed length {SEQ_LEN}")
    train, _, test, _ = load_datasets(root)
    return (
        DataLoader(train, batch_size=train_batch_size, shuffle=shuffle, num_workers=num_workers),
        DataLoader(test, batch_size=test_batch_size, num_workers=num_workers),
    )
