"""A compact BERT-style encoder for six-class question classification."""

import torch
from torch import nn

from dataset import CLASSES, CLS, PAD, SEQ_LEN, VOCAB_SIZE


WIDTH = 48
HEADS = 4
HEAD_WIDTH = WIDTH // HEADS
FFN_WIDTH = 96
BLOCKS = 2


class EncoderBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.attention_output = nn.Linear(WIDTH, WIDTH)
        self.attention_norm = nn.LayerNorm(WIDTH)
        self.ffn_in = nn.Linear(WIDTH, FFN_WIDTH)
        self.ffn_out = nn.Linear(FFN_WIDTH, WIDTH)
        self.ffn_norm = nn.LayerNorm(WIDTH)
        self.dropout = nn.Dropout(0.1)

    def forward(self, hidden, padding_bias):
        batch, length, _ = hidden.shape
        qkv = self.qkv(hidden).reshape(batch, length, 3, HEADS, HEAD_WIDTH)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = (query @ key.transpose(-2, -1)) * HEAD_WIDTH ** -0.5
        attention = torch.softmax(scores + padding_bias, dim=-1)
        context = (attention @ value).transpose(1, 2).reshape(batch, length, WIDTH)
        hidden = self.attention_norm(hidden + self.dropout(self.attention_output(context)))
        ffn = self.ffn_out(torch.relu(self.ffn_in(hidden)))
        return self.ffn_norm(hidden + self.dropout(ffn))


class QuestionTransformer(nn.Module):
    def __init__(self, seq_len):
        super().__init__()
        self.word_embeddings = nn.Embedding(VOCAB_SIZE, WIDTH, padding_idx=PAD)
        self.position_embeddings = nn.Parameter(torch.empty(1, seq_len, WIDTH))
        nn.init.normal_(self.position_embeddings, std=0.02)
        self.dropout = nn.Dropout(0.1)
        self.encoder = nn.ModuleList(EncoderBlock() for _ in range(BLOCKS))
        self.classifier = nn.Linear(WIDTH, len(CLASSES))

    def forward(self, token_ids):
        hidden = self.dropout(self.word_embeddings(token_ids) + self.position_embeddings)
        padding_bias = (token_ids == PAD).to(hidden.dtype)[:, None, None, :] * -10000.0
        for block in self.encoder:
            hidden = block(hidden, padding_bias)
        return self.classifier(hidden[:, 0])


def get_model(seq_len=SEQ_LEN):
    if seq_len != SEQ_LEN:
        raise ValueError(f"TREC token sequences have fixed length {SEQ_LEN}")
    return QuestionTransformer(seq_len)


def get_dummy_input(seq_len=SEQ_LEN):
    token_ids = torch.full((1, seq_len), PAD, dtype=torch.int64)
    token_ids[0, 0] = CLS
    return token_ids
