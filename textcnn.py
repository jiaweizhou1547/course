"""A small TextCNN for two-class SMS classification."""

import torch
from torch import nn


KERNELS = (2, 3, 4)
EMBEDDING_DIM = 96
CHANNELS = 64
DROPOUT = 0.35


class TextCNN(nn.Module):
    def __init__(self, vocabulary_size):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, EMBEDDING_DIM, padding_idx=0)
        self.convolutions = nn.ModuleList(
            nn.Conv1d(EMBEDDING_DIM, CHANNELS, width) for width in KERNELS
        )
        self.dropout = nn.Dropout(DROPOUT)
        self.classifier = nn.Linear(CHANNELS * len(KERNELS), 2)

    def forward(self, tokens):
        lengths = tokens.ne(0).sum(dim=1, keepdim=True)
        embedding = self.embedding(tokens).transpose(1, 2)
        pooled = []
        for width, convolution in zip(KERNELS, self.convolutions):
            activations = convolution(embedding).relu()
            valid_windows = (lengths - width + 1).clamp_min(1)
            position = torch.arange(activations.size(2), device=tokens.device)
            valid = position[None, :] < valid_windows
            pooled.append(activations.masked_fill(~valid[:, None, :], -torch.inf).amax(dim=2))
        return self.classifier(self.dropout(torch.cat(pooled, dim=1)))
