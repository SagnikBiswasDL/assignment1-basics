import torch
import torch.nn as nn


class Embedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.W = nn.Parameter(torch.zeros(vocab_size, d_model))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.W[tokens]
