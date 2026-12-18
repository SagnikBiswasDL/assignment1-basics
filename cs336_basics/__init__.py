import importlib.metadata
import torch
import torch.nn as nn

try:
    __version__ = importlib.metadata.version("cs336_basics")
except importlib.metadata.PackageNotFoundError:
    pass

class Linear(nn.Module):

    def __init__(self, m : int, n : int, weights : torch.Tensor):
        super().__init__()
        self.W = nn.Parameter(torch.zeros(n, m))
        self.load_state_dict({"W" : weights})
    
    def forward(self, x : torch.Tensor) -> torch.Tensor:
        return x @ self.W.T 


class Embedding(nn.Module):

    def __init__(self, weights):
        super().__init__()
        self.W = nn.Parameter(weights)
    
    def forward(self, tokens):
        return self.W[tokens]
