import torch
import torch.nn as nn

from .linear import Linear
from .functional import silu

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.W1 = nn.Parameter(torch.zeros(d_ff, d_model))
        self.W2 = nn.Parameter(torch.zeros(d_model, d_ff))
        self.W3 = nn.Parameter(torch.zeros(d_ff, d_model))


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        layer1 = Linear(self.d_model, self.d_ff)
        layer1.W = self.W3 

        layer2 = Linear(self.d_model, self.d_ff)
        layer2.W = self.W1 

        layer3 = Linear(self.d_ff, self.d_model)
        layer3.W = self.W2
        
        return layer3(silu(layer2(x)) * layer1(x))
