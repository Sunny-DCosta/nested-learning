import torch
import torch.nn as nn

class LearnedOptimizer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 32),
            nn.Tanh(),
            nn.Linear(32, dim)
        )

    def forward(self, grad):
        return self.net(grad)
