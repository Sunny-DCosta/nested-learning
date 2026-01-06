import torch

class QuadraticTask:
    def __init__(self, dim=5):
        self.dim = dim
        self.A = torch.diag(torch.rand(dim) * 2 + 0.5)
        self.b = torch.randn(dim)

    def loss(self, x):
        return 0.5 * x @ self.A @ x + self.b @ x
