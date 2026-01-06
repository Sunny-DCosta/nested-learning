import torch
import torch.nn as nn

class LearnedLSTMOptimizer(nn.Module):
    def __init__(self, dim, hidden_size=32):
        super().__init__()
        self.lstm = nn.LSTMCell(dim, hidden_size)
        self.delta = nn.Linear(hidden_size, dim)

    def forward(self, grad, state):
        """
        grad: (dim,)
        state: (h, c)
        """
        h, c = self.lstm(grad.unsqueeze(0), state)
        update = self.delta(h.squeeze(0))
        return update, (h, c)

    def init_state(self):
        h = torch.zeros(1, self.lstm.hidden_size)
        c = torch.zeros(1, self.lstm.hidden_size)
        return (h, c)
