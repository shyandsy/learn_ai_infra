"""
Feed-Forward Network
input: (B, T, d_model) from attention
output: (B, T, d_model)
"""
import torch.nn as nn

class FeedForwardNetwork(nn.Module):
    def __init__(self, d_model: int, device: str):
        super(FeedForwardNetwork, self).__init__()
        self.d_model = d_model
        self.device = device
        self.w1 = nn.Linear(self.d_model, self.d_model * 4, bias=False, device=device)
        self.active = nn.GELU()
        self.w2 = nn.Linear(self.d_model * 4, self.d_model, bias=False, device=device)

    def forward(self, x):
        # x(B, T, d_model) * W1(d_model, d_model * 4)
        # => (B, T, d_model * 4)
        x = self.w1(x)
        # active
        x = self.active(x)
        # x(B, T, 4* d_model) * W1(4 * d_model, d_model)
        # => (B, T, d_model)
        return self.w2(x)