"""
Decoder
input: (B, T, d_model)
output: (B, T, d_model)
"""
import torch.nn as nn
from self_attention import CasualSelfAttention
from feedforward_network import FeedForwardNetwork

class Decoder(nn.Module):
    def __init__(self, B: int, T: int, d_model: int, n_head: int, device: str):
       super(Decoder, self).__init__()
       self.B = B 
       self.T = T
       self.d_model = d_model
       self.n_head = n_head
       self.device = device
       
       self.attention = CasualSelfAttention(B, T, d_model, n_head, device)
       self.fnn = FeedForwardNetwork(d_model, device)
       self.norm1 = nn.LayerNorm(d_model, device=device)
       self.norm2 = nn.LayerNorm(d_model, device=device)
       
    def forward(self, x):
        assert(x.ndim == 3)
        #assert(x.shape == (self.B, self.T, self.d_model))

        h1 = self.attention(x)
        h1 = h1 + x
        h1 = self.norm1(h1)

        h2 = self.fnn(h1)
        h2 = h1 + h2
        out = self.norm2(h2)

        return out