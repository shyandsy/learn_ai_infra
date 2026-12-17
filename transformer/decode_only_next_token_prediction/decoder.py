"""
Decoder
input: (B, T, d_model)
output: (B, T, d_model)
"""
import torch.nn as nn
from self_attention import CausalSelfAttention
from feedforward_network import FeedForwardNetwork

class Decoder(nn.Module):
    def __init__(self, B: int, T: int, d_model: int, n_head: int):
       super(Decoder, self).__init__()
       self.d_model = d_model
       self.n_head = n_head
       
       self.attention = CausalSelfAttention(B, T, d_model, n_head)
       self.fnn = FeedForwardNetwork(d_model)
       self.norm1 = nn.LayerNorm(d_model)
       self.norm2 = nn.LayerNorm(d_model)
       
    def forward(self, x):
        assert(x.ndim == 3)

        h1 = self.norm1(x)

        h1 = self.attention(h1)
        h1 = h1 + x
        
        h2 = self.norm2(h1)
        h2 = self.fnn(h2)
        out = h1 + h2

        return out