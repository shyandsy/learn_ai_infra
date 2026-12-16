"""
embed.py
input: (B, T)
output: (B, T, d_model)
"""
import torch.nn as nn
import torch

class Embed(nn.Module):
    def __init__(self, V: int, B: int, T: int, d_model: int, device: str):
        super(Embed, self).__init__()

        self.V = V
        self.B = B
        self.T = T
        self.d_model = d_model
        self.device = device
        
        self.wte = nn.Embedding(V, d_model, device=device)
        self.wpe = nn.Embedding(T, d_model, device=device)

        nn.init.normal_(self.wte.weight, mean=0, std=0.02)
        nn.init.normal_(self.wpe.weight, mean=0, std=0.02)

    def forward(self, x: torch.Tensor):
        assert(x.ndim == 2 and x.dtype==torch.long)
        #assert(x.shape==(self.B, self.T))
        # x: (B, T)
        # wte: (V, d_model)
        embed_token = self.wte(x)
        position = torch.arange(0, x.shape[1], dtype=torch.long, device=self.device)
        embed_position = self.wpe(position)
        return embed_token + embed_position