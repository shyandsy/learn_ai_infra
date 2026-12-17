"""
embed.py
input: (B, T)
output: (B, T, d_model)
"""
import torch.nn as nn
import torch

class Embed(nn.Module):
    def __init__(self, V: int, B: int, T: int, d_model: int):
        super(Embed, self).__init__()

        self.V = V
        self.B = B
        self.T = T
        self.d_model = d_model
        
        self.wte = nn.Embedding(V, d_model)
        self.wpe = nn.Embedding(T, d_model)

        self.register_buffer("positions", torch.arange(0, T, dtype=torch.long))

        nn.init.normal_(self.wte.weight, mean=0, std=0.02)
        nn.init.normal_(self.wpe.weight, mean=0, std=0.02)

    def forward(self, x: torch.Tensor):
        assert(x.ndim == 2 and x.dtype==torch.long)

        # it will be different on infer stage.
        # The shape is (B, T) on training, but for the inference, we need real size t
        t = x.shape[1]

        #assert(x.shape==(self.B, self.T))
        # x: (B, T)
        # wte: (V, d_model)
        embed_token = self.wte(x)

        # find corresponding vector for each position
        embed_position = self.wpe(self.positions[:t])

        return embed_token + embed_position