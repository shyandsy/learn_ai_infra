
import torch
import torch.nn as nn
from decoder import Decoder
from embed import Embed

class Transformer(nn.Module):
    def __init__(self, batch_size: int, block_size: int, v: int, d_model: int,
        n_head: int, n_layer: int, device: str):
        super(Transformer, self).__init__()

        assert(d_model % n_head == 0)

        self.B = batch_size
        self.T = block_size
        self.V = v
        self.D_MODEL = d_model
        self.N_HEAD = n_head
        self.N_LAYER = n_layer
        self.device = device

        self.embed = Embed(self.V, self.B, self.T, d_model, device)
        self.decoders = nn.ModuleList([
            Decoder(self.B, self.T, self.D_MODEL, self.N_HEAD, device)
            for _ in range(n_layer)
        ])

        self.lm_head = nn.Linear(d_model, self.V, bias=False, device=device)

    def forward(self, x):
        assert(x.ndim == 2)
        #assert(x.shape == (self.B, self.T))
        assert(x.dtype == torch.long)
        # print("idx", x)

        h = self.embed(x)

        # result: (B, T, d_model)
        for decoder in self.decoders:
            h = decoder(h)

        # (B, T, d_model) -> (B, T, V)
        h = self.lm_head(h)

        return h