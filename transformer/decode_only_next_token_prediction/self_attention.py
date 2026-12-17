"""
causal_self_attention.py
input: (B, T, d_model)
output: (B, T, d_model)

process:
1. W_q, W_k, W_v
2. q, k, v
3. reshape
4. scores = Q * K^T / sqrt(dk), scores mask
5. attention = softmax(scores) * V
6. reshape
7. W_o projection
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class CausalSelfAttention(nn.Module):
    def __init__(self, B: int, T: int, d_model: int, n_head: int):
        super(CausalSelfAttention, self).__init__()
        self.B = B
        self.T = T
        self.d_model = d_model 
        self.n_head = n_head

        assert(self.d_model % self.n_head == 0)
        self.dk = self.d_model // self.n_head

        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(T, T, dtype=torch.bool)))
        
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)

        self.W_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        assert(x.ndim == 3)

        b, t, _ = x.shape

        # 1. (B, T, d_model) * (d_model, d_model) => (B, T, d_model)
        q = self.W_q(x)
        k = self.W_k(x)
        v = self.W_v(x)

        # 2. split into n head: (B, T, d_model) -> (B, T, n_head, dk)
        q = q.view(b, t, self.n_head, self.dk)
        k = k.view(b, t, self.n_head, self.dk)
        v = v.view(b, t, self.n_head, self.dk)

        # 3. reshape:(B, T, n_head, dk) -> (B, n_head, T, dk)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        #4. scores = Q * K^T / sqrt(dk)
        # (B, n_head, T, dk) * (B, n_head, dk, T) => (B, n_head, T, T)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dk)

        mask = self.causal_mask[:t, :t]
        scores = scores.masked_fill(~mask, float("-inf"))

        #5. attention = softmax(scores/sqrt(dk)) * V
        # (B, n_head, T, T) * (B, n_head, T, dk) ->  (B, n_head, T, dk)
        attention_weight = F.softmax(scores, dim=-1) @ v
        # (B, n_head, T, dk) -> (B, T, n_head, dk)
        attention_weight = attention_weight.transpose(1, 2)
        attention_weight = attention_weight.contiguous()

        #6. reshape: (B, T, n_head, dk) -> (B, T, d_model)
        assert(self.n_head * self.dk == self.d_model)

        out = attention_weight.view(x.shape[0], x.shape[1], self.d_model)
        
        #7. W_o projection
        out = self.W_o(out)

        return out
