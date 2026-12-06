"""Feature-wise modulation for separating condition and noise/time processing."""

import torch
from torch import nn

from ..networks.embeddings import SinusoidalEmbedding


class FiLMTimeNet(nn.Module):
    """Bounded multiplicative modulation, preserving the original JVP coordinates."""

    def __init__(self, action_dim, cond_dim, hidden=(128, 128, 128), condition_hidden=164):
        super().__init__()
        if not hidden or len(set(hidden)) != 1 or min(*hidden, condition_hidden) < 1:
            raise ValueError("FiLM requires equal positive hidden widths and a positive condition width")
        self.action_dim, self.cond_dim = action_dim, cond_dim
        self.depth, self.width = len(hidden), hidden[0]
        self.embed_r = SinusoidalEmbedding(16, max_freq=4)
        self.embed_t = SinusoidalEmbedding(16, max_freq=4)
        self.layers = nn.ModuleList([nn.Linear(action_dim + 32 if i == 0 else self.width, self.width)
                                     for i in range(self.depth)])
        self.conditioner = nn.Sequential(nn.Linear(cond_dim, condition_hidden), nn.SiLU(),
                                         nn.Linear(condition_hidden, 2 * self.depth * self.width))
        self.out = nn.Linear(self.width, action_dim)
        nn.init.zeros_(self.conditioner[-1].weight)
        nn.init.zeros_(self.conditioner[-1].bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, r, t, condition):
        if (x.ndim != 2 or x.shape[1] != self.action_dim or r.shape != (len(x), 1)
                or t.shape != r.shape or condition.shape != (len(x), self.cond_dim)):
            raise ValueError("invalid FiLM field inputs")
        modulation = self.conditioner(condition).reshape(len(x), self.depth, 2, self.width)
        h = torch.cat([x, self.embed_r(r), self.embed_t(t)], -1)
        for i, layer in enumerate(self.layers):
            gain = 1 + .5 * modulation[:, i, 0].tanh()
            h = torch.nn.functional.silu(gain * layer(h) + modulation[:, i, 1])
        return self.out(h)

    def one_step(self, noise, condition):
        zero = noise.new_zeros(len(noise), 1)
        return noise - self(noise, zero, zero + 1, condition)
