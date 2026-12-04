# Source: karpathy/nanoGPT, model.py
# https://github.com/karpathy/nanoGPT/blob/master/model.py
#
# CausalSelfAttention, MLP, Block, and GPT classes are structurally adapted
# from nanoGPT. Changes made for this project:
#   - GPTConfig uses context_len instead of block_size
#   - Default scale reduced to n_layer=4, n_head=4, n_embd=128 (~1.5M params)
#     so all five tokenizers can be compared within a reasonable time budget
#   - vocab_size is set at construction time from the loaded tokenizer
#   - num_parameters() helper added for reporting

import math
import torch
import torch.nn as nn
from torch.nn import functional as F
from dataclasses import dataclass


# Settings for the size of the model
@dataclass
class GPTConfig:
    vocab_size: int = 4000
    context_len: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):

    def __init__(self, cfg):

        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0  # each head needs an equal slice
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.dropout = cfg.dropout

        # Single matrix produces Q, K, V in one pass rather than three separate projections
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        # projects the joined heads back to the embedding size
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        # Causal mask  - position i can only attend to positions <= i
        # Stored as a buffer so it moves to the correct device automatically
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(cfg.context_len, cfg.context_len))
            .view(1, 1, cfg.context_len, cfg.context_len),
        )

    def forward(self, x):

        # B = batch size, T = sequence length, C = embedding dimension
        B, T, C = x.size()
        head_size = C // self.n_head

        # Split the combined QKV projection back into three separate tensors
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        # Reshape to (batch, n_head, seq_len, head_size) so each head attends independently
        q = q.view(B, T, self.n_head, head_size).transpose(1, 2)
        k = k.view(B, T, self.n_head, head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_size).transpose(1, 2)

        # Scaled dot-product attention: dividing by sqrt(head_size) keeps gradients stable
        scale = 1.0 / math.sqrt(head_size)
        att = (q @ k.transpose(-2, -1)) * scale
        # Mask out future positions by setting them to -inf before softmax
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)  # randomly drop some attention weights

        # Weighted sum of values, then merge all heads back into a single vector
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # final projection then dropout
        return self.resid_drop(self.c_proj(y))


class MLP(nn.Module):

    def __init__(self, cfg):

        super().__init__()
        # Expand to 4x the embedding size then project back  - standard transformer MLP ratio
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        # GELU is smoother than ReLU and is standard in modern transformers
        self.act = nn.GELU()

    def forward(self, x):

        # expand then activate then shrink back
        return self.drop(self.proj(self.act(self.fc(x))))


class Block(nn.Module):

    def __init__(self, cfg):

        super().__init__()
        # Pre-LayerNorm: normalise before attention/MLP rather than after (more stable training)
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.mlp = MLP(cfg)

    def forward(self, x):

        # Residual connections allow gradients to flow directly through the network
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))

        return x


class GPT(nn.Module):

    def __init__(self, cfg):

        super().__init__()
        self.cfg = cfg

        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(cfg.vocab_size, cfg.n_embd),  # token embeddings
            "wpe": nn.Embedding(cfg.context_len, cfg.n_embd),  # position embeddings
            "drop": nn.Dropout(cfg.dropout),
            "h": nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)]),
            "ln_f": nn.LayerNorm(cfg.n_embd),
        })
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # Weight tying: the output projection shares weights with the token embedding table
        # This halves the parameter count for the largest component and improves generalisation
        self.transformer["wte"].weight = self.lm_head.weight

        # run the custom init on every layer
        self.apply(self._init_weights)

    def _init_weights(self, module):

        # Small normal initialisation keeps activations in a reasonable range at the start
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):

        # batch size and sequence length
        B, T = idx.size()
        # cant go past the context length
        assert T <= self.cfg.context_len, f"Sequence length {T} exceeds context_len {self.cfg.context_len}"

        # position index for each token
        pos = torch.arange(T, device=idx.device)
        # Sum token and position embeddings to give the model both identity and order information
        x = self.transformer["drop"](
            self.transformer["wte"](idx) + self.transformer["wpe"](pos)
        )
        # go through the transformer blocks
        for block in self.transformer["h"]:

            x = block(x)

        # One last layer norm before the output
        x = self.transformer["ln_f"](x)
        # Project from embedding space back to a probability distribution over the vocabulary
        logits = self.lm_head(x)

        loss = None
        if targets is not None:

            # Cross-entropy over every position in every sequence in the batch
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    # Total number of weights in the model
    def num_parameters(self):

        return sum(p.numel() for p in self.parameters())
