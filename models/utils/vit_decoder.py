#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Lightweight cross-attention decoder used by T2CR.

Adapted from https://github.com/XuHuangbiao/T2CR. ``timm.DropPath`` is
replaced by a local implementation so the model has no timm version coupling.
"""

import torch
import torch.nn as nn


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class CrossAttention(nn.Module):
    def __init__(self, dim, out_dim, num_heads=8, qkv_bias=False, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        if out_dim % num_heads != 0:
            raise ValueError("out_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.out_dim = out_dim
        head_dim = out_dim // num_heads
        self.scale = head_dim ** -0.5
        self.q_map = nn.Linear(dim, out_dim, bias=qkv_bias)
        self.k_map = nn.Linear(dim, out_dim, bias=qkv_bias)
        self.v_map = nn.Linear(dim, out_dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(out_dim, out_dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, q, v):
        b, n, _ = q.shape
        nk = v.size(1)
        q = self.q_map(q).view(b, n, self.num_heads, -1).permute(0, 2, 1, 3)
        k = self.k_map(v).view(b, nk, self.num_heads, -1).permute(0, 2, 1, 3)
        v = self.v_map(v).view(b, nk, self.num_heads, -1).permute(0, 2, 1, 3)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(b, n, self.out_dim)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class DecoderBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, drop=0.0, attn_drop=0.0, drop_path=0.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_v = nn.LayerNorm(dim)
        self.attn = CrossAttention(
            dim, dim, num_heads=num_heads, attn_drop=attn_drop, proj_drop=drop
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), drop=drop)

    def forward(self, q, v):
        q = q + self.drop_path(self.attn(self.norm_q(q), self.norm_v(v)))
        q = q + self.drop_path(self.mlp(self.norm2(q)))
        return q


class MobileViTv2Attention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.fc_i = nn.Linear(d_model, 1)
        self.fc_k = nn.Linear(d_model, d_model)
        self.fc_v = nn.Linear(d_model, d_model)
        self.fc_o = nn.Linear(d_model, d_model)

    def forward(self, x):
        weight_i = torch.softmax(self.fc_i(x), dim=1)
        context = torch.sum(weight_i * self.fc_k(x), dim=1, keepdim=True)
        out = self.fc_v(x) * context
        return self.fc_o(out)


class DecoderFuser(nn.Module):
    def __init__(self, dim=64, num_heads=8, num_layers=3, full_dim=10, thin_dim=8):
        super().__init__()
        self.model = nn.ModuleList(
            [DecoderBlock(dim, num_heads) for _ in range(num_layers)]
        )
        self.sa = MobileViTv2Attention(d_model=dim)
        self.conv1 = nn.Conv1d(full_dim, full_dim, 1)
        self.conv2 = nn.Conv1d(full_dim, full_dim, 1)

    def forward(self, q, v):
        if q.shape[1] == 20:
            q1, q2 = torch.chunk(q, 2, dim=1)
            v1, v2 = torch.chunk(v, 2, dim=1)
            q = torch.cat([self.conv1(q1), self.conv2(q2)], dim=1)
            v = torch.cat([self.conv1(v1), self.conv2(v2)], dim=1)
        else:
            q = self.conv1(q)
            v = self.conv2(v)
        q = self.sa(q) + q
        v = self.sa(v) + v
        for layer in self.model:
            q = layer(q, v)
        return q


# Backwards-compatible name used by the original head import.
decoder_fuser = DecoderFuser
