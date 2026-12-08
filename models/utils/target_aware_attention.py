#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Target-aware attention used by T2CR.

Adapted from https://github.com/XuHuangbiao/T2CR (MIT-style research code).
Only the modules required by the benchmark are included.
"""

import torch
import torch.nn as nn


class SELayer1d(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # x: B, C, T
        y = self.avg_pool(x).view(x.size(0), x.size(1))
        y = self.fc(y).view(x.size(0), x.size(1), 1)
        return x * y.expand_as(x)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.5):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=False)
        self.act = nn.ReLU6()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=False)
        self.drop = nn.Dropout(drop, inplace=True)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class ChannelAttention(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.se = nn.Sequential(
            nn.Conv1d(channel, channel // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv1d(channel // reduction, channel, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out = self.se(self.max_pool(x))
        avg_out = self.se(self.avg_pool(x))
        return self.sigmoid(max_out + avg_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv1d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_result, _ = torch.max(x, dim=1, keepdim=True)
        avg_result = torch.mean(x, dim=1, keepdim=True)
        result = torch.cat([max_result, avg_result], 1)
        return self.sigmoid(self.conv(result))


class CBAMBlock(nn.Module):
    def __init__(self, channel=10, reduction=10, kernel_size=3):
        super().__init__()
        self.ca = ChannelAttention(channel=channel, reduction=reduction)
        self.sa = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x):
        residual = x
        out = x * self.ca(x)
        out = out * self.sa(out)
        return out + residual


class TAA(nn.Module):
    """Split a 2B tensor into target/exemplar and enhance each sequence."""

    def __init__(self, conv_input=1024, hidden_dim=64):
        super().__init__()
        self.selayer = SELayer1d(conv_input)
        self.inconv = DoubleConv(8, 10)
        self.fc1 = nn.Linear(conv_input, 256)
        self.fc2 = nn.Linear(256, hidden_dim)
        self.activation = nn.ReLU()
        self.mlp = Mlp(hidden_dim)
        self.cbam = CBAMBlock(10, 10, 3)
        self.fc_score = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x: B, T, C. For the thin clip stream T=8 and C=1024.
        if x.shape[1] == 8:
            x = self.inconv(x)
        attn = self.selayer(x.permute(0, 2, 1)).permute(0, 2, 1)
        x = self.cbam(attn)
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        score = self.fc_score(x).mean(1)

        x1, x2 = torch.chunk(x, 2, dim=0)
        score1, score2 = torch.chunk(score, 2, dim=0)
        return x1, x2, score1, score2, None, None
