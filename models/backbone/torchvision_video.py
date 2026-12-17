#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Torchvision video backbones (R2Plus1D / R3D / MC3) wrapped for AQA.

The repository already pins torchvision, so these backbones need no extra
environment setup. They take clips of shape ``(N, 3, T, H, W)`` and return
``(N, 512)`` pooled features, matching the ``features`` contract expected by
``AQA.get_clip_features``.
"""

import torch
import torch.nn as nn

from torchvision import models as tv_models


_WEIGHTS_CLASS = {
    "r2plus1d_18": "R2Plus1D_18_Weights",
    "r3d_18": "R3D_18_Weights",
    "mc3_18": "MC3_18_Weights",
}


def _build_torchvision_video(model_name, pretrained):
    builder = getattr(tv_models.video, model_name)
    weights = None
    if pretrained:
        weights_cls = getattr(tv_models.video, _WEIGHTS_CLASS[model_name], None)
        if weights_cls is not None:
            weights = weights_cls.KINETICS400_V1
    try:
        return builder(weights=weights)
    except TypeError:
        # Older torchvision releases use the ``pretrained`` flag.
        return builder(pretrained=pretrained)


class TorchvisionVideoBackbone(nn.Module):
    """Generic wrapper replacing the 400-class head with a feature extractor."""

    def __init__(
        self,
        model_name="r2plus1d_18",
        pretrained=True,
        pretrained_path=None,
        **kwargs
    ):
        super(TorchvisionVideoBackbone, self).__init__()
        self.model_name = model_name
        # Weights are handled here (torchvision pretrained weights or a local
        # ``pretrained_path``), so AQA.load_pretrained must not re-load them.
        self.skip_pretrained_load = True
        model = _build_torchvision_video(
            model_name, pretrained=bool(pretrained) and not pretrained_path
        )
        self.feature_dim = model.fc.in_features
        model.fc = nn.Identity()
        self.model = model

        if pretrained_path:
            state = torch.load(pretrained_path, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            if isinstance(state, dict) and isinstance(state.get("model"), dict):
                state = state["model"]
            state = {
                (k[len("model.") :] if k.startswith("model.") else k): v
                for k, v in state.items()
            }
            self.model.load_state_dict(state, strict=False)

    def get_logits_dim(self):
        return self.feature_dim

    def forward(self, inp):
        return self.model(inp)


class R2Plus1D18(TorchvisionVideoBackbone):
    def __init__(self, **kwargs):
        super(R2Plus1D18, self).__init__(model_name="r2plus1d_18", **kwargs)


class R3D18(TorchvisionVideoBackbone):
    def __init__(self, **kwargs):
        super(R3D18, self).__init__(model_name="r3d_18", **kwargs)


class MC318(TorchvisionVideoBackbone):
    def __init__(self, **kwargs):
        super(MC318, self).__init__(model_name="mc3_18", **kwargs)
