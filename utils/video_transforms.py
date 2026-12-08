#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Minimal clip-level PIL video transforms with consistent temporal sampling.

This is a fallback for ``torchvideotransforms``. Every random decision is
sampled once per clip and applied to all frames, so the clip does not flicker.
Inputs are lists of PIL images; output of :class:`ClipToTensor` is C x T x H x W.
"""

from __future__ import annotations

import random

import torch
import torchvision.transforms.functional as TF


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, frames):
        for transform in self.transforms:
            frames = transform(frames)
        return frames


class RandomHorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, frames):
        if random.random() < self.p:
            frames = [TF.hflip(frame) for frame in frames]
        return frames


class Resize:
    def __init__(self, size):
        self.size = size

    def __call__(self, frames):
        return [TF.resize(frame, self.size, antialias=True) for frame in frames]


class RandomRotation:
    def __init__(self, degrees):
        self.degrees = degrees

    def __call__(self, frames):
        angle = random.uniform(-self.degrees, self.degrees)
        return [TF.rotate(frame, angle) for frame in frames]


class ColorJitter:
    def __init__(self, brightness=0, contrast=0, saturation=0, hue=0):
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue

    @staticmethod
    def _factor(value):
        if value is None or value == 0:
            return 1.0
        if isinstance(value, (tuple, list)):
            return random.uniform(value[0], value[1])
        return random.uniform(max(0.0, 1.0 - value), 1.0 + value)

    def __call__(self, frames):
        brightness = self._factor(self.brightness)
        contrast = self._factor(self.contrast)
        saturation = self._factor(self.saturation)
        hue = random.uniform(-self.hue, self.hue) if self.hue else 0.0
        output = []
        for frame in frames:
            frame = TF.adjust_brightness(frame, brightness)
            frame = TF.adjust_contrast(frame, contrast)
            frame = TF.adjust_saturation(frame, saturation)
            if hue:
                frame = TF.adjust_hue(frame, hue)
            output.append(frame)
        return output


class RandomCrop:
    def __init__(self, size):
        self.size = (size, size) if isinstance(size, int) else tuple(size)

    def __call__(self, frames):
        width, height = frames[0].size
        crop_h, crop_w = self.size
        if width < crop_w or height < crop_h:
            frames = [
                TF.resize(
                    frame,
                    [max(height, crop_h), max(width, crop_w)],
                    antialias=True,
                )
                for frame in frames
            ]
            width, height = frames[0].size
        top = random.randint(0, height - crop_h)
        left = random.randint(0, width - crop_w)
        return [TF.crop(frame, top, left, crop_h, crop_w) for frame in frames]


class CenterCrop:
    def __init__(self, size):
        self.size = (size, size) if isinstance(size, int) else tuple(size)

    def __call__(self, frames):
        return [TF.center_crop(frame, self.size) for frame in frames]


class ClipToTensor:
    def __call__(self, frames):
        return torch.stack([TF.to_tensor(frame) for frame in frames], dim=1)


class Normalize:
    def __init__(self, mean, std):
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1, 1)

    def __call__(self, clip):
        if clip.ndim == 4 and clip.shape[0] != 3 and clip.shape[1] == 3:
            # Defensive support for T x C x H x W tensors.
            clip = clip.permute(1, 0, 2, 3)
        return (clip - self.mean) / self.std
