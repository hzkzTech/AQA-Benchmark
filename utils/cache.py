#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""On-disk cache for pre-decoded video frames.

Each dataset decodes a clip once (the expensive part: MP4 seek/decode or
per-frame JPEG decode), applies the deterministic *prefix* of the transform
pipeline (``Resize``), and stores the result as a uint8 ``.npy`` array under
``<cache_dir>/<dataset>/L<frames>_R<resolution>/<md5>.npy``.

At training time the cache is consulted first; on a hit only the cheap
*suffix* (random augmentation + tensor conversion + normalization) runs, which
preserves augmentation diversity across epochs while removing the decode
bottleneck. When ``cache_dir`` is unset the original full transform pipeline
is used unchanged.
"""

from __future__ import annotations

import hashlib
import os

import numpy as np
from PIL import Image


def _cache_token(*parts):
    raw = "|".join(str(p) for p in parts)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:16]


def cache_dir_for(args, dataset_name, cache_length, resolution):
    cache_root = getattr(args, "cache_dir", None)
    if not cache_root:
        return None
    return os.path.join(
        str(cache_root), dataset_name, f"L{int(cache_length)}_R{int(resolution)}"
    )


def cache_path(args, dataset_name, sample_key, cache_length, resolution):
    folder = cache_dir_for(args, dataset_name, cache_length, resolution)
    if folder is None:
        return None
    return os.path.join(folder, _cache_token(sample_key) + ".npy")


def load_preprocessed(path):
    """Return a list of ``PIL.Image`` or ``None`` if missing / corrupt."""
    if not path or not os.path.isfile(path):
        return None
    try:
        arr = np.load(path)  # T x H x W x 3 uint8
    except Exception:
        return None
    if arr.ndim != 4:
        return None
    return [Image.fromarray(arr[i]) for i in range(arr.shape[0])]


def save_preprocessed(path, pil_images):
    if not path:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr = np.stack(
        [np.asarray(im.convert("RGB")) for im in pil_images], axis=0
    )  # T x H x W x 3 uint8
    # Write via a file handle so np.save does not append a second ".npy"
    # suffix (which would break the atomic os.replace below). The tmp name is
    # unique per process so concurrent workers building the same clip never
    # clash on the tmp file; os.replace is atomic on the same filesystem, so a
    # lost race still leaves a valid, fully-written file in place.
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def transform_cached(
    args,
    dataset_name,
    sample_key,
    raw_builder,
    pre_trans,
    post_trans,
    full_trans,
    cache_length,
    resolution,
    select_fn=None,
):
    """Load-or-build the video tensor through the on-disk frame cache.

    Parameters
    ----------
    raw_builder : callable -> list[PIL.Image]
        Decodes the *cache unit* (``cache_length`` frames). Invoked only on a
        cache miss, so hits skip all decode work.
    pre_trans : deterministic transform applied to the cache unit before save.
    post_trans : transform applied at load time (keeps random augmentation).
    full_trans : the original full pipeline; used when the cache is disabled
        so behavior is unchanged.
    cache_length : number of frames stored (may exceed ``frame_length`` when a
        dataset keeps a wider window for random temporal selection).
    resolution : the spatial resolution the cache was built at.
    select_fn : callable(list[PIL]) -> list[PIL], optional
        Picks ``frame_length`` frames from the cached window at load time
        (e.g. MTL's random temporal shift). Defaults to identity.
    """
    if select_fn is None:
        select_fn = lambda frames: frames

    path = cache_path(args, dataset_name, sample_key, cache_length, resolution)
    if path is not None:
        cached = load_preprocessed(path)
        if cached is not None:
            return post_trans(select_fn(cached))

    raw = raw_builder()
    if path is None:
        return full_trans(select_fn(raw))

    window = pre_trans(raw)
    save_preprocessed(path, window)
    return post_trans(select_fn(window))
