#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Pre-build the on-disk frame cache so the first training epoch is already
fast (and every epoch afterwards).

For every clip in the train and test splits this decodes *once*, applies the
deterministic ``Resize`` prefix of the transform pipeline, and writes a uint8
``.npy`` array under::

    <cache_dir>/<dataset>/L<frame_length>_R<resolution>/<md5>.npy

Already-cached clips are skipped (cache hit -> no decode), so the script is
idempotent and resumable: kill it and re-run, only the missing clips are built.

At training time each clip is looked up in the cache first; on a miss it falls
back to decoding the original video and writes the cache entry (see
``utils/cache.py``). Building the cache up front with this script means epoch 1
does not pay the decode cost.

Datasets that load pre-extracted features (``fisv`` / ``logo`` / ``rg`` and
their ``_pair`` variants) do no video decoding, so they write nothing here.

Example
-------
::

    python tools/build_cache.py --config configs/finegym-usdl-112.yaml \\
        --cache_dir /data/hanzhang/AQA-Benchmark/cache --num_workers 8
"""

import os
import sys
import time

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from utils.parser import ParseArgs  # noqa: E402
from utils.misc import worker_init_fn  # noqa: E402

# Datasets that load pre-extracted .npy features -- nothing to cache.
FEATURE_DATASETS = {"fisv", "fisv_pair", "fisv1", "fisv2", "logo", "logo_pair",
                    "rg", "rg_pair", "rg1", "rg2", "rg3", "rg4"}


class _Log(object):
    """Minimal stand-in for the training logger (datasets call args.logger)."""

    def info(self, msg="", *a, **k):
        print(msg)

    def debug(self, *a, **k):
        pass

    def warning(self, msg="", *a, **k):
        print("[warn] " + str(msg))

    def error(self, msg="", *a, **k):
        print("[error] " + str(msg))

    def __getattr__(self, name):
        return lambda *a, **k: None


def count_npy(root):
    if not root or not os.path.isdir(root):
        return 0
    total = 0
    for _, _, files in os.walk(root):
        total += sum(1 for f in files if f.endswith(".npy"))
    return total


def dir_size(root):
    total = 0
    if not root or not os.path.isdir(root):
        return 0
    for dp, _, files in os.walk(root):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(dp, f))
            except OSError:
                pass
    return total


def _discard(batch):
    """Collate fn that drops the batch -- we only need __getitem__ to run."""
    return None


def iter_dataset(ds, num_workers, desc):
    """Touch every sample so cache misses get written; hits stay cheap."""
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        collate_fn=_discard,
        worker_init_fn=worker_init_fn if num_workers > 0 else None,
    )
    try:
        from tqdm import tqdm  # optional dependency
        iterator = tqdm(loader, total=len(ds), desc=desc)
        use_tqdm = True
    except Exception:
        iterator = loader
        use_tqdm = False

    t0 = time.time()
    n = 0
    for _ in iterator:
        n += 1
        if not use_tqdm and n % 200 == 0:
            print(f"  {desc}: {n}/{len(ds)}")
    return n, time.time() - t0


def main():
    args = ParseArgs().args

    if not getattr(args, "cache_dir", None):
        print("ERROR: --cache_dir is required (pass it on the CLI or set "
              "cache_dir in the config yaml). Aborting.")
        sys.exit(1)

    # Force a full run: debug mode truncates the split to 64 samples.
    args.debug = False
    args.logger = _Log()

    # ``datasets/__init__.py`` aliases every dataset class as a lowercase
    # attribute (``from .finegym import FineGym as finegym``), so the class is
    # reached via getattr on the package. pydoc.locate would resolve the dotted
    # path to the *submodule* (not callable), so prefer the attribute lookup.
    import datasets as _datasets_pkg
    dataset_cls = getattr(_datasets_pkg, args.dataset, None)
    if not callable(dataset_cls):
        from pydoc import locate
        dataset_cls = locate("datasets." + args.dataset)
    if not callable(dataset_cls):
        print(f"ERROR: cannot locate dataset class for '{args.dataset}'. "
              "Aborting.")
        sys.exit(1)

    cache_root = args.cache_dir
    before = count_npy(cache_root)
    num_workers = int(getattr(args, "num_workers", 4) or 4)
    resolution = getattr(args, "resolution", 224)

    print(f"Cache dir : {cache_root}")
    print(f"Dataset   : {args.dataset}")
    print(f"Frames    : {args.frame_length}   Resolution: {resolution}")
    print(f"Workers   : {num_workers}")
    print(f"Before    : {before} cached clip(s)")

    if args.dataset in FEATURE_DATASETS:
        print(f"NOTE: '{args.dataset}' loads pre-extracted features and does "
              "no video decoding -- nothing to cache. Done.")
        return

    # Build train (subset=None -> uses args.phase) then test (subset="test").
    overall_t0 = time.time()
    specs = [("train", None), ("test", "test")]
    for label, subset in specs:
        if subset is None:
            args.phase = "train"
            ds = dataset_cls(args)
        else:
            ds = dataset_cls(args, subset=subset)
        print(f"\n[{label}] {len(ds)} sample(s)")
        n, dt = iter_dataset(ds, num_workers, f"{label}-{args.dataset}")
        print(f"[{label}] done: touched {n} sample(s) in {dt:.1f}s")
        del ds

    after = count_npy(cache_root)
    print(f"\nAfter     : {after} cached clip(s)  (+{after - before} new)")
    print(f"Cache size: {dir_size(cache_root) / 1e6:.1f} MB")
    print(f"Total time: {time.time() - overall_t0:.1f}s")
    print("BUILD_CACHE_DONE")


if __name__ == "__main__":
    main()
