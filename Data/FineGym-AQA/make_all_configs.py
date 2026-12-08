#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Create all-10-event variants of the default women's FineGym configs.

Usage (from the repository root):
    python Data/FineGym-AQA/make_all_configs.py

The generated files are named ``finegym-all-<model>-112.yaml`` and are fully
self-contained. The default women's configs are never modified.
"""

from pathlib import Path

import yaml


def main():
    data_dir = Path(__file__).resolve().parent
    config_dir = data_dir.parents[1] / "configs"
    for source in sorted(config_dir.glob("finegym-*-112.yaml")):
        if source.name.startswith("finegym-all-"):
            continue
        config = yaml.safe_load(source.read_text(encoding="utf-8"))
        model = source.stem.split("-")[1]
        # Keep the deployment paths portable: these configs are intended for
        # the server layout documented in README.md, not the local workstation.
        server_data_dir = "/data/hanzhang/AQA-Benchmark/Data/FineGym-AQA"
        config["label_path"] = f"{server_data_dir}/all_events.jsonl"
        config["train_split"] = f"{server_data_dir}/all_train.txt"
        config["test_split"] = f"{server_data_dir}/all_test.txt"
        config["event_ids"] = list(range(1, 11))
        target = config_dir / f"finegym-all-{model}-112.yaml"
        target.write_text(
            "# All 10 FineGym apparatus (women's and men's); generated from "
            f"{source.name}.\n"
            + yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        print(target.name)


if __name__ == "__main__":
    main()
