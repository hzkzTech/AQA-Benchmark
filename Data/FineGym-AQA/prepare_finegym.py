#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Prepare AQA-Benchmark annotations and leakage-free splits for FineGym-AQA.

The input manifest is the JSONL file released with FineGym-AQA. Every row
describes one trimmed event clip. The output JSONL keeps the original score
fields and adds a stable sample id and the expected MP4 filename.

FineGym's official gym99/gym288 lists are element-level. The same routine-level
event can occur in both train and validation lists, so those lists must not be
used directly for event-level AQA. Instead, the splits generated here are
grouped by source YouTube id: no source video appears in both train and test.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


WOMEN_EVENTS = (1, 2, 3, 4)
ALL_EVENTS = tuple(range(1, 11))
EVENT_NAMES = {
    1: "VT_women",
    2: "FX_women",
    3: "BB_women",
    4: "UB_women",
    5: "FX_men",
    6: "PH_men",
    7: "SR_men",
    8: "VT_men",
    9: "PB_men",
    10: "HB_men",
}


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    workspace_dir = script_dir.parents[2]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--manifest",
        type=Path,
        default=workspace_dir / "FineGym-AQA/data/manifests/events.jsonl",
        help="Path to FineGym-AQA events.jsonl.",
    )
    p.add_argument("--output-dir", type=Path, default=script_dir)
    p.add_argument("--test-ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=None, help="Fixed seed; default searches 0..999.")
    return p.parse_args()


def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            score = row.get("score") or {}
            total = score.get("total")
            if not isinstance(total, (int, float)) or isinstance(total, bool):
                raise ValueError(f"Missing numeric total score at {path}:{line_number}")
            timestamps = row.get("timestamps") or []
            duration = None
            if timestamps and len(timestamps[0]) >= 2:
                duration = float(timestamps[0][1]) - float(timestamps[0][0])
            sample_id = f"{row['video_id']}_{row['event_id']}"
            clean = {
                "sample_id": sample_id,
                "video_id": row["video_id"],
                "event_id": row["event_id"],
                "filename": f"{sample_id}.mp4",
                "event": int(row["event"]),
                "timestamps": timestamps,
                "duration": duration,
                "segments": row.get("segments"),
                "score": {
                    "total": float(total),
                    "diff": score.get("diff"),
                    "execution": score.get("execution"),
                    "nd": score.get("nd"),
                },
                "name": row.get("name"),
                "number": row.get("number"),
            }
            rows.append(clean)
    ids = [r["sample_id"] for r in rows]
    duplicates = [k for k, v in Counter(ids).items() if v > 1]
    if duplicates:
        raise ValueError(f"Duplicate event ids: {duplicates[:5]}")
    return rows


def choose_split(rows: list[dict], test_ratio: float, fixed_seed: int | None):
    by_video: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_video[row["video_id"]].append(row)
    video_ids = sorted(by_video)
    events = sorted({r["event"] for r in rows})
    total_by_event = Counter(r["event"] for r in rows)

    def evaluate(seed: int):
        rng = random.Random(seed)
        shuffled = video_ids.copy()
        rng.shuffle(shuffled)
        test_videos = set(shuffled[: max(1, round(len(shuffled) * test_ratio))])
        test_rows = [r for r in rows if r["video_id"] in test_videos]
        test_by_event = Counter(r["event"] for r in test_rows)
        deviations = {
            e: abs(test_by_event[e] / total_by_event[e] - test_ratio) for e in events
        }
        # Prefer balanced event ratios, then a total test size close to target.
        score = (
            max(deviations.values()),
            sum(deviations.values()),
            abs(len(test_rows) / len(rows) - test_ratio),
        )
        return score, test_videos, test_by_event, deviations

    seeds = [fixed_seed] if fixed_seed is not None else list(range(1000))
    best_seed = None
    best = None
    for seed in seeds:
        candidate = evaluate(seed)
        if best is None or candidate[0] < best[0]:
            best_seed = seed
            best = candidate
    _, test_videos, test_by_event, deviations = best
    train_rows = [r for r in rows if r["video_id"] not in test_videos]
    test_rows = [r for r in rows if r["video_id"] in test_videos]
    return train_rows, test_rows, {
        "seed": best_seed,
        "source_videos": len(video_ids),
        "test_source_videos": len(test_videos),
        "max_event_ratio_deviation": max(deviations.values()),
        "test_by_event": {str(e): test_by_event[e] for e in events},
        "total_by_event": {str(e): total_by_event[e] for e in events},
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_split(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in sorted(rows, key=lambda r: r["sample_id"]):
            f.write(row["sample_id"] + "\n")


def main() -> None:
    args = parse_args()
    rows = load_rows(args.manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "score": "score.total",
        "difficulty": "score.diff (may be missing; default configs set usingDD=False)",
        "video_layout": "data_root/<video_id>_<event_id>.mp4 (event_TEST layout)",
        "split_method": "grouped by source video, stratified approximately by apparatus",
        "official_element_split_note": (
            "FineGym gym99/gym288 lists are element-level and an event can occur in "
            "both train and validation; they are intentionally not used as event splits."
        ),
        "versions": {},
    }

    for prefix, events in (("women", WOMEN_EVENTS), ("all", ALL_EVENTS)):
        subset = [r for r in rows if r["event"] in events]
        train_rows, test_rows, info = choose_split(subset, args.test_ratio, args.seed)
        write_jsonl(args.output_dir / f"{prefix}_events.jsonl", subset)
        write_split(args.output_dir / f"{prefix}_train.txt", train_rows)
        write_split(args.output_dir / f"{prefix}_test.txt", test_rows)
        metadata["versions"][prefix] = {
            "events": list(events),
            "num_samples": len(subset),
            "num_train": len(train_rows),
            "num_test": len(test_rows),
            **info,
        }
        print(
            f"{prefix}: {len(subset)} events, train={len(train_rows)}, "
            f"test={len(test_rows)}, test_by_event={info['test_by_event']}"
        )

    with (args.output_dir / "split_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
