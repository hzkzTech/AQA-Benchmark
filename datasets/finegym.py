#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""FineGym-AQA event-clip dataset for AQA-Benchmark.

The released event clips are named ``<video_id>_<event_id>.mp4`` and are all
stored in one directory (the same layout as ``event_TEST``). Scores and event
ids come from the JSONL files generated under ``Data/FineGym-AQA``.
"""

from __future__ import annotations

import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from utils.cache import transform_cached
from utils.misc import get_video_trans, get_pre_post_trans


class FineGym(torch.utils.data.Dataset):
    def __init__(self, args, subset=None):
        random.seed(args.seed)
        np.random.seed(args.seed)
        self.args = args
        self.phase = args.phase if subset is None else subset
        self.logger = getattr(args, "logger", None)
        self._log(f"- {self.phase} dataset loading")

        resolution = getattr(args, "resolution", 224)
        self.resolution = resolution
        self.transforms = get_video_trans(self.phase, resolution=resolution)
        self.pre_trans, self.post_trans = get_pre_post_trans(
            self.phase, resolution=resolution
        )
        self.length = args.frame_length
        self.data_root = str(args.data_root)
        self.score_type = getattr(args, "score_type", "total")
        self.usingDD = bool(getattr(args, "usingDD", False))
        self.event_ids = getattr(args, "event_ids", None)
        self.video_exts = getattr(
            args,
            "video_exts",
            (".mp4", ".mkv", ".webm", ".avi", ".mov", ".m4v"),
        )

        self._video_index = None
        self.records = self.read_jsonl(args.label_path)
        self.records_by_id = {r["sample_id"]: r for r in self.records}
        if len(self.records_by_id) != len(self.records):
            raise ValueError("Duplicate sample_id in FineGym annotation file")

        split_path = args.test_split if self.phase == "test" else args.train_split
        split_ids = self.read_split(split_path)
        self.samples = self._build_samples(split_ids)

    def _log(self, message):
        if self.logger is not None:
            self.logger.info(message)

    @staticmethod
    def read_jsonl(path):
        records = []
        with open(path, "r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if "sample_id" not in row:
                    row["sample_id"] = f"{row['video_id']}_{row['event_id']}"
                if "score" not in row:
                    row["score"] = {"total": row.get("total")}
                records.append(row)
        return records

    @staticmethod
    def read_split(path):
        path = str(path)
        if path.endswith(".pkl"):
            import pickle

            with open(path, "rb") as f:
                return pickle.load(f)
        with open(path, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]

    def _score_value(self, record):
        scores = record.get("score") or {}
        key = {
            "difficulty": "diff",
            "difficulty_score": "diff",
            "execution": "execution",
            "e_score": "execution",
            "diff": "diff",
            "total": "total",
            "final_score": "total",
        }.get(self.score_type, self.score_type)
        value = scores.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return None

    def _difficulty_value(self, record):
        value = (record.get("score") or {}).get("diff")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            value = float(value)
            return value if value > 0 else None
        return None

    def _build_samples(self, split_ids):
        samples = []
        missing_annotations = set()
        missing_scores = 0
        wrong_event = 0
        allowed_events = None
        if self.event_ids is not None:
            allowed_events = {int(e) for e in self.event_ids}

        for sample_id in split_ids:
            record = self.records_by_id.get(sample_id)
            if record is None:
                missing_annotations.add(sample_id)
                continue
            if allowed_events is not None and int(record["event"]) not in allowed_events:
                wrong_event += 1
                continue
            if self._score_value(record) is None:
                missing_scores += 1
                continue
            if self.usingDD and self._difficulty_value(record) is None:
                missing_scores += 1
                continue
            samples.append(record)

        if missing_annotations:
            examples = sorted(missing_annotations)[:5]
            raise KeyError(
                f"{len(missing_annotations)} split ids are absent from label_path; "
                f"examples: {examples}"
            )
        if missing_scores:
            self._log(
                f"- Skipped {missing_scores} samples without valid "
                f"score_type={self.score_type!r}"
                + (" and difficulty" if self.usingDD else "")
            )
        if wrong_event:
            self._log(f"- Skipped {wrong_event} samples outside event_ids={self.event_ids}")
        samples = self._filter_existing_videos(samples)
        if not samples:
            raise RuntimeError(
                f"No usable FineGym samples for phase={self.phase}, "
                f"score_type={self.score_type}, usingDD={self.usingDD}. "
                f"Check that the video files exist under {self.data_root!r}."
            )
        return samples

    def _record_missing(self, sample_id, reason):
        """Append a skipped-sample record to the run-level report file.

        Safe to call from the main process or from DataLoader workers: each
        record is a single small append write, so concurrent workers do not
        interleave lines on POSIX. A missing report path simply disables
        recording (used by unit tests that build a bare dataset).
        """
        path = getattr(self.args, "missing_data_file", None)
        if not path:
            return
        try:
            with open(path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([self.phase, sample_id, reason])
        except Exception:
            pass

    def _filter_existing_videos(self, samples):
        """Drop samples whose video file is absent, so training never aborts.

        Missing files are recorded to the run report and summarized once all
        epochs finish (see ``Processor.report_missing_data``).
        """
        kept = []
        for record in samples:
            try:
                self.resolve_video_path(record)
                kept.append(record)
            except FileNotFoundError:
                self._record_missing(record.get("sample_id", "?"), "video_not_found")
            except Exception as error:  # pragma: no cover - defensive
                self._record_missing(
                    record.get("sample_id", "?"),
                    f"path_error:{type(error).__name__}",
                )
        dropped = len(samples) - len(kept)
        if dropped:
            self._log(
                f"- Dropped {dropped} sample(s) in phase={self.phase} whose video "
                f"file is missing; they will be reported at the end of the run."
            )
        return kept

    def _build_video_index(self):
        """Index nested event directories lazily, without touching the labels."""
        index = {}
        for dirpath, _, filenames in os.walk(self.data_root):
            for filename in filenames:
                stem, ext = os.path.splitext(filename)
                if ext.lower() in self.video_exts and stem not in index:
                    index[stem] = os.path.join(dirpath, filename)
        self._video_index = index
        return index

    def resolve_video_path(self, record):
        filename = record.get("filename") or f"{record['sample_id']}.mp4"
        candidates = [os.path.join(self.data_root, filename)]
        stem = os.path.splitext(filename)[0]
        candidates.extend(os.path.join(self.data_root, stem + ext) for ext in self.video_exts)
        for path in candidates:
            if os.path.isfile(path) and os.path.getsize(path) > 0:
                return path

        # Fallback for events_scored/<event_or_video>/<clip>.mp4 layouts.
        if self._video_index is None:
            self._build_video_index()
        path = self._video_index.get(stem)
        if path and os.path.getsize(path) > 0:
            return path
        raise FileNotFoundError(
            f"FineGym event video {stem!r} not found under {self.data_root!r}. "
            "Expected <video_id>_<event_id>.mp4 either directly in data_root "
            "or in a nested subdirectory."
        )

    def _selected_frame_indices(self, frame_count):
        frame_count = max(int(frame_count), 1)
        if frame_count == 1:
            return np.zeros(self.length, dtype=np.int64)
        return np.linspace(0, frame_count - 1, self.length).astype(np.int64)

    def _frame_to_pil(self, frame_bgr):
        import cv2

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(frame_rgb)

    def _read_with_seek(self, cap, indices):
        import cv2

        frames = []
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if not ok or frame is None:
                return None
            frames.append(frame)
        return frames

    def _read_sequential(self, cap, indices):
        """Fallback for files whose container does not support accurate seeks."""
        import cv2

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        wanted = {}
        for position, index in enumerate(indices):
            wanted.setdefault(int(index), []).append(position)
        frames = [None] * len(indices)
        decoded = 0
        frame_index = 0
        max_index = max(int(i) for i in indices)
        while frame_index <= max_index:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame_index in wanted:
                for position in wanted[frame_index]:
                    frames[position] = frame
                decoded += len(wanted[frame_index])
            frame_index += 1
            if decoded >= len(indices):
                break
        return frames

    def _zero_video(self):
        """A black clip run through the same transform pipeline as real data.

        Used only as a last-resort fallback for files that exist but cannot be
        decoded, so a corrupt clip never aborts the whole epoch.
        """
        black = Image.new("RGB", (self.resolution, self.resolution))
        return self.transforms([black] * self.length)

    def load_video(self, record):
        try:
            return transform_cached(
                self.args,
                "finegym",
                record["sample_id"],
                lambda: self._decode_raw(record),
                self.pre_trans,
                self.post_trans,
                self.transforms,
                self.length,
                self.resolution,
            )
        except Exception as error:
            # The existence filter already passed, so this is a corrupt /
            # truncated container. Record it and return a neutral clip instead
            # of raising, which would propagate through the DataLoader and
            # abort the entire run.
            self._record_missing(
                record.get("sample_id", "?"),
                f"decode_error:{type(error).__name__}",
            )
            return self._zero_video()

    def _decode_raw(self, record):
        """Decode the MP4 into ``self.length`` PIL frames (no transform).

        Only called on a cache miss, so the expensive MP4 seek/decode runs
        once per clip instead of once per epoch.
        """
        import cv2

        video_path = self.resolve_video_path(record)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open FineGym video: {video_path}")
        try:
            frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            indices = self._selected_frame_indices(frame_count)
            frames = self._read_with_seek(cap, indices)
            if frames is None:
                cap.release()
                cap = cv2.VideoCapture(video_path)
                frames = self._read_sequential(cap, indices)
        finally:
            cap.release()

        # A few truncated clips report an incorrect frame count. Repeat the
        # last decoded frame rather than dropping the whole training sample.
        valid = [frame for frame in frames if frame is not None] if frames else []
        if not valid:
            raise RuntimeError(f"No decodable frames in FineGym video: {video_path}")
        last_frame = valid[-1]
        frames = [frame if frame is not None else last_frame for frame in frames]
        return [self._frame_to_pil(frame) for frame in frames]

    def __getitem__(self, index):
        record = self.samples[index]
        score = self._score_value(record)
        difficulty = self._difficulty_value(record)
        if difficulty is None:
            # usingDD=False ignores this value. Keeping a neutral 1.0 also
            # makes the generic collation code safe.
            difficulty = 1.0
        data = {
            "video": self.load_video(record),
            "score": score,
            "difficulty": difficulty,
            "completeness": score / difficulty,
            "event": int(record["event"]),
        }
        return data

    def __len__(self):
        if self.args.debug:
            return min(32, len(self.samples))
        return len(self.samples)
