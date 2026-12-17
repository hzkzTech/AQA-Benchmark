#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Paired FineGym-AQA dataset for CoRe and T2CR."""

from __future__ import annotations

import random
from collections import defaultdict

import numpy as np
import torch

from .finegym import FineGym


class FineGymPair(FineGym):
    def __init__(self, args, subset=None):
        super().__init__(args, subset=subset)
        self.event_choosing = bool(
            getattr(
                args,
                "event_choosing",
                getattr(args, "dive_number_choosing", False),
            )
        )
        self.difficulty_choosing = bool(getattr(args, "difficulty_choosing", False))
        self.voter_number = int(getattr(args, "voter_number", 10))

        train_ids = self.read_split(args.train_split)
        self.train_samples = self._build_samples(train_ids)
        self.choose_list = self.train_samples
        self.event_dict = self._group_by(self.train_samples, "event")
        self.difficulty_dict = self._group_by(self.train_samples, "difficulty")

    def _group_by(self, samples, field):
        groups = defaultdict(list)
        for record in samples:
            if field == "event":
                key = int(record["event"])
            else:
                difficulty = self._difficulty_value(record)
                if difficulty is None:
                    continue
                key = difficulty
            groups[key].append(record)
        return dict(groups)

    def _completeness(self, record):
        score = self._score_value(record)
        difficulty = self._difficulty_value(record)
        if difficulty is None or difficulty <= 0:
            return score
        return score / difficulty

    def _candidates(self, sample):
        if self.event_choosing:
            candidates = self.event_dict.get(int(sample["event"]), [])
            if candidates:
                return candidates
        if self.difficulty_choosing and self.usingDD:
            difficulty = self._difficulty_value(sample)
            candidates = self.difficulty_dict.get(difficulty, [])
            if candidates:
                return candidates
        return self.train_samples

    def _random_exemplar(self, sample, exclude_self=False):
        candidates = self._candidates(sample).copy()
        if exclude_self and len(candidates) > 1:
            candidates = [r for r in candidates if r["sample_id"] != sample["sample_id"]]
        if not candidates:
            candidates = [r for r in self.train_samples if r["sample_id"] != sample["sample_id"]]
        if not candidates:
            return sample
        return random.choice(candidates)

    def _load_pair_target(self, record):
        score = self._score_value(record)
        difficulty = self._difficulty_value(record)
        if difficulty is None:
            difficulty = 1.0
        return {
            "target_video": self.load_video(record),
            "target_score": score,
            "target_difficulty": difficulty,
            "target_completeness": score / difficulty,
        }

    def __getitem__(self, index):
        sample = self.samples[index]
        score = self._score_value(sample)
        difficulty = self._difficulty_value(sample)
        if difficulty is None:
            difficulty = 1.0
        data = {
            "video": self.load_video(sample),
            "score": score,
            "difficulty": difficulty,
            "completeness": score / difficulty,
            "event": int(sample["event"]),
        }

        if self.phase == "train":
            target = self._random_exemplar(sample, exclude_self=True)
            data.update(self._load_pair_target(target))
            return data

        # Each test sample is compared with voter_number training exemplars.
        # Sampling with replacement is only a fallback when the training set
        # or a sport-specific group is smaller than voter_number.
        targets = []
        candidates = self._candidates(sample)
        if len(candidates) >= self.voter_number:
            targets = random.sample(candidates, self.voter_number)
        else:
            targets = candidates.copy()
            while len(targets) < self.voter_number and self.train_samples:
                targets.append(random.choice(self.train_samples))
            if not targets:
                targets = [sample] * self.voter_number

        data["target_video"] = []
        data["target_score"] = []
        data["target_difficulty"] = []
        data["target_completeness"] = []
        for target in targets[: self.voter_number]:
            target_data = self._load_pair_target(target)
            for key in ("video", "score", "difficulty", "completeness"):
                data[f"target_{key}"].append(target_data[f"target_{key}"])
        return data

    def delta(self):
        """Pairwise score/completeness differences used by CoRe's tree."""
        if self.usingDD:
            groups = (
                list(self.event_dict.values())
                if self.event_choosing
                else list(self.difficulty_dict.values())
                if self.difficulty_choosing
                else [self.train_samples]
            )
            values_by_group = [
                [self._completeness(r) for r in group] for group in groups if len(group) > 1
            ]
        else:
            values_by_group = [[self._score_value(r) for r in self.train_samples]]

        deltas = []
        for values in values_by_group:
            array = np.asarray(values, dtype=np.float64)
            if len(array) < 2:
                continue
            # Chunk rows to keep memory bounded for the full women/all sets.
            for start in range(0, len(array) - 1, 512):
                stop = min(start + 512, len(array) - 1)
                block = array[start:stop, None] - array[None, start + 1 :]
                rows = np.arange(start, stop)[:, None]
                cols = np.arange(start + 1, len(array))[None, :]
                mask = cols > rows
                deltas.extend(np.abs(block[mask]).tolist())

        if not deltas:
            deltas = [0.0, 1.0]
        return deltas
