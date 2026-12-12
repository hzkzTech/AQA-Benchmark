#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time: 2024/11/10 15:12:01

import torch
import os
import pickle
import random
import glob

from PIL import Image

from utils.cache import transform_cached
from utils.misc import get_video_trans, get_pre_post_trans


class MTL(torch.utils.data.Dataset):
    def __init__(self, args, subset=None):
        random.seed(args.seed)
        self.args = args
        self.phase = args.phase if subset is None else subset
        args.logger.info(f"- {self.phase} dataset loading")

        self.resolution = 224
        self.transforms = get_video_trans(self.phase)
        self.pre_trans, self.post_trans = get_pre_post_trans(
            self.phase, resolution=self.resolution
        )
        # file path
        self.data_root = args.data_root
        self.label_path = args.label_path
        self.label_dict = self.read_pickle(self.label_path)

        # setting
        self.temporal_shift = args.temporal_shift
        self.length = args.frame_length

        self.split_path = args.test_split if self.phase == "test" else args.train_split
        self.dataset = self.read_pickle(self.split_path)

    def _max_shift(self):
        ts = getattr(self, "temporal_shift", None)
        if not ts:
            return 0
        return max(abs(int(ts[0])), abs(int(ts[1])))

    def _decode_window(self, video_file_name):
        """Decode a wider window (``length + 2*max_shift``) around the base clip
        so the random temporal shift can be applied at load time without
        re-decoding the JPEGs on every epoch."""
        image_list = sorted(
            glob.glob(
                os.path.join(
                    self.data_root,
                    str("{:02d}".format(video_file_name[0])),
                    "*.jpg",
                )
            )
        )
        end_frame = self.label_dict.get(video_file_name).get("end_frame")
        max_shift = self._max_shift()
        # end_frame is exclusive (the base clip is [end_frame-length, end_frame)).
        # The union over shift in [-max_shift, max_shift] spans
        # [end_frame-length-max_shift, end_frame+max_shift) -> length+2*max_shift
        # frames, matching ``cache_length`` passed to transform_cached.
        start = end_frame - self.length - max_shift
        end = end_frame + max_shift  # exclusive
        n = len(image_list)
        return [
            Image.open(image_list[max(0, min(start + i, n - 1))])
            for i in range(end - start)
        ]

    def _select_temporal(self, window):
        max_shift = self._max_shift()
        if self.phase == "train" and self.temporal_shift:
            shift = random.randint(self.temporal_shift[0], self.temporal_shift[1])
        else:
            shift = 0
        start = max_shift + shift
        return [window[start + i] for i in range(self.length)]

    def load_video(self, video_file_name, phase):
        # `phase` is kept for signature compatibility; the random temporal
        # shift is driven by ``self.phase`` at load time (see _select_temporal).
        return transform_cached(
            self.args,
            "mtl",
            str(video_file_name),
            lambda: self._decode_window(video_file_name),
            self.pre_trans,
            self.post_trans,
            self.transforms,
            self.length + 2 * self._max_shift(),
            self.resolution,
            select_fn=self._select_temporal,
        )

    def read_pickle(self, pickle_path):
        with open(pickle_path, "rb") as f:
            pickle_data = pickle.load(f)
        return pickle_data

    def __getitem__(self, index):
        sample = self.dataset[index]

        data = {}
        data["video"] = self.load_video(sample, self.phase)
        data["score"] = self.label_dict.get(sample).get("final_score")
        data["difficulty"] = self.label_dict.get(sample).get("difficulty")
        data["completeness"] = data["score"] / data["difficulty"]
        data["judge_scores"] = self.label_dict.get(sample).get("judge_scores")

        return data

    def __len__(self):
        if self.args.debug:
            return 64
        else:
            return len(self.dataset)
