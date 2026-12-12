#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time: 2024/11/19 11:37:08

import torch
import scipy.io
import os
import random
from PIL import Image

from utils.cache import transform_cached
from utils.misc import get_video_trans, get_pre_post_trans, normalize


class SEVEN(torch.utils.data.Dataset):
    """AQA-7 dataset"""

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
        self.temporal_shift = args.temporal_shift
        # file path
        self.data_root = args.data_root

        classes_name = [
            "diving",
            "gym_vault",
            "ski_big_air",
            "snowboard_big_air",
            "sync_diving_3m",
            "sync_diving_10m",
        ]
        self.sport_class = classes_name[args.class_idx - 1]

        self.class_idx = args.class_idx  # sport class index(from 1 begin)
        self.score_range = args.score_range
        # file path
        self.data_root = args.data_root
        self.data_path = os.path.join(
            self.data_root, "data/{}-out".format(self.sport_class)
        )
        # read split
        self.split_path = os.path.join(
            args.train_split if self.phase == "train" else args.test_split
        )
        self.split = scipy.io.loadmat(self.split_path)[
            f"consolidated_{self.phase}_list"
        ]
        self.split = self.split[self.split[:, 0] == self.class_idx].tolist()
        self.dataset = self.split.copy()

        # setting
        self.length = args.frame_length

    def load_video(self, idx):
        video_path = os.path.join(self.data_path, "%03d" % idx)
        # NOTE: the original code computed a shifted `img_list` but then opened
        # ``img_00001.jpg ... img_000{length}.jpg`` unconditionally, so the
        # temporal shift was a no-op. Frames 1..length are cached verbatim.
        return transform_cached(
            self.args,
            "seven",
            f"{self.sport_class}/{idx}",
            lambda: [
                Image.open(os.path.join(video_path, "img_%05d.jpg" % (i + 1)))
                for i in range(self.length)
            ],
            self.pre_trans,
            self.post_trans,
            self.transforms,
            self.length,
            self.resolution,
        )

    def __getitem__(self, index):
        sample_1 = self.dataset[index]

        assert int(sample_1[0]) == self.class_idx
        idx = int(sample_1[1])

        data = {}

        data["video"] = self.load_video(idx)
        data["score"] = normalize(sample_1[2], self.class_idx, self.score_range)

        return data

    def __len__(self):
        if self.args.debug:
            return 64
        else:
            return len(self.dataset)
