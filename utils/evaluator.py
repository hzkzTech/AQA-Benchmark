#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time: 2024/11/10 11:48:50


import os
import numpy as np
from scipy import stats
import csv


# Apparatus / event id -> human readable name. Mirrors
# Data/FineGym-AQA/prepare_finegym.py EVENT_NAMES (kept local because that
# module lives under a hyphenated directory and is not importable).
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


class Evaluator(object):
    """
    Evaluator for evaluation.
    """

    def __init__(self, log_dir, phase, logger=None):
        """
        Init evaluator.
        """
        self.logger = logger
        self.rl2e_list = []
        self.srcc_list = []
        self.l2_list = []
        self.best_srcc = -1
        self.best_rl2e = -1
        self.best_l2 = -1
        self.best_srcc_epoch = -1
        self.best_rl2e_epoch = -1
        self.best_l2_epoch = -1
        # temp variables for each epoch
        self.preds = []
        self.labels = []
        self.events = []  # per-sample apparatus/event id (FineGym only)
        # metric log file
        self.metrics_file = os.path.join(log_dir, f"{phase}-metrics.csv")
        self.preds_file = os.path.join(log_dir, f"{phase}-best-preds.csv")
        self.per_event_file = os.path.join(log_dir, f"{phase}-per-event-metrics.csv")
        # number of samples
        self.num_samples = 0

    def add_data(self, outputs):
        """
        Add data.
        """
        preds, labels = outputs["preds"], outputs["labels"]
        # detach and move data to cpu
        preds = preds.detach().cpu().numpy()
        preds = preds.reshape(-1)
        labels = labels.cpu().numpy()
        labels = labels.reshape(-1)

        self.preds.extend(preds)
        self.labels.extend(labels)

        if "events" in outputs and outputs["events"] is not None:
            ev = outputs["events"].detach().cpu().numpy().reshape(-1).astype(np.int64)
            self.events.extend(ev.tolist())

        self.num_samples = len(self.labels)

    def calculate_metrics(self):
        """
        Evaluate.

        When per-sample apparatus/event ids are available (FineGym), SRCC and
        L2 are reported per event and then aggregated -- SRCC via Fisher's
        z-transform average, L2 via a plain mean across events -- matching the
        standard AQA protocol. RL2 is kept global (the aggregate reported value)
        but its per-event breakdown is still logged. Without event ids (other
        datasets, or a single-event subset) everything falls back to the global
        computation, so behaviour is unchanged.
        """
        pred_scores = np.asarray(self.preds, dtype=np.float64)
        true_scores = np.asarray(self.labels, dtype=np.float64)

        # --- global metrics (fallback + RL2) ---
        rho, _p = stats.spearmanr(pred_scores, true_scores)
        rho = 0 if rho is None or np.isnan(rho) else float(rho)

        L2 = np.power(pred_scores - true_scores, 2).sum() / max(
            true_scores.shape[0], 1
        )
        score_range = true_scores.max() - true_scores.min()
        if score_range > 0:
            RL2 = (
                np.power((pred_scores - true_scores) / score_range, 2).sum()
                / max(true_scores.shape[0], 1)
                * 100
            )
        else:
            RL2 = 0.0

        # --- per-event aggregation (FineGym) ---
        self.per_event = None
        events = (
            np.asarray(self.events, dtype=np.int64)
            if self.events
            else None
        )
        if (
            events is not None
            and events.size == pred_scores.size
            and np.unique(events).size > 1
        ):
            per_event = {}
            rhos, l2s = [], []
            for ev in np.unique(events):
                mask = events == ev
                ps, ts = pred_scores[mask], true_scores[mask]
                if ps.size == 0:
                    continue
                name = EVENT_NAMES.get(int(ev), f"event_{int(ev)}")
                r, _ = stats.spearmanr(ps, ts)
                r = None if (r is None or np.isnan(r)) else float(r)
                l2_e = float(np.power(ps - ts, 2).mean())
                rl2_e = (
                    float(
                        np.power((ps - ts) / score_range, 2).mean() * 100
                    )
                    if score_range > 0
                    else 0.0
                )
                per_event[name] = {
                    "srcc": r,
                    "l2": l2_e,
                    "rl2": rl2_e,
                    "n": int(mask.sum()),
                }
                if r is not None:
                    rhos.append(r)
                l2s.append(l2_e)
            if rhos:
                # Fisher z-transform average, then inverse. Clip to avoid
                # arctanh(+/-1) = +/-inf on (near-)perfect correlations.
                z = np.arctanh(np.clip(np.asarray(rhos), -0.9999, 0.9999))
                rho = float(np.tanh(z.mean()))
            if l2s:
                L2 = float(np.mean(l2s))
            self.per_event = per_event

        self.rl2e = float(RL2)
        self.srcc = float(rho)
        self.l2 = float(L2)

        self.rl2e_list.append(RL2)
        self.srcc_list.append(rho)
        self.l2_list.append(L2)

        self.best_srcc = max(self.srcc_list)
        self.best_rl2e = min(self.rl2e_list)
        self.best_l2 = min(self.l2_list)

        self.best_srcc_epoch = self.srcc_list.index(self.best_srcc)
        self.best_rl2e_epoch = self.rl2e_list.index(self.best_rl2e)
        self.best_l2_epoch = self.l2_list.index(self.best_l2)

        # write metrics log to a csv file
        self.write_metrics_file(self.metrics_file)
        if self.best_srcc_epoch == len(self.srcc_list) - 1:
            self.write_preds_file()
        if self.per_event is not None:
            epoch = len(self.srcc_list)
            self.write_per_event_file(self.per_event_file, epoch)
            self.log_per_event()

        # temp variables for each epoch
        self.preds = []
        self.labels = []
        self.events = []

    def write_preds_file(self, preds_file=None):
        """
        Write and add preds to a csv file.
        """
        if preds_file is None:
            preds_file = self.preds_file

        with open(preds_file, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["preds", "labels"])

        with open(preds_file, mode="a", newline="") as file:
            writer = csv.writer(file)
            writer.writerows(zip(self.preds, self.labels))

    def write_metrics_file(self, metrics_file):
        """
        Write and add metrics log newline to a csv file.
        epoch srcc best_srcc best_srcc_epoch l2 best_l2 best_l2_epoch rl2e best_rl2e best_rl2e_epoch
        """
        if not os.path.exists(metrics_file):
            with open(metrics_file, mode="w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(
                    [
                        "epoch",
                        "srcc",
                        "best_srcc",
                        "best_srcc_epoch",
                        "l2",
                        "best_l2",
                        "best_l2_epoch",
                        "rl2e",
                        "best_rl2e",
                        "best_rl2e_epoch",
                    ]
                )

        with open(metrics_file, mode="a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    len(self.srcc_list),
                    self.srcc,
                    self.best_srcc,
                    self.best_srcc_epoch + 1,
                    self.l2,
                    self.best_l2,
                    self.best_l2_epoch + 1,
                    self.rl2e,
                    self.best_rl2e,
                    self.best_rl2e_epoch + 1,
                ]
            )

    def write_per_event_file(self, per_event_file, epoch):
        """Append one row per (epoch, event) to the per-event metrics csv."""
        if not os.path.exists(per_event_file):
            with open(per_event_file, mode="w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["epoch", "event", "n", "srcc", "l2", "rl2"])
        with open(per_event_file, mode="a", newline="") as file:
            writer = csv.writer(file)
            for name in sorted(self.per_event):
                m = self.per_event[name]
                writer.writerow(
                    [
                        epoch,
                        name,
                        m["n"],
                        "" if m["srcc"] is None else f"{m['srcc']:.6f}",
                        f"{m['l2']:.6f}",
                        f"{m['rl2']:.6f}",
                    ]
                )

    def log_per_event(self):
        """Log the per-event breakdown + the fisher/mean aggregates."""
        if self.logger is None or self.per_event is None:
            return
        lines = ["Per-event metrics:"]
        for name in sorted(self.per_event):
            m = self.per_event[name]
            srcc = "nan" if m["srcc"] is None else f"{m['srcc']:.4f}"
            lines.append(
                f"  {name:>10s}  n={m['n']:>4d}  "
                f"SRCC={srcc:>8s}  L2={m['l2']:.4f}  RL2={m['rl2']:.4f}"
            )
        lines.append(
            f"  -> Aggregate SRCC (fisher-avg)={self.srcc:.4f}  "
            f"L2 (mean)={self.l2:.4f}  RL2 (global)={self.rl2e:.4f}"
        )
        self.logger.info("\n".join(lines))
