<div align="center">
  <h1> A Comprehensive Benchmark for Action Quality Assessment </h1>
</div>
  
<div>&nbsp;</div>

[![Project Page](https://img.shields.io/badge/Project-Page-blue.svg)](https://zhoukanglei.github.io/AQA-Survey)
[![Page Views Count](https://badges.toozhao.com/badges/01JDKP6H9FYE9WEX7ADV27SFW4/green.svg)](https://badges.toozhao.com/stats/01JDKP6H9FYE9WEX7ADV27SFW4 "Get your own page views count badge on badges.toozhao.com")


Welcome to the AQA Benchmark repository. This repository contains the necessary code and resources to run and evaluate the AQA benchmark.

## 👀 Model Zoo

| Algorithm | Publisher | Paper | Supported Datasets | Note |
|-----------|-------------|------|-------------------|-------------|
| [(M)USDL](https://github.com/nzl-thu/MUSDL) | CVPR'20 | [arXiv](https://arxiv.org/abs/2006.07665) | [MTL-AQA](https://github.com/ParitoshParmar/MTL-AQA), [FineDiving](https://github.com/xujinglin/FineDiving), [AQA-7](http://rtis.oit.unlv.edu/datasets/), [RG](https://github.com/qinghuannn/ACTION-NET), [Fis-V](https://github.com/chmxu/MS_LSTM), [LOGO](https://github.com/dx199771/Interpretability-AQA?tab=readme-ov-file#long-form-group-logo) | Uncertainty-Aware Direct Regression |
| [CoRe](https://github.com/yuxumin/CoRe) | ICCV'21 | [arXiv](https://arxiv.org/pdf/2108.07797) | [MTL-AQA](https://github.com/ParitoshParmar/MTL-AQA), [FineDiving](https://github.com/xujinglin/FineDiving), [AQA-7](http://rtis.oit.unlv.edu/datasets/), [RG](https://github.com/qinghuannn/ACTION-NET), [Fis-V](https://github.com/chmxu/MS_LSTM), [LOGO](https://github.com/dx199771/Interpretability-AQA?tab=readme-ov-file#long-form-group-logo) | Contrastive Regression |
| [GDLT](https://github.com/xuangch/CVPR22_GDLT) | CVPR'22 | [pdf](https://openaccess.thecvf.com/content/CVPR2022/papers/Xu_Likert_Scoring_With_Grade_Decoupling_for_Long-Term_Action_Assessment_CVPR_2022_paper.pdf) | [MTL-AQA](https://github.com/ParitoshParmar/MTL-AQA), [FineDiving](https://github.com/xujinglin/FineDiving), [AQA-7](http://rtis.oit.unlv.edu/datasets/), [RG](https://github.com/qinghuannn/ACTION-NET), [Fis-V](https://github.com/chmxu/MS_LSTM), [LOGO](https://github.com/dx199771/Interpretability-AQA?tab=readme-ov-file#long-form-group-logo) | Transformer-Based Direct Regression |
| [HGCN](https://github.com/yuxumin/CoRe) | TCSVT'23 | [pdf](https://zhoukanglei.github.io/publication/hgcn_aqa/HGCN_AQA.pdf) | [MTL-AQA](https://github.com/ParitoshParmar/MTL-AQA), [FineDiving](https://github.com/xujinglin/FineDiving), [AQA-7](http://rtis.oit.unlv.edu/datasets/), [RG](https://github.com/qinghuannn/ACTION-NET), [Fis-V](https://github.com/chmxu/MS_LSTM), [LOGO](https://github.com/dx199771/Interpretability-AQA?tab=readme-ov-file#long-form-group-logo) | GCN-Based Direct Regression |
| [DAE](https://github.com/Luciferbobo/DAE-AQA) | NCAA'24 | [arXiv](https://arxiv.org/abs/2111.11029) | [MTL-AQA](https://github.com/ParitoshParmar/MTL-AQA), [FineDiving](https://github.com/xujinglin/FineDiving), [AQA-7](http://rtis.oit.unlv.edu/datasets/), [RG](https://github.com/qinghuannn/ACTION-NET), [Fis-V](https://github.com/chmxu/MS_LSTM), [LOGO](https://github.com/dx199771/Interpretability-AQA?tab=readme-ov-file#long-form-group-logo) | Uncertainty-Aware Direct Regression |
| [T2CR](https://github.com/XuHuangbiao/T2CR) | INFS'24 | [DOI](https://www.sciencedirect.com/science/article/abs/pii/S0020025524002603) | [MTL-AQA](https://github.com/ParitoshParmar/MTL-AQA), [FineDiving](https://github.com/xujinglin/FineDiving), [AQA-7](http://rtis.oit.unlv.edu/datasets/), [RG](https://github.com/qinghuannn/ACTION-NET), [Fis-V](https://github.com/chmxu/MS_LSTM), [LOGO](https://github.com/dx199771/Interpretability-AQA?tab=readme-ov-file#long-form-group-logo) | Contrastive Regression |
| [CoFInAl](https://github.com/ZhouKanglei/CoFInAl_AQA) | IJCAI'24 | [arXiv](https://arxiv.org/abs/2404.13999) | [MTL-AQA](https://github.com/ParitoshParmar/MTL-AQA), [FineDiving](https://github.com/xujinglin/FineDiving), [AQA-7](http://rtis.oit.unlv.edu/datasets/), [RG](https://github.com/qinghuannn/ACTION-NET), [Fis-V](https://github.com/chmxu/MS_LSTM), [LOGO](https://github.com/dx199771/Interpretability-AQA?tab=readme-ov-file#long-form-group-logo) | Direct Regression |

## 📂 Repository Structure

The repository is organized as follows:

```
AQA-benchmark/
├── data/                   # Contains the datasets used for benchmarking
├── scripts/                # Includes scripts for training and evaluation examples
├── models/                 # Directory for storing model architectures and checkpoints
├── outputs/                # Stores the results of the benchmark evaluations
├── datasets/               # Contains all the datasets used in the project
├── criterion/              # Includes the criteria or loss functions used in the project
├── utils/                  # Holds utility scripts and helper functions
├── data-folder-tree.txt    # Organize the data directory as the same as the file
├── README.md               # This file, providing an overview of the repository
```

## 📘 How to Use

1. **Clone the Repository**:
    ```bash
    git clone https://github.com/ZhouKanglei/AQA-Benchmark
    cd AQA-benchmark
    ```

2. **Install Dependencies**:
    Ensure you have Python and the necessary libraries installed. You can install the required packages using:
    ```bash
    pip install -r requirements.txt
    ```

3. **Prepare Data**:
    - Create the necessary directories and subdirectories as specified in `data-folder-tree.txt`.
    - Download the datasets using the recommended links provided in the **Model Zoo** section. Move your datasets into the appropriate directories.
    - Ensure that the data paths in your configuration files in the `./configs` directory match the new directory structure.

4. **Download I3D Pre-Trained Weight**:
    You can download the I3D pre-trained weight from the following link: [I3D Pre-Trained Weight](https://github.com/hassony2/kinetics_i3d_pytorch/blob/master/model/model_rgb.pth). After downloading, place the weight in the `./weights` directory.

5. **Train Models**:
    Use the training scripts in the `./scripts` directory to train your models. For example:
    ```bash
    python main.py \
        --config configs/{your config}.yaml \
        --exp_name {optional} \ 
        --gpus 1  \
        --phase {train/test, default is train} \
        --class_idx {optional, for rg, fis-v, seven}
    ```
    Video decoding (MP4 seek/decode or per-frame JPEG decode) is usually the
    training bottleneck on a fast GPU. Pass `--cache_dir /path/to/cache` (or set
    `cache_dir` in the config) to enable an on-disk frame cache; see
    [**Speed up training with a frame cache**](#-speed-up-training-with-a-frame-cache)
    below.

6. **Evaluate Models**:
    After training, evaluate your models using the evaluation scripts:
    ```bash
    python main.py \
        --config configs/{your config}.yaml \
        --exp_name {optional} \ 
        --gpus 1  \
        --phase {train/test, default is train} \
        --class_idx {optional, for rg, fis-v, seven}
    ```

7. **View Results**:
    The results of your evaluations will be stored in the `./outputs/config_name/exp_name` directory. You can analyze and visualize these results as needed.

## 🤸 FineGym-AQA Adaptation

FineGym-AQA event clips are read directly from MP4 files; no frame extraction is required. The expected server layout is:

```text
/data/hanzhang/dataset/events_scored/
├── <video_id>_<event_id>.mp4
└── ...

/data/hanzhang/AQA-Benchmark/Data/FineGym-AQA/
├── women_events.jsonl      # event 1-4: VT/FX/BB/UB
├── women_train.txt         # 3224 events
├── women_test.txt          # 819 events
├── all_events.jsonl        # event 1-10, women + men
├── all_train.txt           # 4015 events
├── all_test.txt            # 1068 events
└── split_metadata.json
```

The split is grouped by source YouTube video (no source video crosses train/test) and approximately stratified by apparatus. FineGym's official `gym99/gym288` lists are element-level: one routine event can occur in both train and validation, so they are not used directly as event-level AQA splits. Total score (`score.total`) is the default target. `usingDD` is disabled because `score.diff` is missing for some women's events; enable it only after filtering/completing difficulty labels.

The default configs use the women's four events and the server paths above. Seven model configs are provided:

```bash
# USDL / MUSDL head
python main.py --config configs/finegym-usdl-112.yaml --gpus 0

# CoRe and T2CR (paired exemplars)
python main.py --config configs/finegym-core-112.yaml --gpus 0
python main.py --config configs/finegym-t2cr-112.yaml --gpus 0

# GDLT / HGCN / DAE / CoFInAl
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2
python main.py --config configs/finegym-gdlt-112.yaml --gpus 0
python main.py --config configs/finegym-hgcn-112.yaml --gpus 0
python main.py --config configs/finegym-dae-112.yaml --gpus 0
python main.py --config configs/finegym-cofinal-112.yaml --gpus 0

# Validation only after a best checkpoint exists in the experiment directory
python main.py --config configs/finegym-usdl-112.yaml --phase test --gpus 0
```

For all ten apparatus, use `configs/finegym-all-<model>-112.yaml` (generated by `python Data/FineGym-AQA/make_all_configs.py`). To use another video root, pass `--data_root /path/to/events`; `--label_path`, `--train_split`, and `--test_split` can also be overridden on the command line. CoRe/T2CR test-time voting uses `voter_number: 10`; each test clip is paired with that many training exemplars, so their validation is substantially slower than the single-forward models.

If the source manifest changes, regenerate the checked-in annotations/splits with:

```bash
python Data/FineGym-AQA/prepare_finegym.py \
  --manifest /path/to/FineGym-AQA/data/manifests/events.jsonl
```

I3D weights are expected at `weights/model_rgb.pth` and are intentionally ignored by git. If `torchvideotransforms` is unavailable, the repository uses its built-in equivalent clip transforms. OpenCV (`opencv-python` or `opencv-python-headless`) is required for MP4 decoding.

On the training server, prefer reusing the existing PyTorch/torchvision environment and install only missing Python packages (`opencv-python-headless`, `pyyaml`, `scipy`, `thop`, and related small utilities). The pinned `requirements.txt` includes Linux/CUDA 12.1 wheels; do not force-install it over a working CUDA-matched PyTorch setup.

## ⚡ Speed up training with a frame cache

On a fast GPU (e.g. 4090) the forward/backward pass is quick and **video
decoding becomes the bottleneck**: every sample re-seeks and re-decodes an MP4
(or re-decodes a folder of JPEGs) on every epoch, starving the GPU. The
on-disk frame cache decodes each clip once and stores the result, so every
epoch afterwards only loads a small `.npy` and applies the cheap random
augmentation.

### Which datasets are covered

| Datasets | Source | Cache |
|----------|--------|-------|
| `finegym`, `finegym_pair` | MP4 files | ✅ |
| `fd`, `fd_pair` | JPEG folders | ✅ |
| `mtl`, `mtl_pair` | JPEG folders | ✅ |
| `seven`, `seven_pair` | JPEG folders | ✅ |
| `fisv*`, `logo*`, `rg*` | pre-extracted `.npy` features | n/a (already directly readable) |

The base dataset and its `_pair` variant share one cache (paired exemplars reuse
the base entries).

### How it works

For each clip the pipeline is split in two:

- **`pre_trans`** (deterministic): `Resize` → computed once, stored on disk.
- **`post_trans`** (random): flip / rotation / color-jitter / crop / tensor /
  normalize → re-applied on every fetch, so augmentation diversity is preserved.

(`RandomHorizontalFlip` is moved after `Resize`; it commutes with spatial
scaling, so results are equivalent to the original pipeline.)

At load time each clip is looked up in the cache first; on a miss it decodes
the original video, applies `pre_trans`, writes the cache entry, and then runs
`post_trans`. **If `cache_dir` is unset, the original full pipeline is used
unchanged** — enabling the cache is purely opt-in.

For `mtl`/`mtl_pair`, the random temporal shift (`temporal_shift`, e.g.
`[-3, 3]`) is preserved by caching a slightly wider window
(`frame_length + 2*max_shift` frames) and selecting `frame_length` frames at
load time; the selection still happens every fetch, so the augmentation is
unchanged.

### 1. Build the cache (run once)

```bash
python tools/build_cache.py \
    --config configs/finegym-usdl-112.yaml \
    --cache_dir /data/hanzhang/AQA-Benchmark/cache \
    --num_workers 8
```

This instantiates the train and test splits exactly as training does and
iterates every sample with a multiprocessing `DataLoader`. Each miss decodes
once and writes a uint8 `.npy`; hits are skipped, so the script is
**idempotent and resumable** — kill and re-run, only missing clips are built.
A `tqdm` progress bar is shown if `tqdm` is installed.

### 2. Train with the cache

Either set it in the config yaml:

```yaml
cache_dir: /data/hanzhang/AQA-Benchmark/cache
```

or pass it on the command line (CLI wins over the yaml):

```bash
python main.py --config configs/finegym-usdl-112.yaml \
    --cache_dir /data/hanzhang/AQA-Benchmark/cache --gpus 0
```

Epoch 1 is then already fast (no decode), and every subsequent epoch is a pure
cache read + augmentation. If you change `frame_length` or `resolution`, the
cache is keyed by those values, so a new subfolder is used automatically — just
rebuild.

### Cache layout and size

```text
<cache_dir>/
├── finegym/
│   └── L96_R112/          # L<frame_length>_R<resolution>
│       └── <md5>.npy      # uint8 array, shape (T, H, W, 3)
├── fd/L100_R112/...
├── mtl/L106_R224/...      # mtl caches a wider window (see above)
└── seven/...
```

Rough per-clip size: `T * H * W * 3` bytes (uncompressed uint8). For FineGym
R112 that is `96 * 227 * 128 * 3 ≈ 8.4 MB/clip`; for R224 datasets
(`T * 256 * 455 * 3`) it is ~3–4× larger. The cache folder is git-ignored
(`cache/` in `.gitignore`); do not commit the blobs.

## 🤝 Contributing


We welcome contributions! Please fork the repository and submit a pull request with your changes.


## 📞 Contact Us

For any questions or issues, please open an issue on GitHub or reach out to us via email at [z h o u k a n g l e i {at} q q . c o m](mailto:zkl@qq.com) (Please remove the spaces in the email address before sending your message).

Happy benchmarking!

