# Retrieval-Augmented Anatomical Guidance for Text-to-CT Generation

[![MICCAI 2026](https://img.shields.io/badge/MICCAI-2026-4b2e83?style=for-the-badge&labelColor=1a1a1a)](https://link.springer.com/chapter/10.1007/978-3-032-38189-7_43)
[![Springer](https://img.shields.io/badge/Springer-LNCS-005a9c?style=for-the-badge&logo=springernature&logoColor=white&labelColor=1a1a1a)](https://link.springer.com/chapter/10.1007/978-3-032-38189-7_43)
[![arXiv](https://img.shields.io/badge/arXiv-2603.08305-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white&labelColor=1a1a1a)](https://arxiv.org/abs/2603.08305)
[![Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-RAGText2CT-ffcc4d?style=for-the-badge&labelColor=1a1a1a)](https://huggingface.co/dmolino/RAGText2CT)
[![VLM3D 2026](https://img.shields.io/badge/VLM3D%202026-3rd%20place-cd7f32?style=for-the-badge&labelColor=1a1a1a)](#-vlm3d-challenge)

**Daniele Molino**¹ · **Camillo Maria Caruso**¹ · **Paolo Soda**¹ ² · **Valerio Guarrasi**¹

¹ Università Campus Bio-Medico di Roma · ² Umeå University

[**Paper**](https://link.springer.com/chapter/10.1007/978-3-032-38189-7_43) · [**Method**](#-model-overview) · [**Getting started**](#-getting-started) · [**VLM3D**](#-vlm3d-challenge) · [**Citation**](#-citation)

---

> [!IMPORTANT]
> ### 🎉 Accepted at MICCAI 2026
> Published in the MICCAI 2026 proceedings (Springer LNCS, pp. 450–460). This work extends [Text2CT](https://github.com/danielemolino/Text2CT) with **retrieval-augmented anatomical guidance**: anatomical structure is retrieved from the most similar known patient instead of being required as input.

---

[![model](model.png)](model.png)

## 🧠 Model Overview

Radiology reports say *what* is abnormal, but not *where* the anatomy lies. Text-only generators therefore produce plausible pathology on spatially ambiguous anatomy. Mask-conditioned generators such as MAISI fix the anatomy, but require a ground-truth mask, which cannot exist before the volume is synthesized.

We treat anatomy as a **retrievable latent**:

- **Structural proxy retrieval.** The input report is embedded with a frozen 3D-CLIP text encoder. The most similar training case is retrieved by cosine similarity, and its anatomical segmentation becomes a coarse *structural proxy*. The proxy is a spatial scaffold, not a template.
- **Anatomical guidance via ControlNet.** A trainable copy of the U-Net encoder receives the noisy latent, the report embedding and the proxy. Its features are added to the frozen text-conditioned backbone through zero-initialized convolutions, so anatomy is learned as a *correction* of the original generator rather than a replacement.
- **No annotations at inference.** The branch is trained on ground-truth masks. At inference it only sees retrieved masks.

On CT-RATE, the method improves image fidelity and clinical consistency over text-only baselines. It also adds **explicit spatial controllability**, which text-only models lack, approaching the structural adherence of ground-truth-mask conditioning.

| Method | FID 3D ↓ | CT-Net AUC ↑ | Dice ↑ |
|---|---|---|---|
| Text-only backbone | 0.015 | — | — |
| MAISI (ground-truth masks) | 0.012 | — | 0.792 |
| **RAGText2CT (retrieved masks)** | **0.004** | **0.787** | 0.772 |

---

## 🚀 Getting Started

Python `3.10+` is recommended.

```bash
pip install -r requirements.txt
```

### Weights

Download from [🤗 dmolino/RAGText2CT](https://huggingface.co/dmolino/RAGText2CT) and place in `models/`:

| File | Component |
|---|---|
| `autoencoder_epoch273.pt` | Volumetric VAE (MAISI) |
| `unet_rflow_200ep.pt` | Text-conditioned diffusion UNet (Text2CT backbone) |
| `CLIP3D_Finding_Impression_30ep.pt` | 3D-CLIP report encoder |
| `controlnet_rag_best.pt` | Retrieval-guided anatomical ControlNet |

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="dmolino/RAGText2CT",
    repo_type="model",
    local_dir="your_local_path",
)
```

### Data

We use [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) with its official split. Anatomical masks are the TotalSegmentator segmentations distributed with the CT-RATE repository.

Expected layout:

- `dataset/train_data_volumes.json`, `dataset/validation_data_volumes.json`, with paths like `dataset/train/...` and `dataset/valid/...`
- `dataset/train_reports.csv`, `dataset/validation_reports.csv`
- CT volumes under `dataset/`
- segmentation masks under a parallel tree, e.g. `dataset/ts_seg/ts_total/...`

Default configs use `data_base_dir: "."`, so JSON paths remain valid as-is.

Preprocessing:
- resample to 0.75 × 0.75 × 1.5 mm;
- resize to 512 × 512 × 128;
- clip HU to [−1000, 1000];
- normalize to [0, 1].

### 1. Report embeddings (3D-CLIP)

```bash
python scripts/save_embeddings_ctrate.py \
  --train_json dataset/train_data_volumes.json \
  --val_json dataset/validation_data_volumes.json \
  --train_reports dataset/train_reports.csv \
  --val_reports dataset/validation_reports.csv \
  --data_base_dir . \
  --embedding_base_dir ./embeddings \
  --clip_weights ./models/CLIP3D_Finding_Impression_30ep.pt \
  --report_encoder_model xgem_3D
```

### 2. Latent CT embeddings (VAE)

```bash
python scripts/diff_model_create_training_data.py \
  --model_def ./configs/config_rflow.json \
  --model_config ./configs/config_diff_model.json \
  --env_config ./configs/environment_diff_model_train.json \
  --num_gpus 1 \
  --index 0
```

### 3. Retrieval bank

```bash
python scripts/build_rag_index.py \
  --data_list dataset/train_data_volumes.json \
  --embedding_base_dir ./embeddings \
  --report_encoder_model xgem_3D \
  --output_dir ./retrieval
```

This produces `retrieval/impression_embeddings.npy` and `retrieval/impression_paths.json`. The paths file maps each entry to the mask used as anatomical proxy. The bank is built from the **training set only**: test reports are used only as prompts, and test masks are never used as conditioning. At inference, it is loaded into a FAISS inner-product index.

### 4. Train the RAG ControlNet

```bash
python scripts/train_controlnet.py \
  --environment-file ./configs/environment_rag_controlnet_train.json \
  --config-file ./configs/config_rag_rflow.json \
  --training-config ./configs/config_rag_controlnet.json \
  --gpus 1
```

The backbone, VAE and 3D-CLIP are frozen; only the ControlNet branch is trained. Settings: 50 epochs, AdamW (lr 1e-5, weight decay 1e-2), batch size 4, mixed precision, rectified-flow objective.

### 5. Retrieval-augmented inference

```bash
python scripts/infer_controlnet_RAG.py \
  --environment-file ./configs/environment_rag_controlnet_eval.json \
  --config-file ./configs/config_rag_rflow.json \
  --training-config ./configs/config_rag_controlnet.json \
  --gpus 1 \
  --index 0
```

Sampling uses rectified flow with 30 steps, classifier-free guidance 5.0 and ControlNet scale 1.0. Outputs are written as NIfTI to `predictions/rag/`.

### Demo — single case

Place one CT and one mask in the repo root as `ct.nii.gz` and `mask.nii.gz`, then run:

```bash
python scripts/rag_demo_single.py \
  --report "Small right pleural effusion. Mild bibasal atelectatic changes. No focal lung consolidation." \
  --ct ct.nii.gz \
  --mask mask.nii.gz \
  --weights-dir hf_ragtext2ct/models \
  --output predictions/rag_demo_single.nii.gz
```

The provided mask is used as the singleton retrieval target. The demo writes two files:
- `predictions/rag_demo_single.nii.gz`: the generated volume;
- `predictions/rag_demo_single.json`: run metadata.

### Script reference

| Script / config | What it does |
|---|---|
| `scripts/save_embeddings_ctrate.py` | Encode reports with 3D-CLIP |
| `scripts/diff_model_create_training_data.py` | Extract VAE latents for CT volumes |
| `scripts/build_rag_index.py` | Build the retrieval bank (`.npy` + `.json`) |
| `scripts/train_controlnet.py` | Train the anatomical ControlNet |
| `scripts/infer_controlnet_RAG.py` | Retrieval-augmented batch inference |
| `scripts/rag_demo_single.py` | One-off generation from a report and a mask |
| `configs/config_rag_rflow.json` | Model definitions (VAE, UNet, ControlNet) |
| `configs/config_rag_controlnet.json` | ControlNet train/infer hyperparameters |
| `configs/environment_rag_controlnet_*.json` | Paths for training / evaluation and the retrieval bank |

The original Text2CT pipeline is still available through the `diff_model_*` scripts.

---

## ⚠️ Limitations

- The proxy comes from another patient: the anatomy is plausible, not patient-specific.
- Performance depends on retrieval quality; random or farthest proxies degrade all metrics.
- TotalSegmentator errors in the reference masks propagate into generation.
- Trained and evaluated on chest CT from CT-RATE only; other regions, scanners and institutions are untested.
- **Research use only. Not intended for clinical or diagnostic use.**

---

## 🏆 VLM3D Challenge

[![VLM3D 2026](https://img.shields.io/badge/VLM3D%202026-3rd%20place%20%C2%B7%20CT%20Volume%20Generation-cd7f32?style=for-the-badge&labelColor=1a1a1a)](https://vlm3dchallenge.com)

This model ranked **3rd in the CT Volume Generation task of the [VLM3D Challenge](https://vlm3dchallenge.com) 2026**.

| | |
|---|---|
| **Team** | D. Molino¹, C. M. Caruso¹, P. Soda¹ ², V. Guarrasi¹ · ¹Università Campus Bio-Medico di Roma · ²Umeå University |
| **Data** | CT-RATE, official split · TotalSegmentator masks from the CT-RATE repository · retrieval bank from the training set only |
| **Weights** | [🤗 dmolino/RAGText2CT](https://huggingface.co/dmolino/RAGText2CT): `controlnet_rag_best.pt` + `unet_rflow_200ep.pt`, `CLIP3D_Finding_Impression_30ep.pt`, `autoencoder_epoch273.pt` |
| **Config** | `configs/config_rag_rflow.json`, `configs/config_rag_controlnet.json` |
| **Results** | [paper](https://link.springer.com/chapter/10.1007/978-3-032-38189-7_43) |

The challenge container wrapper is not included in this repository.

---

## 📝 Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{molino2026retrieval,
  title={Retrieval-augmented anatomical guidance for text-to-ct generation},
  author={Molino, Daniele and Caruso, Camillo Maria and Soda, Paolo and Guarrasi, Valerio},
  booktitle={International Conference on Medical Image Computing and Computer-Assisted Intervention},
  pages={450--460},
  year={2026},
  organization={Springer},
  doi={10.1007/978-3-032-38189-7_43}
}
```

The backbone comes from Text2CT:

```bibtex
@misc{molino2026alignment,
  title={From Alignment to Synthesis: Contrastive Volumetric Grounding for Text-to-CT Generation},
  author={Molino, Daniele and Caruso, Camillo Maria and Ruffini, Filippo and Soda, Paolo and Guarrasi, Valerio},
  year={2026},
  eprint={2506.00633},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2506.00633}
}
```

---

## 📬 Contact

Questions or collaborations: **Daniele Molino**, <daniele.molino@unicampus.it>

## 🙏 Acknowledgements

This repository builds on:

- [Text2CT](https://github.com/danielemolino/Text2CT)
- [MAISI tutorials (MONAI)](https://github.com/Project-MONAI/tutorials/tree/main/generation/maisi)
- [ControlNet](https://github.com/lllyasviel/ControlNet)
- [TotalSegmentator](https://github.com/wasserth/TotalSegmentator)
