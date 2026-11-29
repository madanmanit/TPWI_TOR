# TPWI-TOR-ReID

**Transfer-Preserved Weight Interpolation of Complementary Experts for Occluded Person Re-Identification**

This repository provides the core PyTorch implementation of the ConvNeXt-Base TPWI-TOR-ReID framework. It contains the reliability-preserved expert and hybrid occlusion-completion expert, reliability estimation, Occlusion Reasoning Block (ORB), Semantic Token Alignment (STA), Reliable Token Pooling (RTP), auxiliary Reliability-Guided Feature Completion (RGFC), parameter interpolation, and Query-Guided Visible-Token Matching (QG-VTM).

## Layout

- `models/`: reference encoder, core modules and heads; imported supporting modules are retained for compatibility. Only the supplied expert configurations define the manuscript-specific paths; other optional branches in the shared source are not part of the selected configurations.
- `losses/`: training objectives and their dependencies.
- `configs/`: reference Market-1501 and Occluded-Duke expert configurations with generalized paths, plus retrieval settings.
- `metrics/`: global distance, QG-VTM and rank evaluation primitives.
- `tools/interpolate_hybrid_relfullsoft_ckpts.py`: Expert-B-template weight consolidation.
- `examples/`: synthetic-input checks; these do not evaluate any benchmark.

## Setup

Python 3.10 or 3.11 is recommended. Install PyTorch and torchvision for your platform, then the remaining dependencies in `requirements.txt` (the reference environment uses PyTorch 2.4.0, torchvision 0.19.0 and timm 1.0.24).

```bash
python -m pip install -r requirements.txt
python -m examples.core_smoke
python -m examples.model_smoke
```

The first example checks core operations with synthetic tokens, including the auxiliary completion pathway, identity/triplet objectives, the interpolation policy and asymmetric QG matching. The second constructs each randomly initialized ConvNeXt-Base expert and checks inference with synthetic images. It requires timm and sufficient RAM. Neither example downloads weights, accesses a dataset, writes checkpoints, or reports benchmark scores. The full-model example generates a temporary synthetic RGBA occluder crop solely to satisfy hybrid-generator initialization; the temporary directory is removed automatically. No external occluder bank is needed for either smoke test.

## Reference configuration

Use `configs/market1501_expert_a.yaml` or `configs/market1501_expert_b.yaml` for the corresponding source expert settings, or the Occluded-Duke counterparts for within-domain settings. Set dataset paths, source identity count and camera indices appropriately when integrating into your own training infrastructure. Synthetic object augmentation requires a separately obtained occluder bank at `data/occluder_bank`. The reference configurations retain the historical token layout by default (31 spatial tokens in the camera-free legacy path). The opt-in `model.token_layout.mode: neutral_placeholder` preserves all 32 spatial tokens when no camera ID is supplied; it is a diagnostic option, not a retrospective change to the historical protocol.

The completion pathway supplies an auxiliary objective; the selected configuration does not fuse the completed descriptor into the main retrieval descriptor. The four reliability outputs are not four separately annotated visibility classes.

TPWI uses the Expert-B state dictionary as the structural template. Interpolation is applied to compatible floating tensors, including floating BatchNorm buffers; classifier tensors, nonfloating buffers and B-specific or incompatible tensors are kept from B. A-only tensors are not inserted. The declared coefficient is 0.50, where alpha weights Expert B. The fixed-template alpha=0 endpoint need not equal native Expert A.

To consolidate your own trusted checkpoints:

```bash
python -m tools.interpolate_hybrid_relfullsoft_ckpts --hybrid-ckpt /path/to/expert_b.pth --transfer-ckpt /path/to/expert_a.pth --out-dir ./outputs/consolidated --alphas 0.50
```

Global distance uses Euclidean distance between L2-normalized descriptors. QG-VTM operates on contextual spatial tokens and reliability scores. The retrieval configuration distinguishes the source-selected setting from historical exploratory target settings; neither is claimed to be independent validation of the entire historical model-selection process.

## Release scope

This is a core-code release for methodological inspection, not a standalone benchmark reproduction package. The dataset-specific data loaders, complete training and evaluation orchestration, datasets, occluder images, trained checkpoints, internal experiment records and stored benchmark outputs are not distributed. The examples exercise the source implementation using generated inputs. No benchmark performance is represented by those checks.

Third-party dependencies remain subject to their own licenses. No additional software license is declared in this snapshot; contact the authors for reuse permissions.
