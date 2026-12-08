# Standalone audio and video encoders

This experiment compares frozen VideoMAE and AST features with the two branches of PE-AV Large for detecting AI-generated content in Shorts. The standalone pair scored slightly lower than the current model, with wide uncertainty. The strongest candidate kept PE-AV for video and used AST for audio.

[Evaluation JSON](../results/independent_encoders_evaluation.json) · [Shorts predictions](../results/independent_encoders_predictions.csv) · [External visual predictions](../results/independent_encoders_external_predictions.csv)

## Protocol

The dataset contains 315 Shorts across 90 creator groups. Of those, 311 have a known visual label, 267 have a known audio label, and 302 have a known label for AI audio or visuals. A known positive in either modality is enough to label the combined target positive. Both modalities must be known to label it negative.

The experiment reused the five creator-disjoint folds and reproduced the original PE-AV predictions and flag thresholds exactly. All encoders were frozen. Each modality used a regularized linear probe and sigmoid calibration on inner-fold predictions. Flag thresholds were chosen within the outer training folds. Both video encoders used the same two three-second excerpts centered at 25% and 75% of each clip, with eight sampled frames per excerpt for PE-AV and sixteen for VideoMAE. AST received the same audio excerpts resampled to 16 kHz.

The primary comparison was the standalone pair with max fusion against the current PE-AV model with learned dependence. Matched comparisons used the same fusion rule on both encoder pairs. Max fusion takes the larger modality estimate and is a lower bound for the union. Noisy-OR computes `1 - (1 - p_audio) * (1 - p_video)` under an independence assumption. We also evaluated a linear probe directly on PE-AV's fused embedding.

## Results

| Visual encoder | Audio encoder | Fusion | ROC-AUC | Balanced accuracy | Brier score ↓ |
| --- | --- | --- | ---: | ---: | ---: |
| PE-AV | PE-AV | Learned dependence (current) | 0.860 | 77.9% | 0.135 |
| PE-AV | PE-AV | Max | 0.859 | 78.9% | 0.133 |
| VideoMAE | AST | Max | 0.848 | 78.0% | 0.154 |
| VideoMAE | AST | Noisy-OR | 0.865 | 79.6% | 0.183 |
| PE-AV | AST | Max | 0.888 | 81.2% | 0.123 |
| PE-AV | AST | Noisy-OR | 0.894 | 82.0% | 0.151 |
| VideoMAE | PE-AV | Max | 0.805 | 72.5% | 0.161 |
| PE-AV | PE-AV | Joint embedding, one probe | 0.803 | 72.5% | 0.155 |

![Matched max-fusion comparisons and paired ROC-AUC intervals](https://github.com/diegobonilla98/Video-AI-Slop-Detection/releases/download/v0.1.0/independent-modality-comparison.png)

The standalone pair with max fusion was 0.012 ROC-AUC below the current model. The paired 95% creator-bootstrap interval was −0.082 to +0.059. The PE-AV video and AST audio hybrid gained 0.028 ROC-AUC with max fusion. Its exploratory interval was −0.011 to +0.070. Both intervals used 2,000 creator-level resamples. The hybrid result should be tested on a fresh set of Shorts before changing the app.

On the individual targets, AST reached 0.851 audio ROC-AUC versus 0.827 for PE-AV audio. PE-AV video reached 0.792 visual ROC-AUC versus 0.598 for VideoMAE. A 100-clip [AIGVDet](https://huggingface.co/datasets/xmulz/AIGVDet) check of the visual branch also favored PE-AV (0.892 versus 0.697).

## Reproduce

From the repository root, complete the [baseline setup](../README.md#reproduce) to cache the Shorts embeddings and create the fold predictions. To include the external visual check, set `DOWNLOAD_EXTERNAL_BENCHMARK = True` in `prepare_project.py`, run it, and run `python -m experiment.embed_external_aigvdet`.

```powershell
python -m experiment.embed_independent_modalities
python -m experiment.evaluate_independent_modalities
```

The extraction script downloads revision-pinned [VideoMAE](https://huggingface.co/MCG-NJU/videomae-base) and [AST](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) checkpoints. Feature caches stay local. To regenerate the static figure with Matplotlib installed, run `python -m experiment.plot_independent_modalities`.
