# Video AI Slop Detection

A local app for flagging short videos with AI-generated audio, visuals, or both. Upload a clip or paste a YouTube or public HTTPS video link to get three probability estimates and a flag.

[Download the demo](https://github.com/diegobonilla98/Video-AI-Slop-Detection/releases/download/v0.1.0/Video-AI-Slop-Detection-Demo.mp4) · [Download interactive plots](https://github.com/diegobonilla98/Video-AI-Slop-Detection/releases/download/v0.1.0/video-ai-slop-interactive-evaluation.html) · [Held-out predictions](results/slop_probability_predictions.csv)

[![Video AI Slop app showing a flagged Short with separate AI audio and visual probabilities](https://github.com/diegobonilla98/Video-AI-Slop-Detection/releases/download/v0.1.0/video-ai-slop-app-v1.jpg)](https://github.com/diegobonilla98/Video-AI-Slop-Detection/releases/download/v0.1.0/Video-AI-Slop-Detection-Demo.mp4)

## Run the app

Use Python 3.11. Install [Deno](https://deno.com/) for YouTube extraction. For GPU inference, install the PyTorch and torchvision wheels matching your CUDA setup first using the [PyTorch installer](https://pytorch.org/get-started/locally/).

```powershell
python -m pip install -r requirements.txt
python app.py
```

Open [the local app](http://127.0.0.1:7860). The uploader accepts MP4, MOV, MKV, WebM, and AVI. URLs may point to a YouTube Short, a YouTube watch page, or a public HTTPS video file. Inputs can be up to 10 minutes and 200 MiB. The first prediction loads the encoder.

The app estimates **AI audio**, **AI visuals**, and **AI audio or visuals**. The combined probability accounts for overlap. It is at least the larger of the two individual probabilities. The default flag threshold is **77.5%**. When the video has no audio track or both sampled audio excerpts are silent, the result indicates that the overall estimate covers visuals only.

## Model and evaluation

The app encodes two three-second excerpts using [Meta PE-AV Large](https://huggingface.co/facebook/pe-av-large). Separate regularized linear probes use the audio and visual embeddings. Each probe is calibrated on out-of-fold margins for its own label. A single fitted dependence parameter combines the two without assuming the events are independent.

| Detection target | Labeled test clips | ROC-AUC | Brier score |
| --- | ---: | ---: | ---: |
| AI audio | 267 | 0.827 | 0.154 |
| AI visuals | 311 | 0.792 | 0.167 |
| AI audio or visuals | 302 | 0.860 | 0.135 |

[![Four creator-held-out evaluation plots showing ROC curves, ROC-AUC by target, probability calibration, and flagging performance](https://github.com/diegobonilla98/Video-AI-Slop-Detection/releases/download/v0.1.0/video-ai-slop-evaluation-v1.png)](https://github.com/diegobonilla98/Video-AI-Slop-Detection/releases/download/v0.1.0/video-ai-slop-evaluation-v1.png)

The five outer folds keep entire creators together. Inner creator-disjoint folds supply out-of-fold margins for calibration and flag-threshold selection. The resulting thresholds yielded **77.9% balanced accuracy**, **73.7% AI recall**, and **82.1% human specificity** on the combined target.

The source CSV describes 315 Shorts. An explicit AI label on either modality makes the combined label positive. Both modalities must be known and non-AI for the combined label to be negative. Uncertain and sound-effects labels stay unknown for their modality. The labeled silent clip contributes a known non-AI audio label. The probabilities reflect this curated sample, with no external calibration test for the combined target. The detector estimates generation origin. The dataset does not label quality.

## Independent encoder experiment

On the same creator-disjoint folds, VideoMAE with AST scored 0.848 ROC-AUC with max fusion, compared with 0.860 for the current PE-AV model. The hybrid that kept PE-AV video and used AST audio scored 0.888. Its exploratory confidence interval crossed zero.

[Protocol, results, and reproducibility](docs/independent-modality-encoders.md)

## Reproduce

```powershell
python prepare_project.py
python download_shorts.py
python -m experiment.inspect_dataset
python -m experiment.embed_pe_av
python -m experiment.train_slop_probabilities
python plots.py
```

The repository includes labels, training code, weights, validation outputs, and the recording scenario. Source media, PE-AV weights, and feature caches are local. Earlier visual-only experiments remain reproducible through `experiment.evaluate_pe_av`, `experiment.visual_cues`, `experiment.embed_external_aigvdet`, `experiment.improve_pe_av`, and `experiment.score_triage`. Set `DOWNLOAD_EXTERNAL_BENCHMARK = True` in `prepare_project.py` to reproduce that prior external visual-only check.

### Choose an inference model

The Analyze tab offers PE-AV Large and the compact PE-Core Small + EfficientAT
MN04 model. The selection applies to uploads, URL submissions, and example
Shorts. The Evaluation tab shows the original PE-AV benchmark.

The first analysis downloads the selected checkpoint from the public
[Hugging Face model repository](https://huggingface.co/Boni98/videoslopdetection)
and caches it in `.model-cache/`. PE-AV Large is an 8.94 GB download. The
compact FP16 checkpoint is about 49.5 MB and requires CUDA. Each option downloads
its own files. `python prepare_project.py` can prefetch the PE-AV checkpoint.

Existing local checkpoints are reused. To use a manual compact export, place
it in `models/spark-final-model/` or set `SLOP_COMPACT_MODEL_DIR` to its folder.
