# Video AI Slop Detection

A local app for flagging short videos with AI-generated audio, visuals, or both. Upload a clip or paste a YouTube or public HTTPS video link to get three probability estimates and a flag.

The compact CUDA model is **49.5 MB** and reached **113 ms median** end-to-end latency over 30 local clips on a DGX Spark. Its combined audio-or-visual ROC-AUC was **0.915** on the project's creator-held-out Shorts. [Compact research results](#compact-model-results) · [Inference checkpoints](https://huggingface.co/Boni98/videoslopdetection)

[Original demo](https://github.com/diegobonilla98/Video-AI-Slop-Detection/releases/download/v0.1.0/Video-AI-Slop-Detection-Demo.mp4) · [Reference model interactive plots](https://github.com/diegobonilla98/Video-AI-Slop-Detection/releases/download/v0.1.0/video-ai-slop-interactive-evaluation.html)

[![Video AI Slop app showing a flagged Short with separate AI audio and visual probabilities](https://github.com/diegobonilla98/Video-AI-Slop-Detection/releases/download/v0.1.0/video-ai-slop-app-v1.jpg)](https://github.com/diegobonilla98/Video-AI-Slop-Detection/releases/download/v0.1.0/Video-AI-Slop-Detection-Demo.mp4)

## Run the app

Use Python 3.11. Install [Deno](https://deno.com/) for YouTube extraction. For GPU inference, install the PyTorch and torchvision wheels matching your CUDA setup first using the [PyTorch installer](https://pytorch.org/get-started/locally/).

```powershell
python -m pip install -r requirements.txt
python app.py
```

Open the app and choose an **Inference model** in the Analyze tab. The selection applies to uploads, URL submissions, and example Shorts. The uploader accepts MP4, MOV, MKV, WebM, and AVI. URLs may point to a YouTube Short, a YouTube watch page, or a public HTTPS video file. Inputs can be up to 10 minutes and 200 MiB. [Open the local app](http://127.0.0.1:7860)

| App model | Runtime | Approximate size | Overall flag threshold |
| --- | --- | ---: | ---: |
| PE-AV Large (default) | CPU or CUDA | 8.94 GB | 77.5% |
| PE-Core Small + EfficientAT MN04 | FP16 TorchScript on CUDA | 49.5 MB | 82.5% |

The first analysis downloads the selected checkpoint and caches it in `.model-cache/`. Switching models releases the inactive one from memory and keeps both disk caches available. Existing local checkpoints are reused. Run `python prepare_project.py` to prefetch PE-AV Large. To use a manual compact export, place it in `models/spark-final-model/` or set `SLOP_COMPACT_MODEL_DIR` to its folder. [Hugging Face model repository](https://huggingface.co/Boni98/videoslopdetection)

The app estimates **AI audio**, **AI visuals**, and **AI audio or visuals**. The overall estimate covers visuals only if the clip has no audio track or both sampled audio excerpts are silent. The result shows the model's flag threshold and the score change when each sampled excerpt is left out. The Evaluation tab shows the original PE-AV benchmark.

## Compact model results

The selected export uses one frame per excerpt with PE-Core Small for visuals and EfficientAT MN04 for audio. Both branches use FP16 TorchScript. The Tiny variant shown below was evaluated as a size and speed comparison. [Selection record](results/compact_detector/selection.json)

| Model | Size on disk | Warm p50 | Warm p95 | AI audio or visuals ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| PE-AV Large reference | 8.94 GB | 1,195 ms | 1,898 ms | 0.860 |
| PE-Core Small + EfficientAT MN04 | 49.5 MB | 113 ms | 309 ms | 0.915 |
| PE-Core Tiny + EfficientAT MN04 | 14.4 MB | 106 ms | 293 ms | 0.884 |

Latency covers local file ingest, decode, preprocessing, model inference, and scoring for 30 Shorts at batch size one on the DGX Spark GB10. The roughly **10.6×** median speedup measures the complete pipeline, including the compact path's revised decoding and sampling. The selected export spent a median **101 ms** decoding and **4 ms** in the encoders. [Reference timing](results/compact_detector/reference_benchmark.json) · [Small timing](results/compact_detector/small_benchmark.json) · [Tiny timing](results/compact_detector/tiny_benchmark.json)

The Small export reached **0.817** visual ROC-AUC, **0.810** audio ROC-AUC, and **84.9%** combined balanced accuracy at fold-selected thresholds. The paired 95% interval for the combined ROC-AUC gain over the historical reference was **−0.002 to +0.125**. The FP16 export changed zero of 315 combined flags relative to the compact training implementation. [Quality, subgroups, and export parity](results/compact_detector/small_quality.json) · [Per-clip predictions](results/compact_detector/small_predictions.csv) · [Tiny quality](results/compact_detector/tiny_quality.json)

| External check | Labeled examples | PE-AV Large ROC-AUC | Compact Small ROC-AUC |
| --- | ---: | ---: | ---: |
| AIGVDet visuals | 100 clips | 0.892 | 0.863 |
| In-the-Wild speech audio | 744 clips | 0.551 | 0.664 |
| Controlled score fusion | 100 audio and visual pairs | 0.784 | 0.716 |

The fusion check pairs independently sourced audio and visual excerpts, so it measures the behavior of the combined score on controlled pairs. The speech ROC-AUC improvement also has a paired confidence interval that crosses zero. [Visual predictions](results/compact_detector/small_external_visual.csv) · [Speech transfer](results/compact_detector/external_audio.json) · [Fusion method and metrics](results/compact_detector/external_union.json) · [Fusion predictions](results/compact_detector/external_union_predictions.csv)

## PE-AV reference evaluation

The app encodes two three-second excerpts using [Meta PE-AV Large](https://huggingface.co/facebook/pe-av-large). Separate regularized linear probes use the audio and visual embeddings. Each probe is calibrated on out-of-fold margins for its own label. A single fitted dependence parameter combines the two without assuming the events are independent.

| Detection target | Labeled test clips | ROC-AUC | Brier score |
| --- | ---: | ---: | ---: |
| AI audio | 267 | 0.827 | 0.154 |
| AI visuals | 311 | 0.792 | 0.167 |
| AI audio or visuals | 302 | 0.860 | 0.135 |

[![Four creator-held-out evaluation plots showing ROC curves, ROC-AUC by target, probability calibration, and flagging performance](https://github.com/diegobonilla98/Video-AI-Slop-Detection/releases/download/v0.1.0/video-ai-slop-evaluation-v1.png)](https://github.com/diegobonilla98/Video-AI-Slop-Detection/releases/download/v0.1.0/video-ai-slop-evaluation-v1.png)

The five outer folds keep entire creators together. Inner creator-disjoint folds supply out-of-fold margins for calibration and flag-threshold selection. The resulting thresholds yielded **77.9% balanced accuracy**, **73.7% AI recall**, and **82.1% human specificity** on the combined target.

The source CSV describes 315 Shorts. An explicit AI label on either modality makes the combined label positive. Both modalities must be known and non-AI for the combined label to be negative. Uncertain and sound-effects labels stay unknown for their modality. The labeled silent clip contributes a known non-AI audio label. Probability calibration reflects this curated sample. The detector estimates generation origin. The dataset does not label quality. [Reference held-out predictions](results/slop_probability_predictions.csv)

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

Git contains labels, experiment code, evaluation tables, predictions, and the recording scenario. Inference checkpoints are on Hugging Face. Source media and feature caches are generated locally. Set `DOWNLOAD_EXTERNAL_BENCHMARK = True` in `prepare_project.py` to retrieve the external visual dataset.

The compact research scripts cover [candidate evaluation](experiment/evaluate_spark.py), [export](experiment/export_spark.py), [export validation](experiment/validate_spark_artifact.py), [reference timing](experiment/benchmark_spark.py), and [external union scoring](experiment/check_spark_union.py). The archived [reference](results/compact_detector/reference_timings.csv) and [compact](results/compact_detector/small_timings.csv) timing CSVs contain the per-clip measurements.
