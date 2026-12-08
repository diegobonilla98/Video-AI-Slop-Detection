# Slop Video Lab

A local research app for estimating whether a video's **visuals** were AI-generated. It uses Meta's frozen [PE-AV Large](https://huggingface.co/facebook/pe-av-large) encoder and a regularized linear classifier. The label describes visual origin. The dataset has no annotation for production quality.

## Run locally

Use Python 3.11. Install [Deno](https://deno.com/) for YouTube extraction. For GPU inference, install the PyTorch and torchvision wheels matching your CUDA setup first using the [PyTorch installer](https://pytorch.org/get-started/locally/).

```powershell
python -m pip install -r requirements.txt
python prepare_project.py
python app.py
```

Open [Slop Video Lab](http://127.0.0.1:7860). The app accepts MP4, MOV, MKV, WebM, and AVI uploads, plus YouTube videos, YouTube Shorts, and public HTTPS URLs that serve a video file. Inputs are limited to ten minutes and 200 MiB. The initial prediction loads the encoder. Tested locally with an RTX 4050 laptop GPU and PyTorch CUDA 13. CPU inference is supported and takes longer.

The primary decision uses two excerpts near 25% and 75% of the clip. Excerpt scores show how the same classifier scores each excerpt individually. Positive margins lean AI and negative margins lean human. The margins are uncalibrated. With review mode enabled, scores near the decision boundary return **Needs review**. In the Gradio app, the review setting is checked by default. The Python classifier's binary behavior remains available through `experiment.classify_short.classify`.

## Results

Open [interactive plots](plots/index.html) in a browser. The report works offline and draws from the tracked JSON and CSV results. The app’s **Evaluation** tab uses the same charts.

| Evaluation | Balanced accuracy | Coverage |
| --- | ---: | ---: |
| Shorts, PE-AV zero-shot video | 51.4% | 100% |
| Shorts, original trained video probe | 69.7% | 100% |
| Shorts, original probe with review | 78.3% | 74.0% |
| AIGVDet, original probe | 82.0% | 100% |
| AIGVDet, original probe with review | 83.3% | 77.0% |

The Shorts dataset contains 315 clips. The five creator-disjoint folds evaluate the 311 with definite visual labels. The encoder stayed frozen. Model regularization and review thresholds were learned inside the training folds. Accuracy with review is computed among the accepted decisions. The new style-invariant classifier reached 71.9% in exploratory Shorts comparisons. Nested selection reached 67.4%, and the frozen candidate tied the original at 82% on the 100-clip AIGVDet split. Leave-style-out checks show weak transfer to unseen animation.

- [Original experiment and prompts](results/evaluation.json)
- [Original held-out predictions](results/held_out_predictions.csv)
- [Second-round model comparison](results/v2_evaluation.json)
- [Second-round held-out predictions](results/v2_held_out_predictions.csv)
- [External predictions](results/v2_external_predictions.csv)
- [Review thresholds and coverage](results/v2_triage.json)
- [Original trained probes](results/linear_probes.json)

## Reproduce the experiments

From the repository root, run these modules with Python 3.11. Set `DOWNLOAD_EXTERNAL_BENCHMARK = True` in `prepare_project.py` before the second-round experiment.

```powershell
python prepare_project.py
python download_shorts.py
python -m experiment.inspect_dataset
python -m experiment.embed_pe_av
python -m experiment.evaluate_pe_av
python -m experiment.visual_cues
python -m experiment.embed_external_aigvdet
python -m experiment.improve_pe_av
python -m experiment.score_triage
python plots.py
```

Local data directories are `shorts/` for the dataset media, `.model-cache/` for the pinned model, and `results/` subdirectories for raw benchmark data and computed feature caches. Downloads may depend on the continuing availability of the original URLs. The external check uses the [AIGVDet](https://huggingface.co/datasets/xmulz/AIGVDet) Moonvalley/VOS cropped validation archive. Its clips are packaged as numbered JPEG sequences and were sampled in order. The repository tracks labels, public source IDs, scripts, learned probe weights, and numerical results. Source media, images, model checkpoints, and feature caches are local.
