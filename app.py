import base64
import gc
import html
import logging
import os
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import gradio as gr
import matplotlib
import torch
import urllib3
from PIL import Image

from experiment.classify_short import analyze
from experiment.embed_pe_av import load_encoder
from experiment.model_hub import COMPACT_FILES, COMPACT_FOLDER, download_checkpoint
from experiment.spark_artifact import Detector
from plots import build_figures, result
from video_sources import MAX_BYTES, fetch_video


ROOT = Path(__file__).resolve().parent
STYLESHEET = ROOT / "app.css"
DURATION_LIMIT = 600
PORT = 7860
REFERENCE = "PE-AV Large"
COMPACT = "PE-Core Small + EfficientAT MN04 (CUDA)"


@lru_cache(maxsize=1)
def compact_detector():
    if not torch.cuda.is_available():
        raise ValueError("The compact FP16 model requires a CUDA device.")
    configured = os.environ.get("SLOP_COMPACT_MODEL_DIR")
    folder = Path(configured).expanduser() if configured else ROOT / "models" / "spark-final-model"
    if configured:
        if not (folder / "model.json").is_file():
            raise ValueError("SLOP_COMPACT_MODEL_DIR must point to a compact checkpoint folder containing model.json.")
    elif not all((folder / filename).is_file() for filename in COMPACT_FILES):
        research = ROOT / "results" / "spark_research" / "artifacts" / COMPACT_FOLDER
        folder = (research if all((research / filename).is_file() for filename in COMPACT_FILES)
                  else download_checkpoint(COMPACT_FOLDER, COMPACT_FILES))
    return Detector(folder, device="cuda")

EXAMPLE_SHORTS = {
    "AI · Realistic": "https://www.youtube.com/shorts/ZsCLTsFU7UQ",
    "AI · 3D animation": "https://www.youtube.com/shorts/-mPoX5jUYnE",
    "AI · 2D animation (1)": "https://www.youtube.com/shorts/i5G0qYx9_kY",
    "AI · 2D animation (2)": "https://www.youtube.com/shorts/PS7RnkT7r0s",
    "Human · Realistic (1)": "https://www.youtube.com/shorts/QQ_8KvC-baw",
    "Human · Realistic (2)": "https://www.youtube.com/shorts/HWbs4NK_Jxk",
}
LOG = logging.getLogger(__name__)
RADAR = '<div class="radar" aria-hidden="true"><i></i><i></i><i></i><b></b></div>'
READY = (
    f'<div class="empty-state">{RADAR}<h3>Ready to analyze</h3>'
    '<p>Upload a video or paste a link to get separate AI audio and visual probabilities.</p></div>'
)


def hero():
    bars = "".join(
        f'<i style="--height:{height}px;--light:{.27 + height / 250:.2f}"></i>'
        for height in (2, 3, 5, 3, 8, 11, 17, 7, 24, 16, 8, 5, 9, 25, 16, 37, 19, 8, 14,
                       21, 33, 54, 38, 67, 45, 70, 53, 117, 153, 165, 133, 87, 116, 72, 46,
                       41, 28, 22, 16, 10, 5, 9, 4, 8, 2, 4, 2)
    )
    return f"""<section class="hero">
      <h1>Spot AI in<br>short videos.</h1>
      <p>Detect signs of AI-generated audio, visuals, or both.</p>
      <div class="signal" aria-hidden="true"><div class="signal-grid"></div><div class="signal-bars">{bars}</div></div>
    </section>"""


def metrics_strip():
    values = result("slop_probability_evaluation.json")["metrics"]
    return f"""<section class="metrics-strip" aria-label="Creator-held-out evaluation">
      <div><strong>{values['audio']['roc_auc']:.2f}</strong><span>AI audio ROC-AUC</span></div>
      <div><strong>{values['visual']['roc_auc']:.2f}</strong><span>AI visuals ROC-AUC</span></div>
      <div><strong>{values['either']['roc_auc']:.2f}</strong><span>Overall ROC-AUC</span></div>
    </section>"""


def source_fields(source):
    return gr.update(visible=source == "Upload"), gr.update(visible=source == "Video URL")


def select_example(example):
    if example is None:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip()
    return "Video URL", gr.update(visible=False), gr.update(value=EXAMPLE_SHORTS[example], visible=True), READY


def inspect_media(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("The video file is empty or missing.")
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("The video is larger than 200 MiB.")
    with av.open(str(path), options={"protocol_whitelist": "file"}) as container:
        if not container.streams.video:
            raise ValueError("The file has no video stream.")
        if not (set(container.format.name.split(",")) & {"mp4", "mov", "webm", "matroska", "avi"}):
            raise ValueError("Use an MP4, MOV, MKV, WebM, or AVI file.")
        duration = container.duration / av.time_base if container.duration else 0
        if not 0 < duration <= DURATION_LIMIT:
            raise ValueError("Choose a video with a known duration of 10 minutes or less.")


def probability_row(label, probability, style):
    if probability is None:
        return f'<div class="probability-line {style}"><span>{label}</span><strong>Unscored</strong></div>'
    return (
        f'<div class="probability-line {style}"><span>{label}</span><strong>{probability:.1%}</strong>'
        f'<div class="probability-track" aria-hidden="true"><i style="width:{probability:.2%}"></i></div></div>'
    )


def overall_score(label, score, threshold):
    gap = abs(score - threshold) * 100
    distance = f"{gap:.1f}" if gap >= 0.05 else "Less than 0.1"
    side = "above" if score > threshold else "below"
    margin = f"{distance} percentage points {side} the threshold" if gap else "At the flag threshold"
    return f"""<div class="probability-line overall">
      <span>{label}</span><strong>{score:.1%}</strong>
      <div class="decision-scale" style="--threshold:{threshold:.4%};--score:{score:.4%}">
        <div class="scale-caption"><span>Flag threshold {threshold:.1%}</span></div>
        <div class="probability-track" aria-hidden="true"><i></i><b></b></div>
        <div class="scale-endpoints" aria-hidden="true"><span>0%</span><span>100%</span></div>
      </div>
      <p class="threshold-margin">{margin}</p>
    </div>"""


def evidence_cell(label, delta):
    points = delta * 100
    tone = "raises" if round(points, 1) > 0 else "lowers" if round(points, 1) < 0 else "neutral"
    value = f"{points:+.1f}" if tone != "neutral" else "0.0"
    strength = min(abs(points) / 20, 1)
    return (f'<div class="evidence-cell {tone}" style="--strength:{strength:.3f}">'
            f'<span>{label}</span><strong>{value} pp</strong></div>')


def excerpt_evidence(excerpts, audio_scored):
    cards = []
    for index, excerpt in enumerate(excerpts, start=1):
        frame = Image.fromarray(excerpt["frame"]).resize((112, 112), Image.Resampling.BOX)
        with BytesIO() as thumbnail_file:
            frame.save(thumbnail_file, format="JPEG")
            thumbnail = base64.b64encode(thumbnail_file.getvalue()).decode("ascii")
        deltas = excerpt["deltas"]
        labels = ("Overall", "Visuals", "Audio") if audio_scored else ("Visuals",)
        cells = "".join(evidence_cell(label, deltas[label]) for label in labels)
        cards.append(f"""<div class="excerpt-card">
          <div class="excerpt-heading">
            <img src="data:image/jpeg;base64,{thumbnail}" alt="Sample frame from excerpt {index}" width="46" height="46">
            <div><h5>Excerpt {index}</h5><span>{excerpt['start']:.1f}–{excerpt['end']:.1f} s</span></div>
          </div>
          <div class="excerpt-scores">{cells}</div>
        </div>""")
    return f"""<section class="excerpt-evidence" aria-label="Evidence by excerpt">
      <h4>Evidence by excerpt</h4>
      <p>Score effect of including each excerpt versus using the other alone. pp = percentage points.</p>
      <div class="excerpt-grid">{''.join(cards)}</div>
    </section>"""


def result_card(details):
    labels = {"scored": "AI audio or visuals", "no_track": "AI visuals only", "silent_excerpts": "AI visuals only"}
    heading = "Flagged for AI-generated content" if details["flagged"] else "Below flag threshold"
    state = "ai" if details["flagged"] else "human"
    status = details["audio_status"]
    audio_notes = {
        "scored": "",
        "no_track": "This video has no audio track. The overall estimate uses visuals.",
        "silent_excerpts": "The sampled audio excerpts are silent. The overall estimate uses visuals.",
    }
    overall = overall_score(labels[status], details["either_probability"], details["flag_threshold"])
    audio = probability_row("AI audio", details["audio_probability"], "sound")
    visual = probability_row("AI visuals", details["visual_probability"], "visual")
    note = f'<p class="score-note">{audio_notes[status]}</p>' if audio_notes[status] else ""
    evidence = excerpt_evidence(details["excerpt_evidence"], status == "scored")
    return f"""<div class="decision {state}">
      <div role="status">
        <p class="decision-caption">{html.escape(details.get("model", REFERENCE))}</p><h3>{heading}</h3>
        <div class="probability-grid">{overall}{audio}{visual}</div>
        {note}
      </div>
      {evidence}
    </div>"""


def error_card(message):
    return f'<div class="decision error" role="alert"><h3>Couldn’t analyze video</h3><p>{html.escape(message)}</p></div>'


def run_analysis(source, upload, link, model=REFERENCE, progress=gr.Progress()):
    try:
        if model not in (REFERENCE, COMPACT):
            raise ValueError("Choose an inference model.")
        if source == "Upload" and not upload:
            return error_card("Choose a video file first.")
        if source == "Video URL" and not link.strip():
            return error_card("Paste a YouTube or public HTTPS video link.")
        with TemporaryDirectory(prefix="slop-video-") as directory:
            progress(.15, desc="Preparing video")
            if source == "Upload":
                path = Path(upload)
            elif source == "Video URL":
                path = fetch_video(link.strip(), Path(directory))
            else:
                raise ValueError("Choose Upload or Video URL.")
            inspect_media(path)
            progress(.45, desc="Loading selected model and analyzing two excerpts")
            inactive = compact_detector if model == REFERENCE else load_encoder
            if inactive.cache_info().currsize:
                inactive.cache_clear()
                gc.collect()
                torch.cuda.empty_cache()
            if model == REFERENCE:
                details = analyze(path, include_evidence=True)
            else:
                details = compact_detector().analyze(path, evidence=True)
            details["model"] = model
            progress(1, desc="Analysis complete")
            return result_card(details)
    except ValueError as exc:
        return error_card(str(exc))
    except (av.error.FFmpegError, OSError, urllib3.exceptions.HTTPError):
        return error_card("The video could not be opened or downloaded. Try a playable MP4 or another link.")
    except Exception:
        LOG.exception("Video analysis failed")
        return error_card("Analysis stopped. Check the local terminal and model setup.")


def run_url(link, model=REFERENCE):
    return run_analysis("Video URL", None, link, model)


def create_app():
    with gr.Blocks(title="Video AI Slop Detection", fill_width=True, analytics_enabled=False, delete_cache=(3600, 3600)) as app:
        gr.HTML('<div class="brand"><i aria-hidden="true">◈</i><span>Video AI Slop</span></div>', elem_id="brand")
        with gr.Tabs(elem_id="top-tabs"):
            with gr.Tab("Analyze", id="analyze", elem_id="analyze-view"):
                gr.HTML(hero(), elem_id="hero-region")
                with gr.Row(elem_id="analyzer"):
                    with gr.Column(scale=10, min_width=0, elem_classes=["tool-panel", "source-panel"]):
                        gr.HTML('<h2>Video source</h2>')
                        source = gr.Radio(["Upload", "Video URL"], value="Upload", show_label=False,
                                          label="Video source type", elem_id="source-mode")
                        upload = gr.File(
                            label="Video file", show_label=False, height=184, elem_id="video-upload",
                            file_count="single", file_types=[".mp4", ".mov", ".mkv", ".webm", ".avi"],
                        )
                        link = gr.Textbox(
                            label="Video URL", placeholder="https://www.youtube.com/shorts/…",
                            info="YouTube Shorts, watch links, or public HTTPS video files.",
                            visible=False, elem_id="video-link",
                        )
                        gr.HTML('<p class="input-note">Two excerpts per clip · Up to 10 minutes</p>')
                        model = gr.Dropdown([REFERENCE, COMPACT], value=REFERENCE, label="Inference model",
                                            interactive=True, filterable=False, elem_id="inference-model")
                        button = gr.Button("Analyze video", variant="primary", elem_id="analyze-button")
                        examples = gr.Dropdown(
                            choices=list(EXAMPLE_SHORTS), label="Example Shorts", value=None,
                            info="Labels are provided for comparison.",
                            interactive=True, filterable=False, elem_id="example-shorts",
                        )
                    with gr.Column(scale=12, min_width=0, elem_classes=["tool-panel", "analysis-panel"]):
                        gr.HTML('<h2>Analysis</h2>')
                        output = gr.HTML(READY, elem_id="analysis-output")
                gr.HTML(metrics_strip(), elem_id="metrics")
            with gr.Tab("Evaluation", id="evaluation", elem_id="evaluation-view"):
                gr.HTML(
                    '<div class="evaluation-title"><h1>Evaluation</h1>'
                    '<p>Separate targets for AI audio, AI visuals, and either. All scores use creators held out of training.</p></div>'
                )
                figures = build_figures()
                for offset in range(0, len(figures), 2):
                    with gr.Row(elem_classes=["evidence-row"]):
                        for chart in figures[offset:offset + 2]:
                            gr.Plot(value=chart, show_label=False, container=False, scale=1, min_width=260)
        source.change(source_fields, source, [upload, link], queue=False, api_visibility="private")
        examples.input(select_example, examples, [source, upload, link, output],
                       queue=False, api_visibility="private")
        button.click(run_analysis, [source, upload, link, model], output,
                     api_name="analyze", concurrency_id="encoder")
        link.submit(run_url, [link, model], output, api_name="analyze_url", concurrency_id="encoder")
    return app.queue(default_concurrency_limit=1, max_size=8)


if __name__ == "__main__":
    matplotlib.use("Agg")
    create_app().launch(
        server_name="127.0.0.1", server_port=PORT, share=False, max_file_size=MAX_BYTES,
        theme=gr.themes.Base(primary_hue="violet", neutral_hue="slate"),
        css=STYLESHEET.read_text(encoding="utf-8"), footer_links=[],
    )
