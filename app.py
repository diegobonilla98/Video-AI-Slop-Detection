import html
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import gradio as gr
import urllib3

from experiment.classify_short import analyze
from plots import build_figures, result
from video_sources import MAX_BYTES, fetch_video


ROOT = Path(__file__).resolve().parent
STYLESHEET = ROOT / "app.css"
DURATION_LIMIT = 600
PORT = 7860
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


def result_card(details):
    labels = {"scored": "AI audio or visuals", "no_track": "AI visuals only", "silent_excerpts": "AI visuals only"}
    heading = "Flagged for AI-generated content" if details["flagged"] else "Below flag threshold"
    state = "ai" if details["flagged"] else "human"
    status = details["audio_status"]
    audio_notes = {
        "scored": "Audio and visual probabilities use two sampled excerpts.",
        "no_track": "This video has no audio track. The overall estimate uses visuals.",
        "silent_excerpts": "The sampled audio excerpts are silent. The overall estimate uses visuals.",
    }
    overall = probability_row(labels[status], details["either_probability"], "overall")
    audio = probability_row("AI audio", details["audio_probability"], "sound")
    visual = probability_row("AI visuals", details["visual_probability"], "visual")
    return f"""<div class="decision {state}" role="status">
      <p class="decision-caption">Short-video analysis</p><h3>{heading}</h3>
      <div class="probability-grid">{overall}{audio}{visual}</div>
      <p class="score-note">{audio_notes[status]} Flag threshold {details['flag_threshold']:.1%}.</p>
    </div>"""


def error_card(message):
    return f'<div class="decision error" role="alert"><h3>Couldn’t analyze video</h3><p>{html.escape(message)}</p></div>'


def run_analysis(source, upload, link, progress=gr.Progress()):
    try:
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
            progress(.45, desc="Analyzing two excerpts")
            details = analyze(path)
            progress(1, desc="Analysis complete")
            return result_card(details)
    except ValueError as exc:
        return error_card(str(exc))
    except (av.error.FFmpegError, OSError, urllib3.exceptions.HTTPError):
        return error_card("The video could not be opened or downloaded. Try a playable MP4 or another link.")
    except Exception:
        LOG.exception("Video analysis failed")
        return error_card("Analysis stopped. Check the local terminal and model setup.")


def run_url(link):
    return run_analysis("Video URL", None, link)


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
                        button = gr.Button("Analyze video", variant="primary", elem_id="analyze-button")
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
        button.click(run_analysis, [source, upload, link], output,
                     api_name="analyze", concurrency_id="encoder")
        link.submit(run_url, link, output, api_name="analyze_url", concurrency_id="encoder")
    return app.queue(default_concurrency_limit=1, max_size=8)


if __name__ == "__main__":
    create_app().launch(
        server_name="127.0.0.1", server_port=PORT, share=False, max_file_size=MAX_BYTES,
        theme=gr.themes.Base(primary_hue="violet", neutral_hue="slate"),
        css=STYLESHEET.read_text(encoding="utf-8"), footer_links=[],
    )
