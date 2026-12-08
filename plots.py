import csv
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from sklearn.metrics import roc_curve


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REPORT = ROOT / "plots" / "index.html"
INK = "#f4efff"
MUTED = "#b4a9c5"
PANEL = "#191523"
LINE = "#382e48"
COLORS = {"audio": "#78ddca", "visual": "#bca4ff", "either": "#ffca94"}
LABELS = {"audio": "AI audio", "visual": "AI visuals", "either": "Audio or visuals"}
TARGET_LABELS = {"audio": "audio_label", "visual": "video_label", "either": "union_label"}


def result(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def figure(title, subtitle, height=370):
    chart = go.Figure()
    chart.update_layout(
        title={"text": f"{title}<br><sup>{subtitle}</sup>", "x": .025, "xanchor": "left"},
        height=height, paper_bgcolor=PANEL, plot_bgcolor=PANEL,
        font={"family": "Segoe UI, sans-serif", "color": INK, "size": 13},
        margin={"l": 26, "r": 30, "t": 77, "b": 66},
        legend={"orientation": "h", "y": -.22}, hovermode="closest",
    )
    chart.update_xaxes(gridcolor=LINE, zerolinecolor=LINE, automargin=True)
    chart.update_yaxes(gridcolor=LINE, zerolinecolor=LINE, automargin=True)
    return chart


def build_figures():
    report = result("slop_probability_evaluation.json")
    metrics = report["metrics"]
    with (RESULTS / "slop_probability_predictions.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    auc = figure("Detection by modality", "ROC-AUC across creator-held-out clips")
    roc = figure("True and false positive rates", "Swept across probability thresholds")
    reliability = figure("Probability calibration", "Observed AI frequency within probability bins")
    operation = figure("Flagging performance", "Audio or visuals · threshold chosen inside each training fold")
    auc.add_bar(
        y=list(LABELS.values()), x=[metrics[key]["roc_auc"] for key in LABELS], orientation="h",
        marker_color=list(COLORS.values()), text=[
            f"{metrics[key]['roc_auc']:.3f} · n={metrics[key]['n']}" for key in LABELS
        ], textposition="auto", hovertemplate="%{y}<br>ROC-AUC %{x:.3f}<extra></extra>",
    )
    auc.add_vline(x=.5, line_dash="dot", line_color=MUTED)
    auc.update_xaxes(range=[0, 1], title="ROC-AUC")
    auc.update_yaxes(autorange="reversed")

    for key, label in LABELS.items():
        valid = [row for row in rows if int(row[TARGET_LABELS[key]]) >= 0]
        truth = np.array([int(row[TARGET_LABELS[key]]) for row in valid])
        scores = np.array([float(row[key]) for row in valid])
        fpr, tpr, _ = roc_curve(truth, scores)
        roc.add_scatter(x=fpr, y=tpr, name=label, mode="lines", line={"color": COLORS[key], "width": 3},
                        hovertemplate="False positives %{x:.1%}<br>True positives %{y:.1%}<extra></extra>")
        bins = metrics[key]["calibration"]
        reliability.add_scatter(
            x=[item["mean_probability"] for item in bins], y=[item["observed_rate"] for item in bins],
            customdata=[item["n"] for item in bins], name=label, mode="lines+markers",
            line={"color": COLORS[key], "width": 2},
            hovertemplate="Mean probability %{x:.0%}<br>Observed AI %{y:.0%}<br>n=%{customdata}<extra></extra>",
        )
    for chart in (roc, reliability):
        chart.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"color": MUTED, "dash": "dot"})
        chart.update_xaxes(tickformat=".0%", range=[0, 1])
        chart.update_yaxes(tickformat=".0%", range=[0, 1])
    roc.update_xaxes(title="False-positive rate")
    roc.update_yaxes(title="True-positive rate")
    reliability.update_xaxes(title="Mean predicted probability")
    reliability.update_yaxes(title="Observed AI frequency")
    values = report["operating_point"]
    labels = ["Balanced accuracy", "AI recall", "Human specificity"]
    rates = [values[key] for key in ("balanced_accuracy", "recall", "specificity")]
    operation.add_bar(y=labels, x=rates, orientation="h", text=[f"{rate:.1%}" for rate in rates],
                      textposition="auto", marker_color=COLORS["either"],
                      hovertemplate="%{y}<br>%{x:.1%}<extra></extra>")
    operation.update_xaxes(tickformat=".0%", range=[0, 1], title="Rate")
    operation.update_yaxes(autorange="reversed")
    return [auc, roc, reliability, operation]


def main():
    REPORT.parent.mkdir(exist_ok=True)
    figures = build_figures()
    plots = "".join(
        "<section>" + chart.to_html(full_html=False, include_plotlyjs=False, div_id=f"plot-{index}",
                                   config={"responsive": True, "displayModeBar": False}) + "</section>"
        for index, chart in enumerate(figures, start=1)
    )
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Video AI Slop Detection | Evaluation</title><style>
*{{box-sizing:border-box}} body{{margin:0;background:#100d17;color:{INK};font:16px/1.6 'Segoe UI',sans-serif}}
main{{margin:auto;max-width:1400px;padding:48px 26px}} h1{{font-size:clamp(34px,6vw,65px);margin:0;letter-spacing:-.05em}}
p{{color:{MUTED};max-width:78ch;margin:0 0 24px}} a{{color:{COLORS['visual']}}}
.grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}}
section{{background:{PANEL};border:1px solid {LINE};border-radius:16px;overflow:hidden}}
footer{{margin-top:24px;color:{MUTED}}} @media(max-width:850px){{.grid{{grid-template-columns:1fr}} main{{padding:30px 12px}}}}
</style><script>{get_plotlyjs()}</script></head><body><main>
<h1>Video AI Slop Detection</h1>
<p>Calibrated probability estimates for AI-generated audio, visual content, or either. Evaluation uses five creator-disjoint folds.</p>
<div class="grid">{plots}</div>
<footer>Sources <a href="../results/slop_probability_evaluation.json">Evaluation</a> ·
<a href="../results/slop_probability_predictions.csv">Held-out predictions</a></footer>
</main></body></html>"""
    REPORT.write_text(page, encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
