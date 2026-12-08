import csv
import json
from pathlib import Path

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
ACCENT = "#bca4ff"
TEAL = "#78ddca"
BASELINE = "#8c7aa8"


def result(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def figure(title, subtitle, height=350):
    chart = go.Figure()
    chart.update_layout(
        title={"text": f"{title}<br><sup>{subtitle}</sup>", "x": .025, "xanchor": "left"},
        height=height, paper_bgcolor=PANEL, plot_bgcolor=PANEL,
        font={"family": "Segoe UI, sans-serif", "color": INK, "size": 13},
        margin={"l": 25, "r": 35, "t": 80, "b": 50},
        legend={"orientation": "h", "y": -.22}, hovermode="closest",
    )
    chart.update_xaxes(gridcolor=LINE, zerolinecolor=LINE, automargin=True)
    chart.update_yaxes(gridcolor=LINE, zerolinecolor=LINE, automargin=True)
    return chart


def comparison(title, subtitle, labels, rates, highlights=()):
    chart = figure(title, subtitle, 365)
    chart.add_bar(x=rates, y=labels, orientation="h",
                  marker_color=[ACCENT if index in highlights else BASELINE for index in range(len(labels))],
                  text=[f"{rate:.1%}" for rate in rates], textposition="outside", cliponaxis=False,
                  hovertemplate="%{y}<br>%{x:.1%}<extra></extra>")
    chart.add_vline(x=.5, line_dash="dot", line_color=MUTED, opacity=.55)
    chart.update_xaxes(tickformat=".0%", range=[0, 1], title="Balanced accuracy")
    chart.update_yaxes(autorange="reversed")
    return chart


def external_roc(external):
    with (RESULTS / "v2_external_predictions.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    y = [int(row["label"]) for row in rows]
    chart = figure("External ranking", "AIGVDet validation · 100 cropped clips", 370)
    legend = (("v1_video", "Original video classifier", BASELINE),
              ("nested_selection", "Style-invariant candidate", TEAL))
    for key, label, color in legend:
        scores = [float(row[key]) for row in rows]
        false_positive, true_positive, _ = roc_curve(y, scores)
        chart.add_scatter(x=false_positive, y=true_positive, mode="lines",
                          name=f"{label} · {external[key]['roc_auc']:.3f}",
                          line={"color": color, "width": 3},
                          hovertemplate="False-positive rate: %{x:.0%}<br>True-positive rate: %{y:.0%}<extra></extra>")
    chart.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"color": MUTED, "dash": "dot"})
    chart.update_xaxes(title="False-positive rate", tickformat=".0%", range=[0, 1])
    chart.update_yaxes(title="True-positive rate", tickformat=".0%", range=[0, 1])
    return chart


def style_transfer(iteration):
    chart = figure("Transfer to unseen styles", "Each test style and its creators were excluded from training", 370)
    transfer = iteration["leave_one_style_out"]
    labels = [style.capitalize() for style in transfer]
    for key, label, color in (("v1_video", "Original", BASELINE), ("nested_selection", "Nested selection", ACCENT)):
        rates = [item[key]["balanced_accuracy"] for item in transfer.values()]
        chart.add_bar(x=labels, y=rates, name=label, marker_color=color, text=[f"{rate:.1%}" for rate in rates],
                      textposition="outside", hovertemplate="%{x}<br>%{y:.1%}<extra></extra>")
    chart.add_hline(y=.5, line_dash="dot", line_color=MUTED)
    chart.update_yaxes(tickformat=".0%", range=[0, 1], title="Balanced accuracy")
    return chart


def review_coverage(triage):
    chart = figure("Accuracy and review coverage", "Fixed review thresholds learned from the Shorts training folds", 370)
    for dataset, color, label in (("shorts", ACCENT, "Shorts"), ("external", TEAL, "AIGVDet")):
        scores = triage[dataset]
        x = [scores["coverage"], 1]
        y = [scores["accepted"]["balanced_accuracy"], scores["all"]["balanced_accuracy"]]
        chart.add_scatter(
            x=x, y=y, mode="markers+lines", name=label, line={"color": color, "width": 2, "dash": "dot"},
            marker={"size": 11, "symbol": ["diamond", "circle"]}, customdata=["Review enabled", "All clips labeled"],
            hovertemplate="%{customdata}<br>Coverage: %{x:.1%}<br>Balanced accuracy: %{y:.1%}<extra></extra>",
        )
    chart.update_xaxes(tickformat=".0%", range=[.65, 1.035], title="Share labeled automatically")
    chart.update_yaxes(tickformat=".0%", range=[.60, .90], title="Balanced accuracy")
    return chart


def confusion(baseline):
    chart = figure("Original classifier errors", "Creator-disjoint Shorts folds · 311 labels", 325)
    tn, fp, fn, tp = baseline["confusion_tn_fp_fn_tp"]
    cells = [[tn, fp], [fn, tp]]
    chart.add_heatmap(
        z=cells, x=["Human", "AI"], y=["Human", "AI"], text=cells, texttemplate="%{text}",
        colorscale=[[0, "#21192d"], [1, "#8460ce"]], showscale=False,
        hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z} clips<extra></extra>",
    )
    chart.update_xaxes(title="Predicted label", showgrid=False)
    chart.update_yaxes(title="Dataset label", autorange="reversed", showgrid=False)
    return chart


def build_figures():
    original, iteration, triage = (result(name) for name in ("evaluation.json", "v2_evaluation.json", "v2_triage.json"))
    v1 = original["metrics"]
    v2 = iteration["metrics"]
    return [
        comparison("Zero-shot and trained baselines", "Creator-disjoint Shorts folds · 311 labeled clips",
                   ["Zero-shot video", "Zero-shot audio + video", "Audio probe", "Video probe", "Late fusion"],
                   [v1[method]["balanced_accuracy"] for method in
                    ("zero_video", "zero_joint", "probe_audio", "probe_video", "probe_late_fusion")], (3,)),
        comparison("Second-round classifiers", "Same Shorts folds · candidate comparison is exploratory",
                   ["Original video", "Creator weighted", "Style invariant", "Excerpt kernel", "Forensic cues",
                    "Visual hybrid", "Nested selection"],
                   [v2[method]["balanced_accuracy"] for method in
                    ("v1_video", "creator_weighted", "style_invariant", "window_kernel", "forensic_cues",
                     "visual_hybrid", "nested_selection")], (0, 6)),
        confusion(v1["probe_video"]),
        style_transfer(iteration),
        external_roc(iteration["external"]["metrics"]),
        review_coverage(triage),
    ]


def main():
    REPORT.parent.mkdir(exist_ok=True)
    figures = build_figures()
    plots = "".join(
        "<section>" + chart.to_html(full_html=False, include_plotlyjs=False, div_id=f"plot-{index}",
                                   config={"responsive": True, "displayModeBar": False}) + "</section>"
        for index, chart in enumerate(figures, start=1)
    )
    report = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Slop Video Lab | Evaluation</title><style>
*{{box-sizing:border-box}} body{{margin:0;background:#100d17;color:{INK};font:16px/1.6 'Segoe UI',sans-serif}}
main{{margin:auto;max-width:1400px;padding:48px 26px}} h1{{font-size:clamp(34px,6vw,65px);margin:0;letter-spacing:-.05em}}
p{{color:{MUTED};max-width:78ch;margin:0 0 24px}} a{{color:{ACCENT}}}
.grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}}
section{{background:{PANEL};border:1px solid {LINE};border-radius:16px;overflow:hidden}}
footer{{margin-top:24px;color:{MUTED}}} @media(max-width:850px){{.grid{{grid-template-columns:1fr}} main{{padding:30px 12px}}}}
</style><script>{get_plotlyjs()}</script></head><body><main>
<h1>Slop Video Lab</h1><p>PE-AV Large evaluation on 311 labeled Shorts and 100 AIGVDet clips.
Review-mode accuracy applies to the automatic decisions, and coverage shows how many clips received one.</p>
<div class="grid">{plots}</div>
<footer>Sources <a href="../results/evaluation.json">Original experiment</a> ·
<a href="../results/v2_evaluation.json">Second round</a> ·
<a href="../results/v2_triage.json">Review-mode evaluation</a> ·
<a href="https://huggingface.co/datasets/xmulz/AIGVDet">AIGVDet dataset</a></footer>
</main></body></html>"""
    REPORT.write_text(report, encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
