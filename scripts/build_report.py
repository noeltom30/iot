"""Build self-contained HTML and evidence-based figures for the implementation report."""
from __future__ import annotations

import base64
import hashlib
import html
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports"
ASSETS = REPORT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})


def save_architecture():
    fig, ax = plt.subplots(figsize=(12, 6.8))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    colors = {"source": "#edf3f8", "process": "#e7f1f0", "model": "#edf0fb"}
    def box(x, y, title, detail, kind="process", w=.205, h=.17):
        ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0.012,rounding_size=0.015",
                                   linewidth=1.1, edgecolor="#9aabb8", facecolor=colors[kind]))
        ax.text(x, y+.032, title, ha="center", va="center", fontweight="bold", fontsize=11, color="#111827")
        ax.text(x, y-.025, detail, ha="center", va="center", fontsize=9.3, linespacing=1.5, color="#334155")
    def arrow(start, stop, label=None):
        ax.annotate("", xy=stop, xytext=start, arrowprops={"arrowstyle": "-|>", "lw": 1.5, "color": "#526574"})
        if label:
            ax.text((start[0]+stop[0])/2, (start[1]+stop[1])/2+.035, label,
                    ha="center", fontsize=8.5, color="#526574")
    ax.text(.015, .96, "OFFLINE EXPERIMENT", fontsize=10, fontweight="bold", color="#526574")
    box(.12, .79, "Published data", "Coordinate CSVs\nClinical workbook", "source")
    box(.37, .79, "Match and clean", "Participant and arm labels\nTracking quality rules")
    box(.62, .79, "Summarize movement", "12 measurements\nOne row per arm")
    box(.87, .79, "Grouped evaluation", "Training and tuning\nSeparated by participant", "model")
    arrow((.235,.79),(.255,.79)); arrow((.485,.79),(.505,.79)); arrow((.735,.79),(.755,.79))
    box(.62, .48, "Saved model bundles", "Held-out fold models\nFinal all-data model", "model")
    box(.87, .48, "Evidence outputs", "Held-out predictions\nMetrics and comparisons", "source")
    arrow((.87,.69),(.87,.58)); arrow((.80,.69),(.69,.58))
    ax.text(.015, .31, "LOCAL PREDICTION AND EXPLORATION", fontsize=10, fontweight="bold", color="#526574")
    box(.12,.15,"Coordinate input","Study example or\nuploaded CSV", "source")
    box(.37,.15,"Same processing","Clean coordinates\nCalculate features")
    box(.62,.15,"Model prediction","Select fold or final bundle\nApply quality checks", "model")
    box(.87,.15,"Arm Motion Lab","Score and quality\nSkeleton and plots", "source")
    arrow((.235,.15),(.255,.15)); arrow((.485,.15),(.505,.15)); arrow((.735,.15),(.755,.15))
    arrow((.62,.38),(.62,.25))
    fig.subplots_adjust(left=.02,right=.98,top=.99,bottom=.02)
    fig.savefig(ASSETS / "architecture.svg", bbox_inches="tight")
    fig.savefig(ASSETS / "architecture.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def save_result_figures():
    metrics = pd.read_csv(ROOT / "results/metrics.csv").set_index("model").loc[["dummy", "random_forest", "ridge"]]
    labels = ["Mean baseline", "Random Forest", "Ridge regression"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = ["#a4b4c2", "#438c87", "#476baf"]
    for ax, column, title in zip(axes, ["mae", "participant_balanced_mae"], ["Mean absolute error", "Participant balanced MAE"]):
        bars = ax.bar(labels, metrics[column], color=colors, width=.62)
        ax.bar_label(bars, fmt="%.4f", padding=5, fontsize=10)
        ax.set(ylim=(0,.285), ylabel="Error on the 0–1 score scale", title=title)
        ax.tick_params(axis="x", labelsize=10)
        ax.set_axisbelow(True); ax.grid(axis="y", alpha=.18)
    fig.tight_layout(pad=2)
    fig.savefig(ASSETS / "model_comparison.svg", bbox_inches="tight")
    fig.savefig(ASSETS / "model_comparison.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    oof = pd.read_csv(ROOT / "results/oof_predictions.csv")
    fig, ax = plt.subplots(figsize=(9,5))
    ax.plot([0,1],[0,1], linestyle="--",color="#8d99a6",label="Perfect average agreement")
    for model, label, color in [("random_forest","Random Forest","#438c87"),("ridge","Ridge regression","#476baf")]:
        means = oof.loc[oof.model==model].groupby("actual_score").predicted_score.mean()
        ax.plot(means.index,means.values,marker="o",lw=2.2,label=label,color=color)
    ax.set(xlabel="Clinician score",ylabel="Average held-out prediction",xlim=(-.025,1.025),ylim=(-.025,1.025),
           xticks=[0,.25,.5,.75,1],yticks=[0,.25,.5,.75,1])
    ax.grid(alpha=.16); ax.legend(loc="upper left",frameon=False)
    fig.tight_layout(pad=1.8)
    fig.savefig(ASSETS / "score_bias.svg", bbox_inches="tight")
    fig.savefig(ASSETS / "score_bias.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def inline(text: str) -> str:
    pieces, last = [], 0
    pattern = re.compile(r"`([^`]+)`|\*\*(.+?)\*\*|\[([^\]]+)\]\(([^)]+)\)")
    for match in pattern.finditer(text):
        pieces.append(html.escape(text[last:match.start()]))
        if match.group(1) is not None:
            pieces.append("<code>" + html.escape(match.group(1)) + "</code>")
        elif match.group(2) is not None:
            pieces.append("<strong>" + inline(match.group(2)) + "</strong>")
        else:
            pieces.append(f'<a href="{html.escape(match.group(4),quote=True)}">{html.escape(match.group(3))}</a>')
        last=match.end()
    pieces.append(html.escape(text[last:]))
    return "".join(pieces)


def render_markdown(source: str):
    lines = source.splitlines()
    output, toc, paragraph = [], [], []
    def flush():
        if paragraph:
            text = " ".join(paragraph)
            if text.startswith("*") and text.endswith("*") and not text.startswith("**"):
                output.append('<p class="caption">' + inline(text[1:-1]) + "</p>")
            elif text.startswith("Source:"):
                output.append('<p class="source">' + inline(text) + "</p>")
            else:
                output.append("<p>" + inline(text) + "</p>")
            paragraph.clear()
    i=0
    while i<len(lines):
        line=lines[i]
        if not line.strip():
            flush(); i+=1; continue
        heading=re.match(r"^(#{1,3}) (.+)$",line)
        if heading:
            flush(); level=len(heading.group(1)); text=heading.group(2)
            identifier=re.sub(r"[^a-z0-9]+","-",text.lower()).strip("-")
            output.append(f'<h{level} id="{identifier}">{inline(text)}</h{level}>')
            if level==2:
                toc.append((identifier,text))
            i+=1; continue
        if line.startswith("```"):
            flush(); block=[];i+=1
            while i<len(lines) and not lines[i].startswith("```"):
                block.append(lines[i]);i+=1
            output.append("<pre><code>"+html.escape("\n".join(block))+"</code></pre>"); i+=1;continue
        image=re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)",line)
        if image:
            flush(); path=REPORT / image.group(2)
            if not path.resolve().is_relative_to(REPORT.resolve()):
                raise ValueError("Image outside report directory")
            encoded=base64.b64encode(path.read_bytes()).decode("ascii")
            output.append(f'<figure><img src="data:image/svg+xml;base64,{encoded}" alt="{html.escape(image.group(1),quote=True)}"></figure>')
            i+=1;continue
        if line.startswith("|"):
            flush(); rows=[]
            while i<len(lines) and lines[i].startswith("|"):
                cells=[x.strip() for x in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?",x) for x in cells):
                    rows.append(cells)
                i+=1
            content=['<div class="table-wrap"><table><thead><tr>']
            content += ["<th scope=\"col\">"+inline(c)+"</th>" for c in rows[0]]
            content.append("</tr></thead><tbody>")
            for row in rows[1:]:
                content.append("<tr>"+"".join("<td>"+inline(c)+"</td>" for c in row)+"</tr>")
            content.append("</tbody></table></div>");output.append("".join(content));continue
        numbered=re.match(r"^\d+\. (.+)$",line)
        if numbered:
            flush();items=[]
            while i<len(lines):
                item=re.match(r"^\d+\. (.+)$",lines[i])
                if not item:break
                text=item.group(1)
                # Make raw source URLs in the bibliography clickable.
                parts=re.split(r"(https?://\S+)",text)
                rendered="".join(f'<a href="{html.escape(p,quote=True)}">{html.escape(p)}</a>' if p.startswith("http") else inline(p) for p in parts)
                items.append("<li>"+rendered+"</li>");i+=1
            output.append("<ol class=\"references\">"+"".join(items)+"</ol>");continue
        if line.startswith("- "):
            flush();items=[]
            while i<len(lines) and lines[i].startswith("- "):
                items.append("<li>"+inline(lines[i][2:])+"</li>")
                i+=1
            output.append("<ul>"+"".join(items)+"</ul>");continue
        paragraph.append(line);i+=1
    flush()
    return "\n".join(output),toc


def main():
    save_architecture();save_result_figures()
    markdown=(REPORT / "implementation_report.md").read_text(encoding="utf-8")
    body,toc=render_markdown(markdown)
    navigation="".join(f'<a href="#{identifier}">{html.escape(title)}</a>' for identifier,title in toc)
    css="""
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f1f4f7;color:#202832;font:16px/1.7 'Segoe UI',Arial,sans-serif}
nav{position:fixed;inset:0 auto 0 0;width:260px;overflow:auto;padding:28px 20px;background:#152333;color:#e1e9f0}
nav p{margin:0 0 20px;font-size:12px;letter-spacing:2px;font-weight:700}nav a{display:block;color:#d8e4ec;text-decoration:none;font-size:13px;line-height:1.5;padding:7px 0}nav a:hover{color:#8cdbcf}
main{margin:32px 32px 32px 292px;max-width:1080px;background:white;padding:56px 64px 70px;box-shadow:0 2px 18px #1731490c}
.label{font-size:12px;color:#587084;letter-spacing:2px;font-weight:700}h1,h2,h3{color:#000;line-height:1.25;scroll-margin-top:24px}h1{font-size:38px;letter-spacing:-1.1px;margin:15px 0 18px;max-width:800px}h2{font-size:26px;margin:54px 0 20px}h3{font-size:19px;margin:29px 0 12px}
p{margin:0 0 18px}a{color:#245a8c;text-underline-offset:3px}strong{color:#111827}code{font-size:.86em;background:#f2f5f7;padding:2px 4px;overflow-wrap:anywhere;border-radius:3px}pre{background:#f1f5f8;padding:20px;overflow:auto;line-height:1.65;font-size:13px}pre code{background:none;padding:0}
figure{margin:27px 0 14px}figure img{display:block;width:100%;height:auto}.caption{font-size:13px;color:#4f6170;line-height:1.6;margin:0 0 28px}.source{font-size:13px;color:#4f6170;line-height:1.6}
.table-wrap{overflow-x:auto;margin:22px 0 14px}table{width:100%;border-collapse:collapse;font-size:13px;line-height:1.6}th,td{border:1px solid #d9d9d9;padding:11px 12px;text-align:left;vertical-align:middle}th{background:#20394d;color:#fff;font-weight:600}tr:nth-child(even) td{background:#f3f7fa}td code{font-size:12px}th:first-child{min-width:140px}
.references{padding-left:24px;font-size:14px;overflow-wrap:anywhere}.references li{padding:0 0 14px 6px}footer{margin-top:44px;color:#5b6b79;font-size:12px}.print-button{border:1px solid #b9c7d0;border-radius:5px;padding:8px 12px;background:white;color:#20394d;cursor:pointer;font:inherit;font-size:13px;margin-bottom:18px}
@media(min-width:1450px){main{margin-left:calc(260px + (100vw - 260px - 1080px)/2)}}
@media(max-width:1100px){nav{display:none}main{margin:16px;padding:36px;max-width:none}}
@media(max-width:650px){body{font-size:15px}main{margin:0;padding:27px 20px}h1{font-size:30px}h2{font-size:23px}table{font-size:12px}th,td{padding:8px}h3{font-size:18px}}
@media print{@page{size:A4;margin:18mm 17mm}body{background:white;font:10pt/1.5 Arial,sans-serif}nav,.print-button,.label{display:none}main{margin:0!important;padding:0;max-width:none;box-shadow:none}h1{font-size:25pt;margin-top:0}h2{font-size:17pt;margin-top:25pt;break-after:avoid}h3{font-size:12pt;break-after:avoid}p{orphans:3;widows:3;margin-bottom:9pt}table{font-size:8pt;line-height:1.4}thead{display:table-header-group}tr{break-inside:avoid}th,td{padding:6pt}th{background:#e5edf3!important;color:black!important}figure{break-inside:avoid;margin:14pt 0 8pt}figure img{max-height:170mm}pre{font-size:8pt;white-space:pre-wrap}a{color:#202832}.table-wrap{overflow:visible}footer{font-size:8pt}}
"""
    document=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="description" content="Architecture, implementation choices, evaluation results, limitations, and future extensions of coordinate-based arm dystonia score estimation."><title>Arm dystonia assessment implementation report</title><style>{css}</style></head><body><nav aria-label="Report contents"><p>IMPLEMENTATION REPORT</p>{navigation}</nav><main><div class="label">PROJECT REPORT · 23 OCTOBER 2026</div><button class="print-button" onclick="window.print()">Print or save as PDF</button>{body}<footer>Prepared from the implemented source and saved evaluation evidence in the project workspace. Report figures are generated from those saved results.</footer></main></body></html>'''
    (REPORT / "implementation_report.html").write_text(document,encoding="utf-8")
    paths=["results/metrics.csv","results/side_metrics.csv","results/fold_metrics.csv","results/experiments.csv",
           "results/oof_predictions.csv","results/tuning.json","results/fold_assignments.json",
           "results/permutation_importance.csv","data/processed/audit.json","data/processed/features.csv",
           "config.yaml","src/load_data.py","src/preprocess.py","src/features.py","src/train.py","src/evaluate.py","src/predict.py","app.py"]
    evidence={p:hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}
    (REPORT / "report_evidence.json").write_text(json.dumps({"report_date":"2026-10-23","sources_sha256":evidence,
             "report_sha256":hashlib.sha256(markdown.encode()).hexdigest()},indent=2),encoding="utf-8")
    print(json.dumps({"html":str(REPORT / "implementation_report.html"),"words":len(markdown.split()),
                      "sections":len(toc),"figures":document.count('<figure>'),"size_bytes":len(document.encode())},indent=2))


if __name__=="__main__":
    main()
