"""Render the CTR gap results as a self-contained dark-theme HTML report.

Every number in the page is formatted from the analysis results passed in.
"""
from __future__ import annotations

import html

import numpy as np
import pandas as pd

from .analysis import GAP_CLASSES

CSS = """
:root{--bg:#0a0a0f;--surface:#12121a;--surface2:#1a1a26;--accent:#6c5ce7;--text:#e8e8f0;--muted:#9a9ab0;
--green:#00b894;--orange:#fdcb6e;--red:#ff7675;--teal:#00cec9;--border:#2a2a3a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.6 'Segoe UI',system-ui,sans-serif}
.note{background:#e17055;color:#1a0d08;text-align:center;font-weight:600;padding:8px 12px;font-size:13px}
.hero{background:linear-gradient(135deg,#0f1b3d 0%,#1a1040 55%,#0a0a0f 100%);padding:56px 7vw 40px}
.hero h1{font-size:38px;margin:0 0 10px;line-height:1.2}.hero h1 span{color:var(--accent)}
.hero p{color:var(--muted);max-width:820px;margin:0 0 28px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px;max-width:1100px}
.stat{background:rgba(255,255,255,.04);border:1px solid var(--border);border-radius:12px;padding:16px}
.stat b{display:block;font-size:28px;color:#fff}.stat small{color:var(--muted)}
.meta{display:flex;flex-wrap:wrap;gap:10px 28px;background:var(--surface);border-bottom:1px solid var(--border);padding:14px 7vw;font-size:13px;color:var(--muted)}
.meta b{color:var(--text)}
main{padding:10px 7vw 40px;max-width:1240px}
section{margin:36px 0}
h2{display:flex;align-items:center;gap:12px;font-size:22px;margin:0 0 6px}
.num{width:36px;height:36px;border-radius:8px;background:var(--accent);color:#fff;display:inline-flex;align-items:center;justify-content:center;font-size:16px;flex:none}
.lead{color:var(--muted);margin:0 0 16px;max-width:900px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:18px 20px;margin:12px 0}
table{width:100%;border-collapse:collapse;font-size:13.5px}th,td{padding:8px 10px;border-bottom:1px solid var(--border);text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.04em}
td.r,th.r{text-align:right;white-space:nowrap}
.pos{color:var(--green)}.neg{color:var(--red)}.mut{color:var(--muted)}
.barrow{display:grid;grid-template-columns:90px 1fr 150px;gap:12px;align-items:center;margin:6px 0;font-size:13px}
.track{position:relative;height:18px;background:var(--surface2);border-radius:4px}
.fill{position:absolute;left:0;top:0;bottom:0;background:var(--accent);border-radius:4px}
.tick{position:absolute;top:-3px;bottom:-3px;width:3px;background:var(--orange);border-radius:2px}
.legend{font-size:12px;color:var(--muted);margin-top:8px}.legend i{display:inline-block;width:12px;height:12px;border-radius:2px;margin:0 6px -1px 14px}
.flow{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:8px 0 4px}
.node{background:var(--surface2);border:1px solid var(--border);border-radius:10px;padding:8px 12px;font-size:13px}
.node::before{content:"";display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:8px;background:var(--green)}
.node.m::before{background:var(--orange)}.node.o::before{background:var(--teal)}.arrow{color:var(--muted)}
.forest{display:grid;grid-template-columns:minmax(220px,330px) 1fr 220px;gap:12px;align-items:center;margin:7px 0;font-size:13px}
.ftrack{position:relative;height:20px;background:var(--surface2);border-radius:4px}
.fline{position:absolute;top:9px;height:2px;background:var(--muted)}.fdot{position:absolute;top:4px;width:12px;height:12px;border-radius:50%;margin-left:-6px;background:var(--muted)}
.fone{position:absolute;top:0;bottom:0;width:1px;background:var(--muted)}
.sig .fline,.sig .fdot{background:var(--green)}.signeg .fline,.signeg .fdot{background:var(--red)}
.grid3{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px}
.rec{background:var(--surface);border:1px solid var(--border);border-left:4px solid var(--green);border-radius:10px;padding:14px 16px}
.rec.o{border-left-color:var(--orange)}.rec.r{border-left-color:var(--red)}.rec h4{margin:0 0 6px;font-size:15px}.rec p{margin:0;color:var(--muted);font-size:13.5px}
pre{background:#07070c;border:1px solid var(--border);border-radius:10px;padding:14px 16px;overflow-x:auto;font-size:12.5px;line-height:1.5;color:#cfd3ff}
.check{list-style:none;padding:0;margin:0}.check li{padding:7px 0;border-bottom:1px solid var(--border)}
.check li::before{content:"\\2713";color:var(--green);font-weight:700;margin-right:10px}
.badge{font-size:11px;background:var(--surface2);border:1px solid var(--border);border-radius:20px;padding:1px 9px;margin-left:8px;color:var(--muted)}
.snip{color:var(--muted);font-size:12px}
footer{border-top:1px solid var(--border);padding:24px 7vw;color:var(--muted);font-size:13px}
footer b{color:var(--text)}
"""


def _pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def _fmt_int(x):
    return f"{int(round(x)):,}"


def _p(p):
    return "&lt;0.001" if p < 0.001 else f"{p:.3f}"


def _esc(s):
    return html.escape(str(s))


def _curve_bars(ct: pd.DataFrame) -> str:
    top = max(ct["expected_ctr"].max(), np.nanmax(ct["observed_ctr"])) * 1.08
    rows = []
    for r in ct.itertuples():
        w = r.expected_ctr / top * 100
        tick = "" if np.isnan(r.observed_ctr) else f'<div class="tick" style="left:{r.observed_ctr / top * 100:.2f}%"></div>'
        obs = "n/a" if np.isnan(r.observed_ctr) else _pct(r.observed_ctr)
        rows.append(f'<div class="barrow"><span>Position {r.position}</span><div class="track">'
                    f'<div class="fill" style="width:{w:.2f}%"></div>{tick}</div>'
                    f'<span>{_pct(r.expected_ctr)} expected <span class="mut">/ {obs} seen</span></span></div>')
    return "\n".join(rows) + ('<div class="legend"><i style="background:var(--accent)"></i>Expected CTR (model)'
                              '<i style="background:var(--orange)"></i>Observed CTR, all queries in that position band</div>')


def _gap_table(rows: pd.DataFrame) -> str:
    out = ["<table><tr><th>Query</th><th>Title / snippet (start)</th><th class=r>Pos.</th><th class=r>Impr.</th>"
           "<th class=r>Seen CTR</th><th class=r>Expected</th><th class=r>Gap</th><th class=r>No-gap range (95%)</th><th class=r>q</th></tr>"]
    for r in rows.itertuples():
        cls = "pos" if r.gap_pp > 0 else "neg"
        out.append(
            f"<tr><td>{_esc(r.query)}<br><span class=snip>{_esc(r.header_type)}</span></td>"
            f"<td>{_esc(r.title)}<br><span class=snip>{_esc(r.snippet[:90])}...</span></td>"
            f"<td class=r>{r.position:.1f}</td><td class=r>{_fmt_int(r.impressions)}</td>"
            f"<td class=r>{_pct(r.observed_ctr)}</td><td class=r>{_pct(r.expected_ctr)}</td>"
            f"<td class='r {cls}'>{r.gap_pp:+.1f} pts</td>"
            f"<td class=r>{_pct(r.null_lo)} to {_pct(r.null_hi)}</td><td class=r>{_p(r.q)}</td></tr>")
    out.append("</table>")
    return "\n".join(out)


def _forest(ort: pd.DataFrame) -> str:
    feats = ort[ort["label"] != "Log of average position"]
    lo_lim, hi_lim = 0.6, 1.6

    def x(v):
        return (np.clip(v, lo_lim, hi_lim) - lo_lim) / (hi_lim - lo_lim) * 100

    rows = []
    for r in feats.itertuples():
        sig = r.ci_low > 1 or r.ci_high < 1
        cls = "" if not sig else ("sig" if r.odds_ratio > 1 else "signeg")
        rows.append(
            f'<div class="forest {cls}"><span>{_esc(r.label)}</span><div class="ftrack">'
            f'<div class="fone" style="left:{x(1.0):.2f}%"></div>'
            f'<div class="fline" style="left:{x(r.ci_low):.2f}%;width:{x(r.ci_high) - x(r.ci_low):.2f}%"></div>'
            f'<div class="fdot" style="left:{x(r.odds_ratio):.2f}%"></div></div>'
            f'<span>OR {r.odds_ratio:.2f} ({r.ci_low:.2f} to {r.ci_high:.2f}), p {_p(r.p)}</span></div>')
    return "\n".join(rows) + (f'<div class="legend">Scale {lo_lim} to {hi_lim}; grey line = no effect (OR 1.0). '
                              '<i style="background:var(--green)"></i>raises CTR <i style="background:var(--red)"></i>'
                              'lowers CTR <i style="background:var(--muted)"></i>not distinguishable from no effect</div>')


def _rec_cards(ort: pd.DataFrame, rec: dict) -> str:
    feats = ort[ort["label"] != "Log of average position"].copy()
    feats["pct_change"] = (feats["odds_ratio"] - 1) * 100
    up = feats[feats["ci_low"] > 1].sort_values("odds_ratio", ascending=False)
    down = feats[feats["ci_high"] < 1]
    null = feats[(feats["ci_low"] <= 1) & (feats["ci_high"] >= 1)]
    cards = []
    for r in up.itertuples():
        cards.append(f'<div class="rec"><h4>Use more: {_esc(r.label)}</h4><p>About {r.pct_change:.0f}% higher odds of a click '
                     f'at the same position (95% CI {(r.ci_low - 1) * 100:.0f}% to {(r.ci_high - 1) * 100:.0f}%).</p></div>')
    for r in down.itertuples():
        cards.append(f'<div class="rec r"><h4>Fix: {_esc(r.label)}</h4><p>About {abs(r.pct_change):.0f}% lower odds of a click '
                     f'at the same position (95% CI {abs((r.ci_high - 1) * 100):.0f}% to {abs((r.ci_low - 1) * 100):.0f}% lower).</p></div>')
    if len(null):
        names = ", ".join(_esc(n.lower()) for n in null["label"])
        cards.append(f'<div class="rec o"><h4>No clear effect in this data</h4><p>{names}. Do not rewrite pages for these '
                     'alone; test them in a controlled snippet change first.</p></div>')
    cards.append(f'<div class="rec o"><h4>Start with the {rec["n_queries"]} underperforming queries</h4><p>Rewrite their titles '
                 'and meta descriptions first; they carry the recoverable clicks in section 05.</p></div>')
    return '<div class="grid3">' + "\n".join(cards) + "</div>"


SPSS_SYNTAX = """* 1. Expected-CTR curve for the niche: clicks out of impressions on log position.
COMPUTE log_pos = LN(position).
GENLIN clicks OF impressions WITH log_pos
  /MODEL log_pos INTERCEPT=YES DISTRIBUTION=BINOMIAL LINK=LOGIT
  /PRINT MODELINFO FIT SOLUTION
  /SAVE MEANPRED(expected_ctr).
COMPUTE ctr = clicks / impressions.
COMPUTE gap_pp = 100 * (ctr - expected_ctr).
COMPUTE gap_direction = (ctr > expected_ctr).

* 2. Header type by gap direction, Monte Carlo p-value (Exact Tests module).
CROSSTABS /TABLES=header_type BY gap_direction
  /STATISTICS=CHISQ
  /CELLS=COUNT ROW ASRESID
  /METHOD=MC CIN(99) SAMPLES(10000).

* 3. Language-feature model, Informative headers as the reference.
COMPUTE action_hdr = (header_type = 'Action-oriented').
COMPUTE quickref_hdr = (header_type = 'Quick-reference').
GENLIN clicks OF impressions
    WITH log_pos action_hdr quickref_hdr snippet_cta second_person prep_phrase question has_number truncated
  /MODEL log_pos action_hdr quickref_hdr snippet_cta second_person prep_phrase question has_number truncated
    INTERCEPT=YES DISTRIBUTION=BINOMIAL LINK=LOGIT
  /CRITERIA SCALE=PEARSON COVB=MODEL CILEVEL=95
  /PRINT CPS DESCRIPTIVES MODELINFO FIT SUMMARY SOLUTION (EXPONENTIATED).

* 4. The per-query Monte Carlo gap test (10,000 binomial draws per query at its
*    expected CTR) runs in Python, or inside SPSS through its Python integration."""


def render(res: dict, niche: str = "home fitness (example)", n_sim: int = 10000) -> str:
    gaps: pd.DataFrame = res["gaps"]
    ct: pd.DataFrame = res["curve_table"]
    ort: pd.DataFrame = res["or_table"]
    hdr = res["header"]
    rec = res["recover"]
    model = res["model"]

    n_q = len(gaps)
    impr = gaps["impressions"].sum()
    clicks = gaps["clicks"].sum()
    counts = gaps["gap_class"].value_counts().reindex(GAP_CLASSES, fill_value=0)
    pos_or = ort.loc[ort["label"] == "Log of average position", "odds_ratio"].iloc[0]
    ctr5 = ct.loc[ct["position"] == 5, "expected_ctr"].iloc[0]
    ctr1 = ct.loc[ct["position"] == 1, "expected_ctr"].iloc[0]
    ctr10 = ct.loc[ct["position"] == 10, "expected_ctr"].iloc[0]

    best = gaps[gaps["gap_class"] == GAP_CLASSES[0]].sort_values("gap_pp", ascending=False).head(6)
    worst = gaps[gaps["gap_class"] == GAP_CLASSES[2]].sort_values("gap_pp").head(6)

    ht = hdr.table.copy()
    ht_rows = "\n".join(
        f"<tr><td>{_esc(i)}</td><td class=r>{int(r.queries)}</td><td class=r>{_fmt_int(r.impressions)}</td>"
        f"<td class=r>{_pct(r.pooled_ctr)}</td><td class='r {'pos' if r.mean_gap_pp > 0 else 'neg'}'>{r.mean_gap_pp:+.1f} pts</td>"
        f"<td class=r>{r.pct_exceptional:.0f}%</td><td class=r>{r.pct_under:.0f}%</td></tr>"
        for i, r in ht.iterrows())
    best_h = ht["mean_gap_pp"].idxmax()
    worst_h = ht["mean_gap_pp"].idxmin()

    rec_pct = rec["median"] / clicks * 100 if clicks else 0.0

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SERP CTR Gap Analysis - sample report</title><style>{CSS}</style></head><body>
<div class="note">Sample output - illustrative data only (simulated Search Console export, niche: {_esc(niche)})</div>
<div class="hero"><h1>SERP CTR Gap Analysis: <span>which snippets leak clicks</span></h1>
<p>Every ranking position has an expected click-through rate. This report estimates that curve for your own niche,
tests each query's gap against it with Monte Carlo simulation, and uses a multivariable model to show which header
types and language features in titles and meta descriptions move CTR when position is held constant.</p>
<div class="stats">
<div class="stat"><b>{n_q}</b><small>queries analysed ({_fmt_int(impr)} impressions, {_fmt_int(clicks)} clicks)</small></div>
<div class="stat"><b>{_pct(ctr5)}</b><small>expected CTR at position 5 in this niche</small></div>
<div class="stat"><b>{counts[GAP_CLASSES[2]]}</b><small>queries underperforming beyond chance</small></div>
<div class="stat"><b>+{_fmt_int(rec['median'])}</b><small>clicks/month recoverable without any ranking change</small></div>
</div></div>
<div class="meta"><span><b>Tools:</b> Python (statsmodels) mirrored in SPSS GENLIN + CROSSTABS</span>
<span><b>Data in:</b> Search Console export (query, position, impressions, clicks) + coded titles/snippets</span>
<span><b>Deliverable:</b> report, SPSS syntax, scored query list</span><span><b>Analyst:</b> Sandeep Grover, PhD</span></div>
<main>

<section><h2><span class="num">01</span>Expected CTR curve for your niche</h2>
<p class="lead">Published industry CTR curves mix very different markets. Here the curve is fitted on your own queries
(binomial model of clicks out of impressions on log position), so "expected" means expected for your niche.
In this data CTR falls from {_pct(ctr1)} at position 1 to {_pct(ctr5)} at position 5 and {_pct(ctr10)} at position 10.</p>
<div class="card">{_curve_bars(ct)}</div></section>

<section><h2><span class="num">02</span>CTR gap per query, tested with Monte Carlo simulation</h2>
<p class="lead">A low CTR on a query with 80 impressions can be pure chance. For each query the model simulates
{n_sim:,} months of clicks at its expected CTR. If the real CTR falls outside that simulated range often enough, the gap
is real. Because hundreds of queries are tested at once, the false-discovery rate is held at 5% (q-value).</p>
<div class="flow"><span class="node">GSC export</span><span class="arrow">&#8594;</span><span class="node">expected CTR by position</span>
<span class="arrow">&#8594;</span><span class="node">{n_sim:,} simulated months per query</span><span class="arrow">&#8594;</span>
<span class="node m">FDR control (q &lt; 0.05)</span><span class="arrow">&#8594;</span><span class="node o">exceptional / normal / underperforming</span></div>
<div class="grid3" style="margin:14px 0">
<div class="rec"><h4>{counts[GAP_CLASSES[0]]} exceptional</h4><p>CTR above the expected range for their position. Study what these snippets do.</p></div>
<div class="rec o"><h4>{counts[GAP_CLASSES[1]]} within expected range</h4><p>Gap is not distinguishable from normal month-to-month noise.</p></div>
<div class="rec r"><h4>{counts[GAP_CLASSES[2]]} underperforming</h4><p>CTR below the expected range. First candidates for snippet rewrites.</p></div></div>
<div class="card"><h3 style="margin-top:0">Exceptional performers</h3>{_gap_table(best)}</div>
<div class="card"><h3 style="margin-top:0">Largest underperformers</h3>{_gap_table(worst)}</div></section>

<section><h2><span class="num">03</span>Header types: informative vs action-oriented vs quick-reference</h2>
<p class="lead">{_esc(best_h)} headers sit {ht.loc[best_h, 'mean_gap_pp']:+.1f} points above the curve on average and
{_esc(worst_h)} headers {ht.loc[worst_h, 'mean_gap_pp']:+.1f} points. Whether a query beats or misses its expected CTR depends on
header type (chi-square {hdr.chi2:.1f}, Monte Carlo p {_p(hdr.mc_p)} from {hdr.n_perm:,} shuffles). These are raw comparisons;
section 04 separates header type from the other language features.</p>
<div class="card"><table><tr><th>Header type</th><th class=r>Queries</th><th class=r>Impressions</th><th class=r>Pooled CTR</th>
<th class=r>Mean gap</th><th class=r>Exceptional</th><th class=r>Underperforming</th></tr>{ht_rows}</table></div></section>

<section><h2><span class="num">04</span>Which language features move CTR (multivariable model)</h2>
<p class="lead">One binomial model with position, header type and the coded language features of the title and
meta description: call-to-action verb (what the reader should do), second-person pronouns, a phrase naming the audience
or context, question form, numbers and snippet length. Odds ratios above 1 raise CTR at the same position. Each halving
of position number (e.g. 8 to 4) multiplies the odds of a click by {1 / pos_or ** np.log(2):.2f}. Standard errors
allow for {model.scale:.1f}x more page-to-page variation than pure chance would give.</p>
<div class="card">{_forest(ort)}</div></section>

<section><h2><span class="num">05</span>Traffic you can recover without a ranking change</h2>
<p class="lead">If the {rec['n_queries']} underperforming queries reached only their expected CTR at their current position,
the simulation gives about <b>+{_fmt_int(rec['median'])} clicks per month</b> (95% range {_fmt_int(rec['lo'])} to {_fmt_int(rec['hi'])}),
on top of the {_fmt_int(rec['current_clicks'])} they get now. That is {rec_pct:.0f}% of the site's current monthly clicks from snippet work alone.</p></section>

<section><h2><span class="num">06</span>The same analysis in SPSS</h2>
<p class="lead">You get the SPSS syntax with the report, so your team can rerun it on next month's export.</p>
<pre>{_esc(SPSS_SYNTAX)}</pre></section>

<section><h2><span class="num">07</span>What to change first</h2>{_rec_cards(ort, rec)}</section>

<section><h2><span class="num">08</span>Deliverables</h2><div class="card"><ul class="check">
<li>Expected-CTR curve fitted to your niche's Search Console data<span class="badge">report</span></li>
<li>Per-query CTR gap with Monte Carlo range and q-value, sorted list (CSV)<span class="badge">data</span></li>
<li>Coding of every title and meta description: header type and language features<span class="badge">data</span></li>
<li>Multivariable model of language features vs CTR, explained in plain language<span class="badge">report</span></li>
<li>SPSS syntax (GENLIN, CROSSTABS with Monte Carlo) and the .sav file<span class="badge">SPSS</span></li>
<li>Rewrite priorities for the underperforming snippets<span class="badge">action list</span></li>
</ul></div></section>
</main>
<footer><b>Sandeep Grover, PhD</b> &middot; Biostatistician and data scientist, 12+ years of applied statistics in R, Python and SPSS<br>
Feel free to share with your team.</footer></body></html>"""
