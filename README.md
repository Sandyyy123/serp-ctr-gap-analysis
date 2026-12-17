> **Proprietary - All Rights Reserved.** Licensed to Sandeep Grover. No reuse, copying, modification, or distribution without prior written permission. See LICENSE.

# SERP CTR Gap Analysis

Statistical analysis of Google Search Console data that answers three questions:

1. **What CTR should each ranking position get in this niche?** A binomial model of clicks out of
   impressions on log(position), fitted on the site's own queries, gives the niche's expected-CTR curve.
2. **Which queries have a real CTR gap?** For every query the observed CTR is compared with
   10,000 Monte Carlo months of clicks drawn at its expected CTR. Two-sided Monte Carlo p-values are
   corrected for testing hundreds of queries (Benjamini-Hochberg false-discovery rate), and each query is
   labelled exceptional, within expected range, or underperforming.
3. **Which header types and language features move CTR at the same position?** A multivariable binomial
   model (quasi-binomial standard errors) of clicks on position, header type (informative,
   action-oriented, quick-reference) and coded title/meta-description features: call-to-action verb,
   second-person pronouns, audience/context phrase, question form, numbers, snippet truncation.

It also estimates the monthly clicks recoverable if underperforming snippets reached their expected CTR
with no ranking change, and gives the equivalent SPSS syntax (GENLIN events/trials model, CROSSTABS with
Monte Carlo exact p-values).

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m serp_ctr --out ctr_gap_report.html --csv ctr_gap_scored.csv   # simulated demo data
python -m serp_ctr --input my_gsc_coded.csv --niche "my niche"          # your own export
pytest -q
```

## Input columns (one row per query/page for the period)

`query, position, impressions, clicks, header_type, snippet_cta, second_person, prep_phrase, question,
has_number, snippet_len` (header_type is one of `Informative`, `Action-oriented`, `Quick-reference`;
feature columns are 0/1). The demo data in `serp_ctr/simulate.py` is simulated, with known effects, so the
model's recovery of those effects can be checked in the tests.

## Layout

| Path | Purpose |
|---|---|
| `serp_ctr/simulate.py` | simulated Search Console export with coded headers/snippets; input validation |
| `serp_ctr/analysis.py` | expected-CTR curve, Monte Carlo gap test + FDR, feature model, header test, recoverable clicks |
| `serp_ctr/report.py` | self-contained HTML report and SPSS syntax |
| `serp_ctr/__main__.py` | command-line entry point |
| `tests/test_pipeline.py` | determinism, input checks, Monte Carlo flagging, effect recovery, report, CLI |
