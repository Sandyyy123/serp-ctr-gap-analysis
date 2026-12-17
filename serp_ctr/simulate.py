"""Simulated Search Console export for one blog niche (illustrative data only).

Each row is one query/page pair for a month: average position, impressions,
clicks, plus the header type and the language features of its title and
meta description (snippet). The data-generating CTR model is known, so the
analysis can be checked against it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HEADER_TYPES = ("Informative", "Action-oriented", "Quick-reference")

# True effects on the log-odds of a click (used only to generate data).
TRUE_EFFECTS = {
    "intercept": -0.944,        # CTR about 28% at position 1
    "log_position": -1.021,     # CTR about 7% at position 5
    "Action-oriented": 0.25,
    "Quick-reference": 0.15,
    "snippet_cta": 0.20,
    "second_person": 0.10,
    "prep_phrase": 0.12,
    "question": 0.0,
    "has_number": 0.15,
    "truncated": -0.30,
}

TOPICS = [
    "resistance band workout", "home workout plan", "protein intake",
    "beginner running schedule", "kettlebell routine", "stretching routine",
    "rest day", "HIIT session", "walking pace", "posture exercises",
    "core workout", "recovery sleep", "mobility drills", "pull-up progression",
    "warm-up routine", "squat form",
]
MODIFIERS = ["", "at home", "for women", "over 40", "without equipment",
             "for beginners", "15 minutes", "plan pdf", "vs gym", "benefits",
             "mistakes", "schedule", "guide", "tips", "example", "weekly",
             "for men", "advanced", "printable", "app", "at 50", "video", "routine"]
PREP_PHRASES = ["for beginners", "for busy parents", "in 20 minutes", "at home"]
CTA_VERBS = ["Learn how to", "Find out how to", "See how to", "Discover how to"]

REQUIRED_COLUMNS = [
    "query", "position", "impressions", "clicks", "header_type", "snippet_cta",
    "second_person", "prep_phrase", "question", "has_number", "snippet_len",
]


def _title(rng, topic, htype, second, prep, question, number):
    obj = f"your {topic}" if second else f"a {topic}"
    k = int(rng.integers(5, 13))
    if htype == "Informative":
        core = f"What is a good {topic}?" if question else f"{topic.capitalize()}: a complete guide"
        if number:
            core = core.rstrip("?") + (" (7 steps)?" if question else " in 7 steps")
    elif htype == "Action-oriented":
        verb = str(rng.choice(["build", "choose", "plan", "improve"]))
        if number:
            core = f"{k} ways to {verb} {obj}"
        elif question:
            core = f"How can you {verb} your {topic}?" if second else f"How do I {verb} a {topic}?"
        else:
            core = f"{verb.capitalize()} {obj}"
    else:
        core = f"{topic.capitalize()}: {k} key facts at a glance" if number else f"{topic.capitalize()} cheat sheet"
    if prep:
        q = core.endswith("?")
        core = core.rstrip("?") + f" {rng.choice(PREP_PHRASES)}" + ("?" if q else "")
    return core


def _snippet(rng, topic, cta, second, length):
    lead = f"{rng.choice(CTA_VERBS)} improve {'your' if second else 'a'} {topic} with clear steps."
    if not cta:
        lead = (f"This article covers the {topic}, what it involves and what you should know."
                if second else f"This article covers the {topic}, what it involves and common questions.")
    filler = (" Evidence-based advice, simple examples and a printable summary,"
              " plus notes on safety, progress tracking and when to change the routine.")
    text = (lead + filler * 3)[: int(length)].rstrip()
    return text


def simulate(n_queries: int = 360, seed: int = 20261218) -> pd.DataFrame:
    """Return a simulated month of Search Console rows with coded features."""
    rng = np.random.default_rng(seed)
    n = n_queries
    position = np.round(rng.uniform(1.0, 11.0, n), 1)
    impressions = np.round(np.exp(rng.normal(6.6 - 0.08 * position, 0.9))).astype(int) + 50
    htype = rng.choice(HEADER_TYPES, size=n, p=[0.45, 0.30, 0.25])
    is_action = htype == "Action-oriented"
    is_quick = htype == "Quick-reference"
    second = rng.random(n) < 0.5
    prep = rng.random(n) < 0.4
    question = rng.random(n) < np.where(is_quick, 0.05, 0.25)
    number = rng.random(n) < np.where(is_quick, 0.7, 0.25)
    cta = rng.random(n) < np.where(is_action, 0.7, 0.3)
    length = np.clip(np.round(rng.normal(140, 30, n)), 60, 260).astype(int)
    truncated = length > 155

    e = TRUE_EFFECTS
    logit = (e["intercept"] + e["log_position"] * np.log(position)
             + e["Action-oriented"] * is_action + e["Quick-reference"] * is_quick
             + e["snippet_cta"] * cta + e["second_person"] * second
             + e["prep_phrase"] * prep + e["question"] * question
             + e["has_number"] * number + e["truncated"] * truncated
             + rng.normal(0, 0.35, n))  # page-level variation not explained by features
    p = 1 / (1 + np.exp(-logit))
    clicks = rng.binomial(impressions, p)

    rows = []
    for i in range(n):
        topic = TOPICS[i % len(TOPICS)]
        mod = MODIFIERS[(i // len(TOPICS)) % len(MODIFIERS)]
        query = f"{topic} {mod}".strip() + ("" if i < len(TOPICS) * len(MODIFIERS) else f" {i}")
        rows.append({
            "query": query,
            "position": float(position[i]),
            "impressions": int(impressions[i]),
            "clicks": int(clicks[i]),
            "header_type": str(htype[i]),
            "title": _title(rng, topic, htype[i], second[i], prep[i], question[i], number[i]),
            "snippet": _snippet(rng, topic, cta[i], second[i], length[i]),
            "snippet_cta": int(cta[i]),
            "second_person": int(second[i]),
            "prep_phrase": int(prep[i]),
            "question": int(question[i]),
            "has_number": int(number[i]),
            "snippet_len": int(length[i]),
        })
    return pd.DataFrame(rows)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Check a real or simulated export has the columns and ranges the analysis needs."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if (df["clicks"] > df["impressions"]).any():
        raise ValueError("clicks exceed impressions in at least one row")
    if (df["impressions"] <= 0).any() or (df["position"] < 1).any():
        raise ValueError("impressions must be > 0 and position >= 1")
    bad = set(df["header_type"]) - set(HEADER_TYPES)
    if bad:
        raise ValueError(f"unknown header_type values: {sorted(bad)}")
    out = df.copy()
    out["truncated"] = (out["snippet_len"] > 155).astype(int)
    return out
