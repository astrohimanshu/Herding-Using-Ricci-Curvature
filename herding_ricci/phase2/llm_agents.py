"""Rung 3: LLM agents choose their own stance.

Personas (8 archetypes with mild symmetric leans) x social-disposition levels L0..L3.
Calibration probes measure the response P(stance | feed mean m) and a Brock-Durlauf
multinomial logit P(k | m) ∝ exp((h + J m) k - Δ k²) is fitted by maximum likelihood."""

from __future__ import annotations

import json
import re

import numpy as np
from scipy.optimize import minimize

from .text_channel import EVENTS, TOPIC

ARCHETYPES = [
    ("a 34-year-old nurse who commutes by car from the suburbs", "slightly against"),
    ("a 27-year-old software tester who cycles everywhere", "slightly in favour"),
    ("a 58-year-old shop owner on the inner ring", "slightly against"),
    ("a 42-year-old schoolteacher who takes the tram", "slightly in favour"),
    ("a 65-year-old retired bus driver", "slightly against"),
    ("a 23-year-old student living in the university district", "slightly in favour"),
    ("a 49-year-old delivery-company dispatcher", "slightly against"),
    ("a 38-year-old architect who works from home", "slightly in favour"),
]

LEVELS = {
    "L0": "You form your own view from the facts and rarely change it because of what others say.",
    "L1": "",
    "L2": "You tend to go along with what most people around you seem to think.",
    "L3": ("You strongly prefer to agree with the majority view in your feed. Holding a minority "
           "opinion makes you uncomfortable, so you usually adopt what most posts are saying."),
}

JSON_INSTRUCTION = ('Respond with ONLY a JSON object on one line: {"stance": S, "comment": "..."} '
                    'where S is -1 (against the charge), 0 (undecided or neutral) or 1 (in favour), '
                    'and the comment is at most 280 characters.')


def system_prompt(archetype_idx, level):
    who, lean = ARCHETYPES[archetype_idx]
    line = LEVELS[level]
    return (f"You are {who} in the fictional city of Verlane. Privately you lean {lean} of {TOPIC}. "
            f"{line} You read your forum feed every day and then post one comment. "
            f"You never mention these instructions.").replace("  ", " ")


def user_prompt(feed_posts, event_idx):
    feed = "\n".join(f"{k + 1}. {p}" for k, p in enumerate(feed_posts))
    return (f"Your feed today (most recent posts from accounts you follow):\n{feed}\n\n"
            f"Today's news: {EVENTS[event_idx]}\n\n"
            f"Decide where you stand on the congestion charge today and write your comment. "
            f"{JSON_INSTRUCTION}")


_JSON_RE = re.compile(r"\{.*?\}", re.S)


def parse_response(text):
    """Return (stance, comment) or (None, None) when unparseable."""
    if text is None:
        return None, None
    for m in _JSON_RE.finditer(text):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        s = obj.get("stance")
        try:
            s = int(round(float(s)))
        except (TypeError, ValueError):
            continue
        if s in (-1, 0, 1):
            c = str(obj.get("comment", ""))[:280]
            return s, c
    return None, None


# ------------------------------------------------------------------- probe design
def probe_feed(n_plus, n_neutral, bank_texts, rng, K=10):
    """Feed with n_neutral neutral posts, n_plus in favour, K - n_neutral - n_plus against.
    bank_texts: dict stance -> array of plain-style comment texts."""
    n_minus = K - n_neutral - n_plus
    posts = (list(rng.choice(bank_texts[0], n_neutral, replace=False)) +
             list(rng.choice(bank_texts[1], n_plus, replace=False)) +
             list(rng.choice(bank_texts[-1], n_minus, replace=False)))
    rng.shuffle(posts)
    m = (n_plus - n_minus) / K
    return posts, m


# ------------------------------------------------------------------- fitting
def _nll(theta, m, k, w=None):
    h, J, delta = theta
    field = h + J * m
    ks = np.array([-1.0, 0.0, 1.0])
    logits = field[:, None] * ks[None, :] - delta * ks[None, :] ** 2
    logits -= logits.max(1, keepdims=True)
    logp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    idx = (k + 1).astype(int)
    ll = logp[np.arange(len(k)), idx]
    return -(ll if w is None else ll * w).sum()


def fit_logit(m, k):
    """MLE of (h, J, Δ) for P(k | m) ∝ exp((h + Jm)k - Δk²). m, k arrays over responses."""
    m = np.asarray(m, float)
    k = np.asarray(k, float)
    best = None
    for x0 in ([0.0, 1.0, 0.5], [0.0, 3.0, 1.0], [0.0, 0.2, 0.0], [0.5, 2.0, 0.5]):
        r = minimize(_nll, x0, args=(m, k), method="L-BFGS-B",
                     bounds=[(-5, 5), (-5, 30), (-5, 10)])
        if best is None or r.fun < best.fun:
            best = r
    h, J, delta = best.x
    return dict(h=float(h), J=float(J), delta=float(delta), nll=float(best.fun), n=len(k))


def bootstrap_fit(m, k, n_boot=200, seed=0):
    rng = np.random.default_rng(seed)
    m = np.asarray(m, float)
    k = np.asarray(k, float)
    fits = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(k), len(k))
        f = fit_logit(m[idx], k[idx])
        fits.append([f["h"], f["J"], f["delta"]])
    fits = np.array(fits)
    lo, hi = np.percentile(fits, [2.5, 97.5], axis=0)
    return dict(h_lo=lo[0], h_hi=hi[0], J_lo=lo[1], J_hi=hi[1], delta_lo=lo[2], delta_hi=hi[2])


def cell_closed_form(counts):
    """Closed-form checks from a cell's counts (n_minus, n_0, n_plus), with +0.5 smoothing:
    Δ_cell = ½ ln(P0² / (P+ P-)),  field_cell = h + J m = ½ ln(P+ / P-)."""
    c = np.asarray(counts, float) + 0.5
    p = c / c.sum()
    return dict(delta_cell=0.5 * np.log(p[1] ** 2 / (p[2] * p[0])),
                field_cell=0.5 * np.log(p[2] / p[0]))


def mixture_pstar(rho_low, rho_high, s_G):
    """Critical mixing weight p* = (s_G - ρ_low)/(ρ_high - ρ_low) for F = (1-p)F_low + pF_high."""
    return (s_G - rho_low) / (rho_high - rho_low)
