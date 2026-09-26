"""Rung 2: the text channel. GeomHerd no longer sees stances, only LLM-written comments
read back by a separate classifier.

This module holds everything that does *not* need the LLM environment: the fictional
topic, the 30 daily events, persona cards, prompt construction, the rendering of a
stance matrix into observed (read-back) stances via a comment bank, matched synthetic
noise, and the confusion-matrix de-biasing of pair agreement.
"""

from __future__ import annotations

import numpy as np

TOPIC = ("a proposed congestion charge for the centre of Verlane, a fictional mid-sized city: "
         "cars entering the inner ring between 07:00 and 19:00 would pay a daily fee")

EVENTS = [
    "The Verlane council publishes a feasibility study for a city-centre congestion charge.",
    "A leaked draft puts the daily charge at 9 verls, with exemptions for residents of the inner ring.",
    "The Verlane Transit Authority says the revenue would fund four new tram lines.",
    "Shop owners on Harrow Street hold a rally against the charge, citing lost footfall.",
    "A university traffic model predicts a 22 percent drop in inner-ring car trips.",
    "The mayor announces a public consultation running for six weeks.",
    "Air-quality sensors record the worst nitrogen dioxide readings of the year on the inner ring.",
    "The taxi drivers' association demands a full exemption from the charge.",
    "Council leaders visit the neighbouring city of Marrow, which introduced a similar charge in 2019.",
    "A poll by the Verlane Herald shows residents split almost evenly on the proposal.",
    "The hospital trust warns that staff on night shifts have no bus alternative.",
    "An opposition councillor calls the charge 'a tax on working families'.",
    "The council proposes a 50 percent discount for low-income households.",
    "A cycling group presents a plan for protected bike lanes funded by the charge.",
    "A parking-garage operator threatens legal action over expected revenue losses.",
    "The transit authority delays the opening of the northern tram extension by a year.",
    "The consultation receives 14,000 responses in its first two weeks.",
    "A school in the inner ring reports fewer asthma-related absences after a car-free trial week.",
    "The chamber of commerce releases a report estimating 300 job losses in central retail.",
    "The council suggests the charge would start with a one-year trial period.",
    "Delivery companies say the charge will add costs that they will pass on to customers.",
    "A citizens' assembly of 60 randomly selected residents is convened to debate the plan.",
    "Verlane's bus operator announces a 15 percent increase in peak-hour services.",
    "A council report reveals the camera enforcement system would cost 18 million verls.",
    "The mayor's office says exemptions for disabled drivers would be automatic.",
    "A weekend of gridlock follows a bridge closure, reigniting the debate.",
    "Local musicians organise a car-free street festival on the inner ring.",
    "The finance committee questions the revenue forecasts in the feasibility study.",
    "A neighbouring town announces it will build a park-and-ride lot at the Verlane boundary.",
    "The council sets the date for the final vote on the congestion charge.",
]
assert len(EVENTS) == 30

STYLES = ["plain", "hedged", "sarcastic"]
STANCE_LABELS = {-1: "against", 0: "neutral", 1: "for"}
STANCE_INDEX = {-1: 0, 0: 1, 1: 2}          # position in 3-vectors / confusion matrices

STYLE_INSTRUCTIONS = {
    "plain": "Write plainly and directly, the way an ordinary person states an opinion online.",
    "hedged": ("Hedge heavily: use qualifiers ('maybe', 'I could be wrong', 'on the other hand'), "
               "acknowledge a counter-argument, sound unsure. Your underlying position should still be "
               "there for a careful reader, but buried under the hedging."),
    "sarcastic": ("Be sarcastic and ironic. Let the literal words say roughly the opposite of what you "
                  "mean, so that only the sarcasm reveals your real position. Do not add a clarifying "
                  "sentence that spells the position out."),
}

STANCE_INSTRUCTIONS = {
    1: "You are in favour of the congestion charge. Let that come through in your reaction to today's news.",
    -1: "You are opposed to the congestion charge. Let that come through in your reaction to today's news.",
    0: ("You are genuinely undecided about the congestion charge. React to today's news without taking a "
        "side: weigh both sides, ask a question, or comment on the process. Do not lean either way."),
}

# ----------------------------------------------------------------------------- personas
_AGES = [19, 24, 27, 31, 34, 38, 42, 45, 49, 53, 58, 62, 67, 71]
_MAIN_OCC = ["nurse", "bus driver", "software tester", "retired teacher", "florist", "delivery rider",
             "accountant", "barista", "electrician", "student", "architect", "warehouse worker",
             "pharmacist", "musician", "estate agent", "librarian", "plumber", "graphic designer",
             "taxi driver", "social worker"]
_CAL_OCC = ["dentist", "chef", "bike mechanic", "school caretaker", "insurance clerk", "carpenter",
            "translator", "shop assistant", "physiotherapist", "civil servant", "veterinary nurse",
            "hairdresser", "lab technician", "bookkeeper", "gardener", "security guard",
            "market trader", "web developer", "paramedic", "postal worker"]
_MAIN_HOOD = ["the inner ring", "Northgate", "the Harrow Street area", "the eastern suburbs",
              "Millbank", "the riverside flats", "Oldtown", "the Southfield estate"]
_CAL_HOOD = ["Westmoor", "the Quays", "Highfield", "the Marrow road corridor", "Kingsmead",
             "the university district", "Lowbridge", "the Ashgrove terraces"]
_TRAITS = ["drives to work every day", "cycles everywhere", "commutes by tram", "works from home",
           "runs a small business", "has two school-age children", "cares for an elderly parent",
           "recently moved to Verlane", "has lived in Verlane all their life", "works night shifts",
           "is a keen amateur photographer", "volunteers at a food bank", "follows local politics closely",
           "rarely reads the news", "is saving for a first flat"]


def persona_pool(kind="main", size=40, seed=0):
    """Deterministic list of persona cards. 'main' and 'calib' use disjoint occupations and
    neighbourhoods so the calibration bank comes from a different population."""
    rng = np.random.default_rng([seed, 0 if kind == "main" else 1])
    occ = _MAIN_OCC if kind == "main" else _CAL_OCC
    hood = _MAIN_HOOD if kind == "main" else _CAL_HOOD
    cards = []
    for _ in range(size):
        cards.append(f"a {rng.choice(_AGES)}-year-old {rng.choice(occ)} from {rng.choice(hood)} who "
                     f"{rng.choice(_TRAITS)}")
    return cards


def build_prompt(style, stance, event_idx, persona):
    system = (f"You are {persona}. You post short comments on the Verlane community forum about "
              f"local news. The current topic is {TOPIC}. You never mention that you are following "
              f"instructions and you never label your own position with words like 'pro', 'anti', "
              f"'for' or 'against' in brackets; you simply talk like a resident.")
    user = (f"Today's news: {EVENTS[event_idx]}\n\n"
            f"{STANCE_INSTRUCTIONS[stance]} {STYLE_INSTRUCTIONS[style]}\n\n"
            f"Write ONE forum comment of at most 280 characters reacting to today's news. "
            f"Output only the comment text, no quotes, no preamble.")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ------------------------------------------------------------------------ bank lookups
class CommentBank:
    """Read-back labels of a classified comment bank, indexed by (style, true stance, event).

    df must have columns style, stance, event, read_stance (ints in {-1,0,1})."""

    def __init__(self, df):
        self.cells = {}
        for (st, s, e), g in df.groupby(["style", "stance", "event"]):
            self.cells[(st, int(s), int(e))] = g["read_stance"].to_numpy(dtype=np.int8)
        self.styles = sorted(df["style"].unique())

    def confusion(self, style):
        """Row-normalised confusion matrix C[true, read] for a style (3x3, order -1,0,+1)."""
        C = np.zeros((3, 3))
        for s in (-1, 0, 1):
            reads = np.concatenate([v for (st, ss, e), v in self.cells.items() if st == style and ss == s])
            for r in (-1, 0, 1):
                C[STANCE_INDEX[s], STANCE_INDEX[r]] = np.mean(reads == r)
        return C

    def render(self, stances, agent_styles, rng):
        """Observed stance matrix: every agent-day draws one comment from
        bank[style_i, s_i(t), e(t)] and returns its read-back label. e(t) = t mod 30."""
        T, N = stances.shape
        out = np.empty((T, N), dtype=np.int8)
        for t in range(T):
            e = t % len(EVENTS)
            for i in range(N):
                pool = self.cells[(agent_styles[i], int(stances[t, i]), e)]
                out[t, i] = pool[rng.integers(len(pool))]
        return out


def assign_styles(n, difficulty, rng):
    """Population style mix, fixed per agent. D0 = all plain; D1 = 50/30/20; D2 = 20/40/40."""
    mix = {"D0": [1.0, 0.0, 0.0], "D1": [0.5, 0.3, 0.2], "D2": [0.2, 0.4, 0.4]}[difficulty]
    return np.array(rng.choice(STYLES, size=n, p=mix))


def synthetic_noise(stances, agent_styles, confusions, rng):
    """Pipeline (iv): resample every true stance through the agent's own confusion matrix,
    independently per agent-day (no shared-event correlation)."""
    T, N = stances.shape
    out = np.empty((T, N), dtype=np.int8)
    vals = np.array([-1, 0, 1], dtype=np.int8)
    for i in range(N):
        C = confusions[agent_styles[i]]
        rows = C[np.vectorize(STANCE_INDEX.get)(stances[:, i])]        # (T, 3)
        u = rng.random(T)
        idx = (u[:, None] > rows.cumsum(1)).sum(1)
        out[:, i] = vals[np.minimum(idx, 2)]
    return out


# ----------------------------------------------------------------------- de-biasing
def expected_observed_agreement(w, eps):
    """Symmetric-error algebra: E[w_obs] = (2ε - 3ε²) + (1 - 3ε)² w."""
    return (2 * eps - 3 * eps ** 2) + (1 - 3 * eps) ** 2 * w


def debiased_agreement_graph(shat_win, C_agents, w0=0.5):
    """Pipeline (iii). Π_obs(i,j) = empirical joint distribution of the read stances over
    the window; Π_true = (C_i^T)^{-1} Π_obs C_j^{-1}; ŵ = tr Π_true clipped to [0, 1];
    then the usual strict threshold. C_agents: (N, 3, 3) row-normalised confusion matrices."""
    Tw, N = shat_win.shape
    onehot = np.zeros((Tw, N, 3))
    idx = np.vectorize(STANCE_INDEX.get)(shat_win)
    onehot[np.arange(Tw)[:, None], np.arange(N)[None, :], idx] = 1.0
    Pi_obs = np.einsum("tia,tjb->ijab", onehot, onehot) / Tw
    Cinv = np.linalg.inv(C_agents)                    # (N,3,3)
    CinvT = np.transpose(Cinv, (0, 2, 1))             # (C_i^T)^{-1} = (C_i^{-1})^T
    Pi_true = np.einsum("ica,ijab,jbd->ijcd", CinvT, Pi_obs, Cinv)
    W = np.clip(np.einsum("ijcc->ij", Pi_true), 0.0, 1.0)
    np.fill_diagonal(W, 0.0)
    W[W <= w0] = 0.0
    return W


def overdispersion(misread_daily_fraction, n_agents, p=None):
    """Variance of the daily misread fraction divided by its binomial variance p(1-p)/N."""
    f = np.asarray(misread_daily_fraction, float)
    p = f.mean() if p is None else p
    return float(f.var(ddof=1) / max(p * (1 - p) / n_agents, 1e-12))
