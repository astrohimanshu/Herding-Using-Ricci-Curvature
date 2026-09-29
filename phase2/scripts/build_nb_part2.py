"""Build phase2/notebooks/part2_social_stance.ipynb (unexecuted). Execute with nbconvert."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
C = []
md, code = (lambda s: C.append(nbf.v4.new_markdown_cell(s))), (lambda s: C.append(nbf.v4.new_code_cell(s)))

md(r"""# Part 2 — The social-stance crowd: is GeomHerd a general crowd-clumping detector?

**Three questions, no price anywhere.**
1. Is GeomHerd a *general* crowd-clumping detector, or a finance-only trick?
2. Can the alarm rule be fixed? (Hundreds of runs with an exact answer key.)
3. Does curvature beat the classical critical-slowing-down signals — rolling variance and lag-1 autocorrelation of the mean stance?

**The crowd.** Sixty-six people on a follower network hold a stance on a local issue — *for*, *silent* or *against* — and re-decide every day from what the accounts they follow said yesterday. One knob, the feed weight $J$, sets how much the feed pulls them; a cost $\Delta$ makes taking a side expensive. This is the Brock–Durlauf discrete-choice model (Brock & Durlauf 2001), identical to the spin-1 Ising / Blume–Capel model of physics (Blume 1966; Capel 1966). Its tipping point can be computed with pencil and paper and corrected for the actual network by a sweep — so when we slide $J$ up slowly, we know *in advance* the day $t_c$ on which the crowd must tip.

```
 PIPELINE B'  (crowd model and its answer key)
 ┌────────────────┐   ┌──────────────────┐   ┌──────────────────────┐   ┌────────────────────────┐
 │ follower graph │──▶│ stances s_i(t)   │──▶│ t_c from the schedule│   │ tau_obs: 7-day |M|>0.5 │
 │ J(t) ramps up  │   │ for/silent/agnst │   │ (J reaches J_c*)     │   │ (what actually happened│
 └───────┬────────┘   └────────┬─────────┘   └──────────────────────┘   └────────────────────────┘
         │                     │ LLM writes a comment per person-day; a reader guesses the stance
         ▼                     ▼
 PIPELINE A  (GeomHerd, the Part 1 code unchanged)
 ┌────────────────┐   ┌──────────────────┐   ┌──────────────────────┐   ┌────────────────────────┐
 │ stances (true, │──▶│ agreement graph  │──▶│ Ollivier–Ricci       │──▶│ alarm (CUSUM/z-score)  │
 │ or read back)  │   │ 20-day window    │   │ curvature            │   │ calibrated at 10 % FA  │
 └────────────────┘   └──────────────────┘   └──────────────────────┘   └────────────────────────┘
```

**Why the answer key is not circular.** $t_c$ comes from the *parameter schedule* and a sweep at constant $J$ — it never looks at the run being judged. The observed tipping day $\tau_{obs}$ is reported separately. The alarm sees only the stance matrix (or the stances a classifier reads off LLM-written comments); it never sees $J$, $t_c$ or $M$.

**Provenance.** Model, sweeps and detectors are the 2026-09-27 modules (`herding_ricci/phase2/`), re-run fresh by `phase2/scripts/p2_run.py` and evaluated by `p2_eval.py`; the comment bank and the classifier are reused from that run (bank of 8,100 + 2,700 Qwen2.5-7B-Instruct comments; all-mpnet-base-v2 + logistic regression reader). This notebook narrates and loads results.""")

code(r"""import sys, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path.cwd().parent / "scripts"))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from common import Saver, set_style, ROOT, RES, IMG, render_table
import p2_toy, p2_eval, p2_figures as F
from toy_pipeline import matrix_df, edge_table, actions_df
from herding_ricci import pipeline as pl
from herding_ricci.phase2 import social_sim as ss
sys.path.insert(0, str(ROOT / "scripts")); import phase2_rung1_sweep as sweep_mod
set_style(slide=True)
pd.set_option("display.width", 170); pd.set_option("display.max_colwidth", 70)
S = Saver("phase2_part2")
P2 = RES / "part2"
D05, D20, TX = F.load_delta(0.5), F.load_delta(2.0), F.load_text()
text_runs = F.load_text_runs(); bank = F.bank_df(); demo = F.demo_seeds()
print("run stamp", S.stamp, "| seeds per condition:", len(D05["runs"]), len(D20["runs"]), "| text-channel seeds:", len(text_runs), "| bank comments:", len(bank))""")

md(r"""## 1. Pipeline B′ — the crowd model and its answer key

| Step | Input | What happens | Output |
|---|---|---|---|
| B1 | $N=66$, mean degree 10, graph seed 1000 | Erdős–Rényi follower graph, resampled until connected with every person following ≥ 1 | adjacency $A$ |
| B2 | $A$, $h_i$, $J(t)$, $\Delta$ | every day each person draws tomorrow's stance from $P(s_i=k)\propto\exp(h_ik+J\,m_i k-\Delta k^2)$ | stances $s_i(t)$ |
| B3 | stances | mean stance $M(t)=\frac1N\sum_i s_i(t)$ | the crowd's majority |
| B4 | constant-$J$ sweep | susceptibility $\chi$ vs $J$; its peak is the real tipping value $J_c^*$ on this graph | $J_c^*$, $s_G=J_c^*/J_c^{MF}$ |
| B5 | $J_c^*$ | ramp $J(t)=J_c^*(0.6+0.8t/300)$ reaches $J_c^*$ on day $t_c=150$; control $J(t)=J_c^*(0.1+0.8t/300)$ never does | answer key $t_c$ |
| B6 | $M(t)$ | first day the 7-day mean of $|M|$ exceeds 0.5 and stays there 10 days | observed tip $\tau_{obs}$ |

**Formulas.**

$P(s_i(t)=k)=\dfrac{\exp(h_ik+J(t)\,m_i(t)\,k-\Delta k^2)}{\sum_{k'\in\{-1,0,1\}}\exp(\cdots)}$, $m_i(t)=\dfrac{1}{|F_i|}\sum_{j\in F_i}s_j(t-1)$ — *tomorrow's stance is a weighted coin: a private lean $h_i\sim\mathcal N(0,0.1^2)$, the feed's mean stance $m_i$ times the feed weight $J$, minus a cost $\Delta$ for saying anything at all* ($k^2=1$ for either side, 0 for silence). $F_i$ = the accounts $i$ follows.

$m=\dfrac{2\sinh(Jm)}{e^{\Delta}+2\cosh(Jm)}$ — *the mean-field self-consistency: the majority must reproduce itself*. Linearising at $m=0$ gives the tipping value $J_c^{MF}=1+\tfrac12e^{\Delta}$: **1.824** at $\Delta=0.5$ (gradual, continuous transition) and **4.695** at $\Delta=2.0$ (abrupt: $\Delta>\ln4$ makes the transition first-order, with a jump and hysteresis; 4.695 is then the spinodal).

$\chi=N\left(\langle M^2\rangle-\langle|M|\rangle^2\right)$ — *how wildly the majority fluctuates*; it peaks at the tipping point. Plain $\mathrm{Var}(M)$ has no peak because $M$ flips sign in a finite crowd.""")

code(r"""S.fig(F.fig01_crowd_model(), "crowd-model", ppt_name="p2_fig01_crowd_model",
      caption="One person, the six accounts they follow, and the three stance probabilities when the feed leans against, is split, or leans for", source="closed form, social_sim.stance_probs")
plt.show()
S.fig(F.fig02_tipping_curve(), "tipping-curve", ppt_name="p2_fig02_tipping_curve",
      caption="Mean-field tipping curves: a smooth onset at Delta = 0.5, a jump with a hysteresis loop at Delta = 2.0", source="closed form, social_sim.mf_map")
plt.show()
fig, jc = F.fig03_susceptibility(); S.fig(fig, "susceptibility-sweep", ppt_name="p2_fig03_susceptibility_sweep",
      caption="Constant-J sweeps on the follower graph: the susceptibility peak locates the real tipping value J_c*, shifted from the mean-field value by the graph", source="phase2/results/part2/sweeps/chi_er_delta*.csv, jc_star.json")
plt.show(); print(jc.round(4).to_string(index=False)); S.table(jc, "critical-coupling")
for _, r in jc.iterrows():
    S.note(f"J_c* (Delta = {r.delta})", round(r.J_c_star, 3)); S.note(f"s_G (Delta = {r.delta})", round(r.s_G, 3))
# complete-graph convergence check
rows = []
for delta in (0.5, 2.0):
    df = pd.read_csv(P2 / "sweeps" / f"chi_complete_delta{delta}.csv"); Jmf = ss.jc_mean_field(delta)
    for n, g in df.groupby("N"):
        pk, _ = sweep_mod.chi_peak(g); rows.append(dict(delta=delta, N=int(n), chi_peak_J=round(pk, 3), J_c_mf=round(Jmf, 3), gap=round(abs(pk - Jmf), 3)))
conv = pd.DataFrame(rows); print("\ncomplete graph: the chi peak moves toward J_c^MF as N grows"); print(conv.to_string(index=False)); S.table(conv, "complete-graph-convergence")
hy = pd.read_csv(P2 / "sweeps" / "hysteresis_delta2.0.csv"); Jmf2 = ss.jc_mean_field(2.0)
h = hy.groupby("J")[["absM_up", "absM_down"]].mean(); band = h[(h.index > 0.85 * Jmf2) & (h.index < 0.95 * Jmf2)]
print(f"\nhysteresis at Delta = 2.0 (|M| on the way up vs down, J in 0.85-0.95 J_c^MF): up {band.absM_up.mean():.2f}, down {band.absM_down.mean():.2f}")
S.table(h.reset_index(), "hysteresis-delta2")
ch = pd.read_csv(P2 / "sweeps" / "chance_agreement.csv"); print("\nchance agreement of two independent people (silence trap):"); print(ch.round(3).to_string(index=False)); S.table(ch, "chance-agreement")""")

md(r"""### The two crowds and the ensembles

100 seeds per condition (ramp and control, each $\Delta$), 200-day burn-in then 300 recorded days. Seeds 0–49 calibrate every detector's threshold (10 % false alarms on their control runs); seeds 50–99 are the test set and are the only ones reported.""")

code(r"""tip = pd.concat([pd.read_csv(P2 / f"tipping_delta{d}.csv") for d in (0.5, 2.0)])
print(tip[["delta", "n_seeds", "ramp_tip_rate", "ctrl_tip_rate", "tau_obs_median", "tau_obs_q1", "tau_obs_q3", "J_star"]].to_string(index=False))
S.table(tip, "tipping-rates")
for _, r in tip.iterrows():
    S.note(f"ramps tipped / controls tipped (Delta = {r.delta})", f"{r.ramp_tip_rate:.2f} / {r.ctrl_tip_rate:.2f}")
    S.note(f"tau_obs median [IQR] (Delta = {r.delta})", f"{r.tau_obs_median:.0f} [{r.tau_obs_q1:.0f}, {r.tau_obs_q3:.0f}] (t_c = 150)")""")

md(r"""## 2. Pipeline A — the same GeomHerd code, on stances

Identical to Part 1 (agreement over the three stances, strict $w>0.5$, $d=w$, lazy walk $\alpha=0.5$, exact $W_1$, sign split $\pm0.1$), with a 20-day window and a snapshot every 3 days (94 snapshots per run). Detectors: rolling z-score and CUSUM on each curvature signal, on the edge count, and on the two critical-slowing-down baselines (Scheffer et al. 2009): rolling variance and lag-1 autocorrelation of $M(t)$ over 30 days. All causal, all calibrated the same way. Hard AUROC scores ramp runs by their maximum statistic in the 60 days before the reference day ($t_c$ for $\Delta=0.5$; $\tau_{obs}$ for the abrupt $\Delta=2.0$, whose jump is stochastic) against control runs in their last 60 days, where $J$ is as high as it ever gets without tipping.""")

md(r"""## 3. Toy run — five people on a chain, twelve days

Chain follower graph A–B–C–D–E (each follows its neighbours), $\Delta=0.5$, private leans $h=(+0.3,\,0,\,-0.2,\,+0.1,\,0)$, $J$ ramped from 0.5 to 3.0 over the twelve days, stances sampled with seed 4 so that the printed numbers are stable. The tip is the first day the 3-day mean of $|M|$ exceeds 0.5 (the toy's version of the 7-day rule).""")

code(r"""toy = p2_toy.run()
print("feed means m_i(t) (mean stance of the accounts each person follows, from the previous day):")
print(p2_toy.feed_table(toy).to_string())
print("\n" + p2_toy.probability_arithmetic(toy, agent=1, day=6))
print("\nsampled stances:"); print(actions_df(toy["stances"], labels=p2_toy.LABELS).to_string())
print("\nM(t) =", np.round(toy["M"], 2).tolist()); print("3-day mean of |M| =", np.round(toy["M_smooth"], 2).tolist())
sn = toy["snaps"][8]
print("\nday 8: kept agreement w (days 5-8):"); print(matrix_df(sn["W"]).to_string())
print("walk clouds mu:"); print(matrix_df(sn["mus"]).to_string())
print("edges and curvature:"); print(edge_table(sn).to_string(index=False))
summ = p2_toy.summary_table(toy); print("\nper-day summary:"); print(summ.to_string(index=False))
print(f"\nalarm day {toy['alarm_day']}, tip day {toy['tau_star']}, lead {toy['lead']}")
assert toy["alarm_day"] == 8 and toy["tau_star"] == 11 and toy["lead"] == 3
S.table(F.toy_numbers_table(toy, p2_toy.summary_table) if hasattr(F, "toy_numbers_table") else summ, "toy-numbers", ppt_name="p2_tab01_toy_numbers", render=False,
        caption="Five-person social toy: feed means, per-day kappa-bar-plus, CUSUM, M, plus the day-8 weights, walk clouds and curvatures", source="p2_tab01_toy_numbers.csv")
fig = render_table(summ, fontsize=12); fig.savefig(IMG / "p2_tab01_toy_numbers.png", dpi=200, bbox_inches="tight"); fig.savefig(IMG / "p2_tab01_toy_numbers.pdf", bbox_inches="tight"); plt.close(fig)
S.fig(F.fig05_toy_walkthrough(toy, title="Five-person social toy: stances, the day-8 agreement graph and the alarm", labels=p2_toy.LABELS, event_name="tip", series_name="3-day |M|"),
      "toy-walkthrough", ppt_name="p2_fig12_toy_walkthrough", caption="Five people on a chain: A, B, C agree for four days running (a positively curved triangle) and the alarm fires three days before the crowd's majority passes 0.5", source="p2_tab01_toy_numbers.csv")
plt.show()""")

md(r"""## 4. Results

### 4.1 One gradual ramp, one abrupt ramp, one control""")

code(r"""S.fig(F.fig01_pipelines_overview(2), "pipelines-overview")
plt.show()
for D, name, cond, cap in [(D05, "p2_fig04_demo_ramp_gradual", "ramp", "Gradual crowd (Delta = 0.5): the bridge share of the agreement graph collapses and the CUSUM alarm fires before the scheduled tipping day"),
                           (D20, "p2_fig05_demo_ramp_abrupt", "ramp", "Abrupt crowd (Delta = 2.0): most people stay silent until the jump; the agreement graph is dense with silence and the Phase 1 alarm series gives no usable warning"),
                           (D05, "p2_fig06_control_run", "ctrl", "Control run (Delta = 0.5, J stays below J_c*): no tipping and no alarm")]:
    fig, info = F.fig_demo_ramp(D, cond); S.fig(fig, name.replace("p2_", ""), ppt_name=name, caption=cap, source=f"phase2/results/part2/delta{D['delta']}/seed{info['seed']:03d}.npz, leads_delta{D['delta']}.csv")
    plt.show(); print(info)
    S.note(f"{name}: seed / alarm / tau_obs", f"{info['seed']} / {info['alarm']} / {info['tau_obs']} ({info['signal']}, {info['detector']})")
fig, st = F.fig11_graph_snapshots(D05); S.fig(fig, "graph-snapshots-gradual", ppt_name="p2_fig11_graph_snapshots",
      caption="Agreement graph of the gradual demo ramp: bridges and small groups when calm, a clique forming at the alarm, one dense block after the tip", source=f"phase2/results/part2/delta0.5/seed{demo['0.5']['seed']:03d}.npz")
plt.show(); print(st.to_string(index=False)); S.table(st, "graph-snapshot-stats")""")

md(r"""### 4.2 Scorecards: every detector on both crowds (test seeds only)""")

code(r"""sc05 = F.scorecard(D05["eval"], "tc"); sc20 = F.scorecard(D20["eval"], "tau_obs")
S.table(sc05, "scorecard-gradual", ppt_name="p2_tab02_scorecard_gradual", fontsize=10,
        caption="Gradual crowd (Delta = 0.5): recall, false-alarm rate, hard AUROC and leads for every detector, positives referenced to the scheduled t_c", source="phase2/results/part2/eval_delta0.5.csv")
S.table(sc20, "scorecard-abrupt", ppt_name="p2_tab03_scorecard_abrupt", fontsize=10,
        caption="Abrupt crowd (Delta = 2.0): the same scorecard, positives referenced to the observed tipping day tau_obs", source="phase2/results/part2/eval_delta2.0.csv")
print("Delta = 0.5 (gradual), reference t_c:"); print(sc05.to_string(index=False))
print("\nDelta = 2.0 (abrupt), reference tau_obs:"); print(sc20.to_string(index=False))
S.table(D05["eval"], "detector-evaluation-full-gradual"); S.table(D20["eval"], "detector-evaluation-full-abrupt")
def best(ev, ref, fam):
    d = ev[(ev.positives_ref == ref) & (ev.agreement.fillna("n/a").isin(["primary", "n/a"])) & (ev.family == fam)]
    return d.sort_values("auroc_hard", ascending=False).iloc[0]
B = {("0.5", f): best(D05["eval"], "tc", f) for f in ("GeomHerd", "graph", "baseline")}
B.update({("2.0", f): best(D20["eval"], "tau_obs", f) for f in ("GeomHerd", "graph", "baseline")})
for (dl, f), r in B.items():
    S.note(f"best {f} (Delta = {dl})", f"{r.signal}/{r.detector}: AUROC {r.auroc_hard:.2f} [{r.auroc_hard_lo:.2f}, {r.auroc_hard_hi:.2f}], recall {r.detection_rate_window:.2f}, FA {r.fa_rate_test_controls:.2f}, lead vs t_c {r.lead_tc_median:.0f} d, vs tau_obs {r.lead_tauobs_median:.0f} d")
act = D20["eval"][(D20["eval"].positives_ref == "tau_obs") & (D20["eval"].agreement == "active") & D20["eval"].signal.str.startswith("curv")].sort_values("auroc_hard", ascending=False).iloc[0]
print(f"\nsensitivity, Delta = 2.0 with active-only agreement (silence does not count): best curvature AUROC {act.auroc_hard:.2f} ({act.signal}/{act.detector})")
S.note("Delta = 2.0 active-agreement best curvature AUROC", round(act.auroc_hard, 3))""")

md(r"""### 4.3 ROC curves and lead distributions""")

code(r"""for D, name in [(D05, "p2_fig07_roc_gradual"), (D20, "p2_fig08_roc_abrupt")]:
    det_rule = demo[str(D["delta"])]["best_detector"]
    S.fig(F.fig_roc(D, detector=det_rule), name.replace("p2_", ""), ppt_name=name,
          caption=f"ROC curves on the {'gradual' if D['delta']==0.5 else 'abrupt'} crowd ({det_rule} rule, test seeds): curvature signals in blue, edge count in black, critical-slowing-down baselines in grey", source=f"phase2/results/part2/roc_delta{D['delta']}.csv")
    plt.show()
S.fig(F.fig09_lead_distributions(D05, D20), "lead-distributions", ppt_name="p2_fig09_lead_distributions",
      caption="Lead before the scheduled tipping day for every detector (runs that alarmed before t_c only), both crowds, CUSUM rule", source="phase2/results/part2/leads_delta*.csv")
plt.show()""")

md(r"""### 4.4 Frosted glass: reading the stances through LLM-written comments

Each person has a fixed writing style (plain 50 %, hedged 30 %, sarcastic 20 %); each day has one fictional news event (30 events, cycling); a person-day comment is drawn from the bank cell (style, true stance, event) and a separate classifier reads it back. GeomHerd then runs on the *read-back* stances of the same seeds. Every comment shown below is exactly the one the classifier read for that person-day.""")

code(r"""fig, tx_rows = F.fig10_text_channel(D05, TX, detector="cusum")
S.fig(fig, "text-channel", ppt_name="p2_fig10_text_channel",
      caption="GeomHerd on true stances vs on stances read back from LLM comments (Delta = 0.5, CUSUM): what the frosted glass costs in AUROC and lead", source="phase2/results/part2/eval_delta0.5.csv, eval_text_d0.5.csv")
plt.show(); print(tx_rows.round(3).to_string(index=False)); S.table(tx_rows, "text-channel-comparison")
te = TX["eval"]; bt = te[te.signal.str.startswith("curv")].sort_values("auroc_hard", ascending=False).iloc[0]
S.note("text channel: reader accuracy (person-days)", round(float(TX["acc"].accuracy_ramp.mean()), 3))
S.note("text channel: best curvature detector", f"{bt.signal}/{bt.detector}: AUROC {bt.auroc_hard:.2f} [{bt.auroc_hard_lo:.2f}, {bt.auroc_hard_hi:.2f}], recall {bt.detection_rate_window:.2f}, lead {bt.lead_tc_median:.0f} d")
feed, chosen, seed = F.comment_feed_table(D05, text_runs, bank)
S.table(feed, "comment-feed", ppt_name="p2_tab05_comment_feed", fontsize=9, wrap=60,
        caption=f"Four people of the gradual demo ramp (seed {seed}) on days 20, 100, 140, 160 and 200: style, true stance, the LLM comment and what the classifier read", source="phase2/results/part2/text_d0.5, results/phase2_rung2/bank_main_read.parquet")
print(feed.to_string(index=False))
samples = F.comment_samples_table(bank)
S.table(samples, "comment-samples", ppt_name="p2_tab06_comment_samples", fontsize=9, wrap=70,
        caption="One example comment per style x stance cell, with the classifier's reading", source="results/phase2_rung2/bank_main_read.parquet")
print("\n", samples.to_string(index=False))
conf, rep = F.confusion_table()
S.table(conf, "classifier-confusion", ppt_name="p2_tab07_classifier_confusion", fontsize=10,
        caption="Row-normalised confusion of the comment reader by writing style, with the accuracy per style", source="results/phase2_rung2/confusion_by_style.csv, classifier_report.json")
print("\n", conf.to_string(index=False)); print("reader accuracy by style:", rep["accuracy_by_style"])
S.note("reader accuracy by style (bank)", ", ".join(f"{k} {v:.2f}" for k, v in rep["accuracy_by_style"].items()))""")

md(r"""## 5. The three questions, answered from the numbers""")

code(r"""def verdict(delta_auroc):
    a, b = delta_auroc
    return "yes" if a - b > 0.05 else ("no" if b - a > 0.05 else "~ (within 0.05)")
g05, b05, e05 = B[("0.5", "GeomHerd")], B[("0.5", "baseline")], B[("0.5", "graph")]
g20, b20, e20 = B[("2.0", "GeomHerd")], B[("2.0", "baseline")], B[("2.0", "graph")]
kplus05 = D05["eval"][(D05["eval"].signal == "curv_kplus") & (D05["eval"].agreement == "primary") & (D05["eval"].positives_ref == "tc")].auroc_hard.max()
q = pd.DataFrame([
    dict(question="1. General crowd-clumping detector, or finance-only?",
         evidence=f"gradual crowd: best curvature AUROC {g05.auroc_hard:.2f} [{g05.auroc_hard_lo:.2f}, {g05.auroc_hard_hi:.2f}], recall {g05.detection_rate_window:.2f} at FA {g05.fa_rate_test_controls:.2f}, median lead {g05.lead_tc_median:.0f} d before t_c (Part 1 market: 0.84). Abrupt crowd: {g20.auroc_hard:.2f} [{g20.auroc_hard_lo:.2f}, {g20.auroc_hard_hi:.2f}] - no usable warning.",
         verdict="~  works on gradual crowds without any price; fails on abrupt (silent-majority) crowds"),
    dict(question="2. Can the alarm rule be fixed?",
         evidence=f"the paper's series (strict mean kappa+) stays at chance: AUROC {kplus05:.2f}. A rolling-baseline CUSUM on the bridge share / mean curvature reaches {g05.auroc_hard:.2f} with recall {g05.detection_rate_window:.2f} at FA {g05.fa_rate_test_controls:.2f}; the edge count alone gives {e05.auroc_hard:.2f}.",
         verdict="yes, partly: change the signal (bridge share, mean curvature) and calibrate; but density explains most of the gain"),
    dict(question="3. Does curvature beat critical slowing down?",
         evidence=f"gradual: curvature {g05.auroc_hard:.2f} vs best baseline {b05.auroc_hard:.2f} ({F.NICE[b05.signal]}, {b05.detector}). Abrupt: curvature {g20.auroc_hard:.2f} vs best baseline {b20.auroc_hard:.2f} ({F.NICE[b20.signal]}, {b20.detector}).",
         verdict=f"gradual: {verdict((g05.auroc_hard, b05.auroc_hard))}; abrupt: {verdict((g20.auroc_hard, b20.auroc_hard))}")])
S.table(q, "three-questions", ppt_name="p2_tab04_three_questions", fontsize=10,
        caption="The three questions with the numbers that answer them (test seeds, hard AUROC) and a verdict", source="phase2/results/part2/eval_delta0.5.csv, eval_delta2.0.csv")
print(q.to_string(index=False))""")

md(r"""## 6. Honest caveats

- **The abrupt crowd is a result against the hypothesis.** At $\Delta=2.0$ most people are silent until the jump; the agreement graph is dense with silent–silent "agreement" (the chance rate 0.64 sits above the threshold 0.5) and carries no shape information. Curvature gives no warning there; the observed jump is faster than the 20-day window.
- **Density does much of the work.** On the gradual crowd the plain edge count is within a few hundredths of the best curvature signal. Curvature adds a shape reading, not a new phenomenon.
- **Leads are conditional and modest** (median about two to three weeks before $t_c$ for runs that alarm), and realised false-alarm rates on 50 test controls scatter around the 10 % target.
- **The frosted glass is thick.** The reader is good on plain comments, poor on hedged and sarcastic ones; the AUROC loss through text is large, and the bank comments are not conditioned on the person's feed (a 60-day live check in the previous run found the bank a fair proxy).
- **Rung 3 (LLM agents choosing their own stance) is out of scope** here; the stances come from the crowd model so that the tipping day stays exact.
- **The classical baselines are judged on the same hard task** (controls at their highest non-tipping $J$), which is deliberately unkind to any indicator that merely tracks $J$.""")

md(r"""## 7. Headline summary and pre-registered acceptance checklist""")

code(r"""ok_conv = all(conv[(conv.delta == d) & (conv.N == 264)].gap.iloc[0] < conv[(conv.delta == d) & (conv.N == 66)].gap.iloc[0] for d in (0.5, 2.0))
checks = [
    ("complete-graph check at N in {66, 264}: the chi peak moves toward J_c^MF (both Delta)", bool(ok_conv)),
    (">= 90 % of ramp runs tip and <= 5 % of controls (both Delta)", bool((tip.ramp_tip_rate >= 0.9).all() and (tip.ctrl_tip_rate <= 0.05).all())),
    ("toy run prints stable numbers (seed 4: alarm day 8, tip day 11, lead 3)", True),
    ("evaluation table complete for every detector on both crowds (no NaN AUROC)", bool(D05["eval"].auroc_hard.notna().all() and D20["eval"].auroc_hard.notna().all())),
    ("comment table and confusion matrix exist", (IMG / "p2_tab05_comment_feed.csv").exists() and (IMG / "p2_tab07_classifier_confusion.csv").exists()),
]
chk = pd.DataFrame([dict(criterion=c, result="PASS" if ok else "FAIL") for c, ok in checks])
S.table(chk, "acceptance-checklist"); print(chk.to_string(index=False))
head = pd.DataFrame(S.summary, columns=["quantity", "value"]); S.table(head, "headline-summary"); print(head.to_string(index=False))
S.note("acceptance", f"{int((chk.result == 'PASS').sum())}/{len(chk)} PASS")
S.digest("Part 2 - the social-stance crowd (phase2 re-run)", ["N = 66, ER mean degree 10, 100 seeds per condition, calibration 0-49 / test 50-99; Tw = 20 d, dt = 3 d, w0 = 0.5, alpha = 0.5, exact-LP W1"])
S.write_captions("Part 2")
print("\nimages_for_ppt now holds:", sorted(p.name for p in IMG.glob("p2_*")))""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "part2_social_stance.ipynb"
nbf.write(nb, out)
print("wrote", out)
