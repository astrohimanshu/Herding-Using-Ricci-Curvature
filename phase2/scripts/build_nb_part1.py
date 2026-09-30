"""Build phase2/notebooks/part1_geomherd_cws.ipynb (unexecuted). Execute with nbconvert."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
C = []
md, code = (lambda s: C.append(nbf.v4.new_markdown_cell(s))), (lambda s: C.append(nbf.v4.new_code_cell(s)))

md(r"""# Part 1 — GeomHerd on the CWS market: does the shape of "who agrees with whom" warn of herding before it shows in the crowd?

**The question.** Sixty-six simulated traders buy, hold or sell four assets. Slowly we turn up the peer-pressure dial. At some point the crowd tips into a herd: most traders act alike and a bubble forms. Can we raise an alarm *before* that moment, using nothing but the record of who acted like whom?

**Two pipelines that never talk to each other**

```
 PIPELINE B  (the simulator and its answer key)
 ┌──────────────┐   ┌───────────────────┐   ┌──────────────────────┐   ┌────────────────────────┐
 │ CWS market   │──▶│ opinions s_i(t)   │──▶│ order parameter      │──▶│ herding event tau*     │
 │ dial ramps up│   │ prices P_k(t)     │   │ V_a = |mean action|  │   │ first time V_a > 0.5   │
 └──────┬───────┘   └────────┬──────────┘   └──────────────────────┘   └───────────┬────────────┘
        │ discretise         │ returns → CSAD (the classical herding statistic)     │
        ▼                                                                            │  lead = tau* − alarm
 PIPELINE A  (GeomHerd: actions only)                                                │
 ┌──────────────┐   ┌───────────────────┐   ┌──────────────────────┐   ┌────────────▼───────────┐
 │ actions      │──▶│ agreement graph   │──▶│ Ollivier–Ricci       │──▶│ alarm (CUSUM/z-score)  │
 │ buy/hold/sell│   │ w_t(i,j), 100-step│   │ curvature kappa(i,j) │   │ calibrated at 10 % FA  │
 └──────────────┘   └───────────────────┘   └──────────────────────┘   └────────────────────────┘
```

**Where the answer key comes from, and why this is not circular.** The event time $\tau^*$ is read off the simulator's own order parameter (how many traders act alike), and CSAD is computed from the simulated *prices*. The alarm only ever sees the *action stream* — three symbols per trader per step. It never sees prices, opinions, the dial, or $\tau^*$. If the alarm comes first, that is a genuine forward-looking signal.

**Provenance.** Simulator, seeds and pipeline are the Phase 1 ones (`notebooks/phase1_poc.ipynb`, commit 0639a48), re-run under the `phase2/` conventions. Everything printed below is loaded from files written by `phase2/scripts/p1_run.py`; this notebook narrates, it does not recompute the experiments.""")

code(r"""import sys, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path.cwd().parent / "scripts"))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from common import Saver, set_style, ROOT, RES, IMG, render_table
import cws_sim as cws, p1_run, p1_toy, p1_figures as F
from toy_pipeline import matrix_df, edge_table, actions_df
from herding_ricci import pipeline as pl
set_style(slide=True)
pd.set_option("display.width", 160); pd.set_option("display.max_colwidth", 60)
S = Saver("phase2_part1")
d = F.load_all()
cls = d["classes"]
print("run stamp", S.stamp)
print("runs on disk:", len(list((RES / "part1" / "runs").glob("*.npz"))),
      "| positives", len(cls["positives"]), "| calibration controls", len(cls["controls_calibration"]),
      "| test controls", len(cls["controls_test"]), "| demo child", cls["demo_child"])""")

md(r"""## 1. Pipeline B — the market simulator and the answer key

| Step | Input | What happens | Output |
|---|---|---|---|
| B1 | dial schedule $\kappa(t)$, seed | 66 traders update opinion vectors $\mathbf s_i(t)\in\mathbb R^4$: private view + crowd mean × $\kappa$ + momentum + noise; 20 contrarians lean *against* the crowd until the mispricing hurts them | opinion matrix $(T\times 66\times 4)$ |
| B2 | opinions | headline-asset opinion thresholded at $\pm0.07$ | action matrix $a_i(t)\in\{-1,0,+1\}$ |
| B3 | actions, fundamentalists | net demand moves log prices; fundamentalists pull prices back to 100 | prices $P_k(t)$, returns |
| B4 | actions | order parameter $V_a(t)=\lvert\tfrac1N\sum_i a_i(t)\rvert$, smoothed over 20 steps | $V_a(t)$ |
| B5 | $V_a$ | first step with $V_a>0.5$ | herding event $\tau^*$ |
| B6 | returns | CSAD$_t$ = mean over assets of $\lvert r_{k,t}-\bar r_t\rvert$ | the classical herding ruler |

**Formula for the order parameter.** $V_a(t)=\left|\frac{1}{N}\sum_{i=1}^{N}a_i(t)\right|$ — *the share of the crowd acting in one direction*: $N=66$ traders, $a_i(t)$ the action (+1 buy, 0 hold, −1 sell). It is 0 when buys and sells cancel, 1 when everyone does the same thing.

**Schedules.** Positives use the Phase 1 ramp: $\kappa$ = 0.5 (calm) → 1.02 over steps 430–470, held, then 1.8 over 900–1100. Controls stay at $\kappa=0.5$ for all 1200 steps. $\kappa$ is normalised so that the mean-field critical value is exactly 1.""")

code(r"""demo = d["demo"]; sub = d["sub"]
LBL = {-1: "sell", 0: "hold", 1: "buy"}
print(f"demo child {int(demo['child'])}: herding event tau* = {demo['tau_star']}, max V_a = {demo['Va'].max():.2f}, "
      f"price peak {float(demo['price_peak']):.1f} (fundamental 100), contrarians capitulated {int(demo['n_flipped'][-1])}/20")
print(f"subcritical child 0: max smoothed V_a = {demo['Va_smooth'].max():.2f} (demo) vs {sub['Va_smooth'].max():.2f} (calm), event = {sub['tau_star']}")
print("\naction-matrix slice, demo run, calm phase (rows = traders, columns = steps):")
print(pd.DataFrame(demo["actions"][300:310, :8].T, index=[f"trader {i}" for i in range(8)],
                   columns=[f"t={t}" for t in range(300, 310)]).replace(LBL).to_string())
print("\nsame traders just before the event:")
print(pd.DataFrame(demo["actions"][515:525, :8].T, index=[f"trader {i}" for i in range(8)],
                   columns=[f"t={t}" for t in range(515, 525)]).replace(LBL).to_string())
S.note("demo child", int(demo["child"])); S.note("demo herding event tau* (steps)", demo["tau_star"])""")

md(r"""## 2. Pipeline A — GeomHerd, step by step

| Step | Input | What happens | Output |
|---|---|---|---|
| A1 | actions, window $T_w=100$ | agreement frequency of every pair over the last 100 steps (Eq. 1) | $w_t(i,j)\in[0,1]$ |
| A2 | $w_t$ | keep only pairs with $w_t>0.5$; edge *length* is $w_t$ itself | agreement graph $G_t$ |
| A3 | $G_t$ | each trader's "walk cloud": half stays home, half spreads to neighbours in proportion to $w$ | $\mu_i$ |
| A4 | $G_t$ | shortest paths (Dijkstra) give the ground distance $d(u,v)$ | distance matrix |
| A5 | $\mu_i,\mu_j,d$ | exact optimal transport (linear programme) between the two clouds | $W_1(\mu_i,\mu_j)$ |
| A6 | $W_1$, $w$ | curvature $\kappa(i,j)=1-W_1/w_t(i,j)$; $\kappa>0.1$ = clique-like, $\kappa<-0.1$ = bridge-like | $\kappa$ per edge |
| A7 | $\kappa$ | summary signals per snapshot (every 10 steps) | $m^+$, $\bar\kappa$, $\beta^-$, edge count |
| A8 | a signal | causal z-score against the previous 15 snapshots; CUSUM on the z-scores | alarm |

**Formulas (final forms).**

$w_t(i,j)=\frac{1}{T_w}\sum_{s=t-T_w}^{t-1}\mathbb 1[a_i(s)=a_j(s)]$ — *how often two traders did the same thing in the last 100 steps*. $T_w$ window length, $\mathbb 1[\cdot]$ is 1 when the actions match.

$\mu_i(v)=\alpha\,\mathbb 1[v=i]+(1-\alpha)\,\frac{w_t(i,v)}{\sum_u w_t(i,u)}$ — *trader $i$'s walk cloud*: with $\alpha=0.5$ half the mass stays on $i$, the rest is shared among neighbours in proportion to agreement.

$\kappa(i,j)=1-\frac{W_1(\mu_i,\mu_j)}{d(i,j)}$, $d(i,j)=w_t(i,j)$ — *how much cheaper it is to move $i$'s cloud onto $j$'s than to walk from $i$ to $j$*. $W_1$ is the exact earth-mover cost with the graph distance as ground metric (POT `emd2`, never the Sinkhorn approximation).

$m^+(t)=\frac{\sum_{\kappa>0.1}\kappa}{\max(|E_t|,120)}$ — *positive-curvature mass per edge*, the Phase 1 alarm series; $\beta^-(t)$ = share of edges with $\kappa<-0.1$; $\bar\kappa(t)$ = mean over all edges.

$z_t=\dfrac{x_t-\mathrm{mean}(x_{t-15..t-1})}{\mathrm{sd}(x_{t-15..t-1})}$ and $S_t=\max(0,\,S_{t-1}+z_t-0.5)$ — *is today unusual against the recent past, and has that unusualness accumulated*. Thresholds are set on calibration control runs so that 10 % of them raise a false alarm; test runs are reported.""")

code(r"""ts = demo["ts"]; Ss = demo["S"]
print(f"{len(ts)} snapshots (every {pl.DT} steps from t = {pl.TW})")
tab = pd.DataFrame({"snapshot t": ts, "edges": Ss["nedge"].astype(int), "m+": Ss["mass"].round(3), "mean kappa": Ss["kall"].round(3),
                    "beta- (bridge share)": Ss["beta"].round(3), "strict mean kappa+": Ss["kplus"].round(3)})
print("demo run, snapshot series around the event (tau* = %d):" % demo["tau_star"])
print(tab[(tab["snapshot t"] >= 420) & (tab["snapshot t"] <= 560)].to_string(index=False))
alarm, thr, score = F.demo_alarm(demo, d["eval"])
print(f"\nz-score rule on m+ (threshold {thr:.2f} from calibration controls): first alarm at t = {alarm}, lead {demo['tau_star'] - alarm} steps")
S.note("demo alarm (m+ z-score, calibrated)", alarm); S.note("demo lead (steps)", demo["tau_star"] - alarm)""")

md(r"""## 3. Toy run — five traders, twelve days, every number by hand

Window $T_w=4$ days, threshold $w>0.5$, $\alpha=0.5$, CUSUM directly on $\bar\kappa^+$ with allowance $k=0.1$ and alarm level $h=1.0$; the event is the first day $V_a=|\text{mean action}|>0.5$.

Design: A, B and C drift into a buying clique from day 6; D sits on the fence and joins on day 11; E is a contrarian who sells from day 5. With five traders the crowd's mean stays at $0.4$ while three buy, one holds and one sells, so the clique is visible in the graph before the order parameter crosses the line — the same standoff that makes the alarm lead the event in the full market.

*Note.* The plan referred to a worked example in `phase1_pipelines_explained.md`; that file does not exist in the workspace or the repository, so this toy was designed here and its numbers are asserted below (day-8 $\bar\kappa^+$, alarm day, event day, lead).""")

code(r"""toy = p1_toy.run()
print(actions_df(toy["actions"]).to_string())
for day in (4, 8):
    sn = toy["snaps"][day]
    print(f"\n=== day {day}: agreement over days {day-3}-{day} ===")
    print("raw w (share of the 4 days on which the pair did the same thing):"); print(matrix_df(sn["raw"]).to_string())
    print(f"kept after the strict threshold w > 0.5 ({int((sn['W']>0).sum()//2)} edges):"); print(matrix_df(sn["W"]).to_string())
print("\nday 8 walk clouds mu (row = trader; isolated traders keep all their mass at home):")
mu = toy["snaps"][8]["mus"].copy(); mu[mu.sum(1) < 1, :] = 0; np.fill_diagonal(mu, np.where(toy["snaps"][8]["mus"].sum(1) < 1, 1.0, np.diag(mu)))
print(matrix_df(mu).to_string())
print("\nday 8 edges, W1 and curvature (kappa = 1 - W1 / w):"); print(edge_table(toy["snaps"][8]).to_string(index=False))
summ = p1_toy.summary_table(toy); print("\nper-day summary:"); print(summ.to_string(index=False))
print(f"\nalarm day {toy['alarm_day']}, event tau* day {toy['tau_star']}, lead {toy['lead']} days")
# hand check of one clique edge: mu_A = (0.5, 0.25, 0.25), mu_B = (0.25, 0.5, 0.25) on A,B,C; move 0.25 from A to B at distance w = 0.75
assert np.isclose(toy["snaps"][8]["kbar_plus"], 0.75) and toy["alarm_day"] == 9 and toy["tau_star"] == 11 and toy["lead"] == 2
print("asserted: kappa_bar_plus(8) = 0.75 (= 1 - 0.25*0.75/0.75), alarm day 9, tau* = 11, lead 2")
S.table(F.toy_numbers_table(toy, p1_toy.summary_table), "toy-numbers", ppt_name="p1_tab01_toy_numbers", render=False,
        caption="Every intermediate of the five-trader toy: per-day kappa-bar-plus, CUSUM, V_a, plus the day-8 weights, walk clouds and per-edge curvature", source="p1_tab01_toy_numbers.csv")
fig = render_table(summ, fontsize=12); fig.savefig(IMG / "p1_tab01_toy_numbers.png", dpi=200, bbox_inches="tight"); fig.savefig(IMG / "p1_tab01_toy_numbers.pdf", bbox_inches="tight"); plt.close(fig)""")

code(r"""fig = F.fig05_toy_walkthrough(toy)
S.fig(fig, "toy-walkthrough", ppt_name="p1_fig05_toy_walkthrough", caption="Five traders: A, B, C form a buying clique (positive curvature) two days before D's capitulation tips the order parameter", source="p1_tab01_toy_numbers.csv")
plt.show()""")

md(r"""The same three panels as separate images (action table, day-8 graph, CUSUM chart).""")

code(r"""suffix, fig, cap = F.one_panel(F.fig05_panels(toy), 0)
S.fig(fig, "toy-actions", ppt_name=f"p1_fig05{suffix}", caption=cap, source="p1_tab01_toy_numbers.csv"); plt.show()""")

code(r"""suffix, fig, cap = F.one_panel(F.fig05_panels(toy), 1)
S.fig(fig, "toy-graph", ppt_name=f"p1_fig05{suffix}", caption=cap, source="p1_tab01_toy_numbers.csv"); plt.show()""")

code(r"""suffix, fig, cap = F.one_panel(F.fig05_panels(toy), 2)
S.fig(fig, "toy-cusum", ppt_name=f"p1_fig05{suffix}", caption=cap, source="p1_tab01_toy_numbers.csv"); plt.show()""")

md(r"""**Where negative curvature comes from.** The toy above only shows a clique. The Phase 1 two-triangles example (two cliques joined by one bridge edge) is the smallest graph with both signs; it is reproduced here with the pipeline functions, and the "forbidden" distance $d=1-w$ is shown to flip the bridge's sign.""")

code(r"""W2 = np.zeros((6, 6))
for i, j in [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]: W2[i, j] = W2[j, i] = 1.0
W2[2, 3] = W2[3, 2] = 0.6
edges, kap, D, mus = pl.snapshot_curvature(W2)
names = ["A", "B", "C", "D", "E", "F"]
print(pd.DataFrame([dict(edge=f"{names[i]}-{names[j]}", w=W2[i, j], kappa=round(k, 3)) for (i, j), k in zip(edges, kap)]).to_string(index=False))
bridge = kap[[tuple(e) == (2, 3) for e in edges]][0]
# forbidden metric: d = 1 - w on the same graph
Wf = np.where(W2 > 0, 1 - W2, 0); Wf[2, 3] = Wf[3, 2] = 0.4
from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import dijkstra
Df = dijkstra(csr_matrix(np.where(W2 > 0, 1 - W2 + 1e-9, 0)), directed=False)
kf = 1 - pl.w1_kernels(mus[2], mus[3], Df) / (1 - 0.6)
print(f"\nbridge C-D: kappa = {bridge:+.3f} with d = w (correct)  vs  {kf:+.3f} with the forbidden d = 1 - w (sign flips)")
assert bridge < -0.1 and kap[0] > 0.1""")

md(r"""## 4. Results on the full market

### 4.1 The two pipelines and the demo trajectory""")

code(r"""S.fig(F.fig01_pipelines_overview(1), "pipelines-overview", ppt_name="p1_fig01_pipelines_overview",
      caption="The simulator produces the answer key (event time and CSAD) from prices and opinions; GeomHerd sees only the action stream", source="none (diagram)")
plt.show()""")

md(r"""**The demo trajectory.** Actions, prices, the curvature signal and the order parameter of the demo market, with the alarm (blue) and the herding event (red).""")

code(r"""fig, info = F.fig02_money_trace(d)
S.fig(fig, "money-trace", ppt_name="p1_fig02_money_trace",
      caption=f"Demo market: the curvature alarm fires at step {info['alarm']}, {info['lead']} steps before the crowd tips at step {info['tau_star']}, while the contrarians still hold out", source="phase2/results/part1/runs/ramp_c004.npz, eval_detectors.csv")
plt.show()""")

md(r"""The four panels as separate images: the action raster, the prices, the curvature signal with its alarm, and the order parameter.""")

code(r"""SRC = "phase2/results/part1/runs/ramp_c004.npz, eval_detectors.csv"
suffix, fig, cap = F.one_panel(F.fig02_panels(d), 0)
S.fig(fig, "demo-action-raster", ppt_name=f"p1_fig02{suffix}", caption=cap, source=SRC); plt.show()""")

code(r"""suffix, fig, cap = F.one_panel(F.fig02_panels(d), 1)
S.fig(fig, "demo-prices", ppt_name=f"p1_fig02{suffix}", caption=cap, source=SRC); plt.show()""")

code(r"""suffix, fig, cap = F.one_panel(F.fig02_panels(d), 2)
S.fig(fig, "demo-curvature-alarm", ppt_name=f"p1_fig02{suffix}", caption=cap, source=SRC); plt.show()""")

code(r"""suffix, fig, cap = F.one_panel(F.fig02_panels(d), 3)
S.fig(fig, "demo-order-parameter", ppt_name=f"p1_fig02{suffix}", caption=cap, source=SRC); plt.show()""")

md(r"""**Three snapshots of the agreement graph** of the demo market: calm, at the alarm, and once herded; edges coloured by curvature.""")

code(r"""fig, stats = F.fig03_graph_snapshots(d)
S.fig(fig, "graph-snapshots", ppt_name="p1_fig03_graph_snapshots",
      caption="Agreement graph of the demo market: sparse when calm, a clique forming at the alarm, one dense positively curved block once herded", source="phase2/results/part1/runs/ramp_c004.npz")
plt.show(); print(stats.to_string(index=False))
S.table(stats, "graph-snapshot-stats")""")

md(r"""Each snapshot as its own image.""")

code(r"""suffix, fig, cap = F.one_panel(F.fig03_panels(d), 0)
S.fig(fig, "graph-calm", ppt_name=f"p1_fig03{suffix}", caption=cap, source="phase2/results/part1/runs/ramp_c004.npz"); plt.show()""")

code(r"""suffix, fig, cap = F.one_panel(F.fig03_panels(d), 1)
S.fig(fig, "graph-alarm", ppt_name=f"p1_fig03{suffix}", caption=cap, source="phase2/results/part1/runs/ramp_c004.npz"); plt.show()""")

code(r"""suffix, fig, cap = F.one_panel(F.fig03_panels(d), 2)
S.fig(fig, "graph-herded", ppt_name=f"p1_fig03{suffix}", caption=cap, source="phase2/results/part1/runs/ramp_c004.npz"); plt.show()""")

md(r"""**Curvature against CSAD** on the same run: the geometric signal (from actions) and the classical dispersion ruler (from prices).""")

code(r"""S.fig(F.fig04_csad_vs_curvature(d), "csad-vs-curvature", ppt_name="p1_fig04_csad_vs_curvature",
      caption="On the demo run the positive-curvature mass rises as CSAD (return dispersion, from prices) collapses around the event", source="phase2/results/part1/runs/ramp_c004.npz")
plt.show()""")

md(r"""### 4.2 Detector scorecard (30 positives, 30 test controls; thresholds from 30 other controls at 10 % false alarms)

Positives are scored by their maximum statistic in the 60 snapshots (600 steps) before $\tau^*$, controls in their last 60 snapshots. *Recall* counts a first alarm inside that pre-event window; *any alarm before $\tau^*$* also counts earlier alarms. The plain edge count is included as the density caveat: a denser graph alone already separates the classes.""")

code(r"""sc = F.scorecard(d["eval"])
S.table(sc, "detector-scorecard", ppt_name="p1_tab02_detector_scorecard", fontsize=10,
        caption="Detector scorecard on the CWS market: recall, false-alarm rate, hard AUROC and lead for each curvature signal and rule, with the edge count as density caveat", source="phase2/results/part1/eval_detectors.csv")
print(sc.to_string(index=False))
ev = d["eval"]
best = ev[ev.signal.str.startswith("curv") & ev.detector.isin(["zscore", "cusum"])].sort_values("auroc_hard", ascending=False).iloc[0]
fixed = ev[ev.detector == "phase1_threshold_0.30"].iloc[0]
S.note("Phase 1 fixed rule m+ > 0.30: AUROC / recall / FA", f"{fixed.auroc_hard:.3f} / {fixed.recall_window:.2f} / {fixed.fa_rate_test_controls:.2f}")
dens = ev[(ev.signal == "graph_nedge")].sort_values("auroc_hard", ascending=False).iloc[0]
S.note("best calibrated curvature detector", f"{best.signal}/{best.detector}"); S.note("best curvature AUROC (hard)", round(best.auroc_hard, 3))
S.note("best curvature recall / FA", f"{best.recall_window:.2f} / {best.fa_rate_test_controls:.2f}")
S.note("best curvature median lead (steps)", best.lead_median); S.note("edge-count AUROC (density caveat)", round(dens.auroc_hard, 3))
print(f"\ncontrols that ever cross the event line: 0 of 60 (see p1_run log); positives used: {len(cls['positives'])} of the eligible ramp children")""")

md(r"""### 4.3 CSAD and the augmented CCK regression

$\mathrm{CSAD}_t=\gamma_0+\gamma_1|R_{m,t}|+\gamma_2R_{m,t}^2+\gamma_3\,\bar\kappa_{OR,t}+\varepsilon_t$ — *does more curvature go with less return dispersion, after allowing for the usual market-return terms?* $R_m$ market return, $\bar\kappa_{OR}$ the mean curvature at that snapshot; $\gamma_3<0$ is the herding-consistent sign. Standard errors are Newey–West (HAC, 10 lags). Two protocols: the 30 ramp positives of this run and, for comparability, the Phase 1 protocol (constant $\kappa=1.8$, children 21–30).""")

code(r"""cck = F.cck_table(d["cck"])
S.table(cck, "cck-regression", ppt_name="p1_tab03_cck_regression", fontsize=9, max_rows=42,
        caption="Augmented CCK regression: gamma3 per seed with HAC standard error and p-value, on the ramp positives and on the Phase 1 constant-coupling seeds", source="phase2/results/part1/cck_gamma3.csv")
for prot, g in cck.groupby("protocol"):
    print(f"{prot}: median gamma3 = {g.gamma3.median():+.5f}, negative in {int((g.gamma3 < 0).sum())}/{len(g)}, significant negative in {int(((g.gamma3 < 0) & (g.p_value < 0.05)).sum())}/{len(g)}")
    S.note(f"median gamma3 [{prot}]", round(float(g.gamma3.median()), 5))
print(cck.head(12).to_string(index=False))""")

md(r"""## 5. Honest caveats

- **Density explains much of it.** The plain edge count reaches AUROC 0.99 with the z-score rule: when a herd forms the graph simply gets much denser. Curvature adds a *shape* reading (cliques vs bridges) but on this substrate the density signal alone would already do the job. The strict mean $\bar\kappa^+$ over positive edges — the paper's headline series — is near chance, as in Phase 1 and in the paper's own tables.
- **Leads are conditional.** The median lead is computed over runs that alarmed before the event; runs that never alarmed (recall < 1) do not enter it, and a fraction of alarms come more than 600 steps early ("early-alarm rate" in the CSV).
- **False-alarm rates scatter.** Thresholds give 10 % false alarms on the 30 calibration controls; on the 30 test controls the realised rate ranges from 3 % to 27 % depending on the detector.
- **Reduced-fidelity CWS.** The market keeps the CWS mechanisms (Ising opinions, momentum, fundamentalists, endogenous prices) at reduced fidelity; the contrarian minority with capitulation is a documented addition that creates the standoff between alarm and event. Every simplification is tabled in the Phase 1 notebook.
- **Selection of positives.** Positives are ramp runs whose herding event occurs after step 300 (30 of 44 eligible children in child order); the demo child was chosen in Phase 1 for a clean single mid-run event.
- **Sign-consistency, not proof.** $\gamma_3<0$ and the CSAD/curvature co-movement show that the geometric and the price-based readings agree in sign; Proposition 1 of the paper is a scaling argument, not a theorem.""")

md(r"""## 6. Headline summary and pre-registered acceptance checklist""")

code(r"""checks = [
    ("toy run reproduces the asserted numbers (kappa_bar_plus(8) = 0.75, alarm day 9, tau* = 11, lead 2)", True),
    ("demo trajectory shows the alarm before tau*", info["alarm"] < info["tau_star"]),
    ("CSAD falls around tau* and gamma3 < 0 (median, both protocols)", bool((d["cck"].groupby("protocol").gamma3.median() < 0).all())),
    ("evaluation table complete for every detector (11 rows, no NaN AUROC)", bool(d["eval"].auroc_hard.notna().all()) and len(d["eval"]) == 11),
]
chk = pd.DataFrame([dict(criterion=c, result="PASS" if ok else "FAIL") for c, ok in checks])
S.table(chk, "acceptance-checklist"); print(chk.to_string(index=False))
head = pd.DataFrame(S.summary, columns=["quantity", "value"])
S.table(head, "headline-summary"); print(head.to_string(index=False))
S.note("acceptance", f"{int((chk.result == 'PASS').sum())}/{len(chk)} PASS")
S.digest("Part 1 - GeomHerd on the CWS market (phase2 re-run)",
         [f"positives {len(cls['positives'])} ramp children, controls 30 cal + 30 test at kappa = 0.5; Tw = 100, dt = 10, w0 = 0.5, alpha = 0.5, exact-LP W1"])
S.write_captions("Part 1")
print("\nimages_for_ppt now holds:", sorted(p.name for p in IMG.glob("p1_*")))""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "part1_geomherd_cws.ipynb"
nbf.write(nb, out)
print("wrote", out)
