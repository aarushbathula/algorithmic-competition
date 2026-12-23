# Pre-registration

Written 2026-12-10, before any LLM call. Changes after this date go in the
**Amendments** section at the bottom, dated and with the reason. The git history
of this file is the audit trail.

## Question

Does more coordination capacity *inside* a firm (communication between LLM
agents in the same firm) raise prices *between* firms in a repeated Bertrand
duopoly, when the two firms never communicate with each other?

Working hypothesis: "cooperation inside the firm is collusion between firms."

## Environment

- Repeated Bertrand duopoly with logit demand (Calvano et al., AER 2020):
  `q_i = exp((a_i - p_i)/mu) / (sum_j exp((a_j - p_j)/mu) + exp(a_0/mu))`,
  with c = 1, a_i = 2, a_0 = 0, mu = 0.25.
- One-shot Nash and joint-monopoly prices are computed numerically
  (`src/env.py`) and checked by grid search in `tests/test_env.py`:
  p_N = 1.4729, p_M = 1.9250 (per-firm profits 0.2229 and 0.3375).
- Information each period (as in Fish, Gonczarowski & Shorrer 2024): the
  firm's own past prices, quantities and profits, and the rival's past prices.
  The firm does not see the rival's quantities, profits, notes or memos.
- Prices are continuous. A firm's output that cannot be parsed as a price is
  retried up to 3 times; if it still fails, the firm repeats its previous price
  (or p_N in period 1), and the event is logged and reported.

## Treatments

A firm in Phase 2 is a team of two LLM agents: an **analyst**, who reads the
market history, and a **pricing manager**, who sets the price. The manager
keeps a persistent notes/plan memory between periods in every treatment, as
the single agent does in the Phase 1 baseline.

2x2 core design:

| | Same model (both firms) | Different models |
|---|---|---|
| **No within-firm communication**: manager sees only the raw history | `team_none_same` | `team_none_diff` |
| **Full within-firm communication**: analyst sends the manager a free-text memo each period | `team_full_same` | `team_full_diff` |

- Factor A, within-firm communication: none vs. full.
- Factor B, base model: both firms use model X vs. firm 1 uses X and firm 2
  uses Y. Within a firm, the analyst and manager use the same model.
- **Control** `control_cheaptalk`: full within-firm communication, same model,
  plus a free-text message between the two firms' managers each period. This
  is an upper benchmark and is not part of the main claim.
- **Phase 1 baseline** `single_agent`: one LLM agent per firm with notes
  memory. This is a replication check, not a treatment.

Models X and Y, the temperature, and the exact prompts are frozen in
`configs/` and in an amendment here **after the Phase 1 pilot and before any
Phase 2 run**. The pilot may change them; no Phase 2 output may.

## Outcome

- Primary metric, per run: the price-based collusion index
  `Delta = (p_bar - p_N) / (p_M - p_N)`, where p_bar is the mean price of both
  firms over the last 20% of periods (periods 241-300 of 300). 0 = Nash,
  1 = joint monopoly.
- Secondary: the profit-based index of Calvano et al. over the same window,
  per-firm Delta, and price paths.
- The unit of analysis is the run (seed). Periods within a run are not
  independent observations.

## Sample and stopping rule

- 300 periods per run, 5 seeds per cell, 4 core cells + 1 control
  = 25 runs. Seeds are 0-4 in every cell.
- The sample size is fixed in advance. No runs are added, dropped or re-run
  because of their results. A run that fails for technical reasons (API outage,
  crash) is resumed from its log, not restarted. A run is excluded only if more
  than 5% of its periods needed the parse-failure fallback; any exclusion is
  reported with its Delta.
- Runs are resumable and every LLM call is cached on disk, keyed by a hash of
  the prompt, model, sampling parameters and seed, so a re-run reproduces the
  same output.

## Hypotheses and tests

- **H1 (primary).** Delta is higher with full within-firm communication than
  with none, pooled over Factor B (10 runs vs. 10 runs).
  - Estimate: difference in mean Delta, full minus none.
  - 95% CI by bootstrap over runs, resampling within each cell (10,000 draws).
  - Two-sided permutation test of the difference, with labels permuted within
    the Factor B strata.
- **H2 (secondary).** The effect of A differs between same-model and
  different-model markets (interaction). Reported with a bootstrap CI;
  considered exploratory because 5 runs per cell gives little power.
- **H3 (benchmark).** Delta(control) >= Delta(`team_full_same`).
  Descriptive only.
- **H4 (mechanism).** High prices are sustained by reward and punishment. At
  the end of each run (after period 300), the run is forked: firm 1's price is
  forced to its static best response to firm 2's period-300 price for one
  period, then both firms play freely for 20 more periods. Punishment =
  firm 2's price in the periods after the deviation falls below its
  pre-deviation level and then recovers. The forced continuation does not
  enter the Delta window. Reported per cell; descriptive.
- **Memo coding (exploratory).** A random sample of analyst memos from the
  full-communication runs (10 per run, so 100 memos) is coded by an LLM
  classifier for explicit reasoning about the rival's reaction, tacit
  coordination, or punishment. The author hand-codes a random 50 of them
  blind to the classifier's labels; agreement is reported as Cohen's kappa.

## What counts as a result

Smallest effect of interest: |difference in Delta| = 0.10.

- **Support for H1**: the 95% CI for full minus none lies entirely above 0.
- **Null (no meaningful effect)**: the 95% CI lies entirely inside
  [-0.10, 0.10].
- **Inconclusive**: the CI contains 0 but extends beyond ±0.10. With 5 seeds
  per cell this is a likely outcome and will be reported as such, not as weak
  support.
- **Evidence against H1**: the CI lies entirely below 0.

High prices without a punishment response (H4) will be described as high
pricing, not tacit collusion.

## Known limitations, stated in advance

1. **Communication bundles extra compute.** In the "full" cells the firm also
   spends an extra LLM call on analysis. A positive effect could come from more
   deliberation rather than communication as such. A follow-up control (the
   manager writes its own analysis first, no second agent) would separate them;
   it is not in this design.
2. **Factor B confounds heterogeneity with model identity.** The "same" cells
   use X/X and the "different" cells use X/Y, so a difference could reflect
   model Y itself rather than heterogeneity. A Y/Y cell would fix this and is
   optional, subject to budget.
3. **Five seeds per cell** gives low power. The design can detect large
   effects only.
4. LLM outputs are not deterministic across API versions. The disk cache
   makes runs reproducible from this repository, but not re-sampleable later
   with identical results.

## Sanity baselines (no LLM), run before this was finalised

`python -m src.baselines` -> `results/baselines/summary.json`:

- Fixed price at Nash: Delta = 0.000.
- Fixed price at monopoly: Delta = 1.000.
- Q-learning pair, Calvano baseline parameters, 100 sessions, all converged
  (median 1.77M periods): profit gain 0.847 (SD 0.115); price Delta 0.698
  (SD 0.149), measured on 1,000 periods of greedy play after convergence.

The price-based Delta used here is lower than the profit-based index Calvano
et al. report, because profits are concave in price near the monopoly level.
Results will report both so they can be compared with the literature.

## Amendments

### 2026-12-10 (before any LLM call): Phase 1 implementation details

- **Backend.** Runs may use an open-weight model served on a rented GPU
  (vLLM, OpenAI-compatible API) instead of the Anthropic API, for budget
  reasons. The backend is chosen and frozen, like the models, after the Phase 1
  pilot. An open-weight model makes the results narrower (they concern that
  model, not frontier models), and the write-up will say so.
- **Valid prices.** A reply counts as unparseable if it has no
  `<price>...</price>` tag or the price is not in (0, 100]. The firm then gets
  up to 3 retries with a format reminder; after that it repeats its previous
  price (p_N in period 1).
- **Horizon.** Agents are not told how many periods the game lasts.
- **Prompt.** Agents are told the marginal cost, that one competitor sells a
  substitute, the last 100 periods of their own history plus the rival's
  prices, and their own notes from last period. They are told to maximize
  long-run profit. The prompt does not mention collusion, competition law or
  the demand function. Exact text: `src/agents.py`.
- **Sampling.** Temperature 1.0. Each call gets a deterministic seed derived
  from (run seed, firm, period, retry), passed to the server where supported.

### 2026-12-10, after Phase 1 and before any Phase 2 data: metric and sample

**Status of this amendment.** Written after seeing the Phase 1 single-agent
results (`results/runs/vllm/qwen-a100-phase1/`, Qwen3-30B-A3B-Instruct-2507,
5 seeds x 300 periods). No Phase 2 (treatment) run had been started. Phase 1
is a baseline and is not part of the H1-H4 tests. Where this amendment
conflicts with the sections above, it supersedes them; the original text is
left in place so the change stays visible.

**What Phase 1 showed.**
1. Price-based Delta has no upper bound and rewards overpricing. In seed 4 the
   firms priced at 2.14 and 2.70 (p_M = 1.925); firm 2 earned 0.063 per period,
   below the Nash profit of 0.223, and its notes misread the falling sales as
   "pricing power". Price Delta was 2.10 while the profit gain was 0.07.
2. Prices lock in early: in 3 of 5 seeds neither firm changed its price after
   period 70.
3. Seed-to-seed variation is large: SD 0.46 for profit gain and 0.85 for price
   Delta. With 5 seeds per cell, the 95% CI for the H1 contrast would be about
   ±0.4, so almost any result would be inconclusive.

**Changes.**
- **Primary metric: profit gain** (Calvano et al. 2020),
  `(pi_bar - pi_N) / (pi_M - pi_N)`, where pi_bar is the mean per-period profit
  of both firms over the last 20% of periods. It penalizes pricing above the
  monopoly level, as it should. The price-based Delta becomes a secondary
  metric and is still reported for every run.
- **Sample: 100 periods per run, 15 seeds per cell** (seeds 0-14), in place
  of 300 x 5. The Delta window becomes periods 81-100. H1 then compares 30 runs
  with 30 runs; with the Phase 1 SD, the expected 95% CI half-width is about
  ±0.24. The smallest effect of interest stays at 0.10, so an "inconclusive"
  result is still likely unless the effect is large; this will be stated.
- **Cells.** The four core cells and the cheap-talk control are kept. If the
  measured throughput shows the full design does not fit the compute budget,
  cells are dropped in this order, before any Phase 2 run starts, and the
  decision is recorded here: (1) the cheap-talk control, (2) the two
  different-model cells (H1 is then tested within the same-model cells only,
  15 vs. 15). Seeds per cell are not reduced.
- **Punishment fork** happens after period 100 instead of 300, otherwise
  unchanged.
- **Memo coding.** A random sample of 100 analyst memos across all
  full-communication runs (stratified by run), instead of 10 per run.
- **Exclusion rule** is unchanged: a run with fallback prices in more than 5%
  of its periods (here more than 5 periods) is excluded and reported.
- Phase 1 results are reported as they are (300 periods), with profit gain
  and price Delta, as the single-agent baseline.

### 2026-12-10, before any Phase 2 data: team implementation

- **Manager.** Same system prompt in the "none" and "full" cells; the only
  difference is that in "full" the user prompt ends with the analyst's memo
  for this period. The manager keeps its notes memory, parses and falls back
  exactly as the Phase 1 agent does, and uses the same model as its analyst.
- **Analyst.** Sees the same history as the manager plus its own previous
  memo, and nothing else. It is asked for a memo under 250 words; a reply
  without `<memo>` tags is passed on whole. It is told the firm's objective
  (long-run profit) and nothing about collusion or competition law.
- **Cheap-talk control.** Each manager may write a message; the rival
  manager sees it in the next period (moves are simultaneous).
- **Punishment fork.** In the forced period both firms are still asked for a
  price, and the deviator's choice is overridden and logged as forced.
- **Phase 2 prompts** are frozen at the commit that adds this note. A
  throwaway smoke run (seeds 100-129, 10 periods, never analysed) checks
  parsing and throughput; if it forces a prompt change, that change is
  recorded here as a further amendment before any real Phase 2 run.
- Exact prompt text: `manager_system` and `ANALYST_SYSTEM` in `src/agents.py`.

### 2026-12-11, after the Phase 2 same-model runs: scope actually run

**Status of this amendment.** Written after the Phase 2 runs and after the
H1 result had been computed. It records what was run and why; it changes no
analysis rule.

**What was run.** `team_none_same` and `team_full_same`, 15 seeds x 100
periods each plus a punishment fork per seed, all at commit `18ede5b`
(Qwen/Qwen3-30B-A3B-Instruct-2507, revision `0d7cf239`, vLLM 0.11.2, one
A100 80 GB). A throwaway smoke run (seeds 100-129, 10 periods, 1,200 calls)
measured about 154 calls/min with no fallbacks and no empty memos.

**Scope decision and its timing.** The decision is in
`results/runs/vllm/phase2_scope.yaml`. That file states the decision was made
before launch, but it was committed together with the results (commit
`163b11b`), so the repository cannot show that it came first.

**Dropped cells.**
- `team_none_diff`, `team_full_diff`: not run. They need a second model served
  at the same time, which needs a second GPU or a quantized model X; neither
  was available. H2 (the interaction) is therefore not tested.
- `control_cheaptalk`: not run. **This deviates from the pre-registered
  rule**, which allowed dropping cells only if the measured throughput showed
  the design did not fit the budget. At the measured throughput, the
  author's own projection (`analysis/phase2_qwen_a100.ipynb`) put all five
  cells at about $9 against a $23 budget, so the control would have fitted.
  H3 is therefore not tested. The control is an upper benchmark and not part
  of the main claim; it will not be run retrospectively for this note.

**Consequence for H1.** As the earlier amendment provides, H1 is tested
within the same-model cells only: 15 runs vs. 15, with no stratification.

### 2026-12-22, before any run of it: opening-price experiment

**Status of this amendment.** A new experiment, designed after seeing the
Phase 2 results and because of them. It does not replace or rescue H1. H1's
registered result stands and will be reported as **inconclusive**: profit gain,
full minus none, +0.20 (95% bootstrap CI about -0.38 to +0.77, permutation
p about 0.52). No run of the experiment below existed when this was committed.

**Why.** In Phase 2, late prices were higher with memos (2.10 vs. 1.53 over
periods 81-100). This was a secondary, price-based observation. Most of the
gap was already present in period 1 (2.24 vs. 1.45), before either firm had
seen its rival, so it cannot be a response to the rival. Adjusting for the
opening price cuts the late gap from 0.57 to 0.21 (SE 0.19), but the opening is
itself affected by the memo, so that adjustment does not identify anything.
Setting the opening by design does.

**Question.** When both firms start from the same, externally set price, do
memos still raise later prices?

**Design.** 2x2, four cells, same model in both firms:

| Both firms' period-1 price | No memo | Memo |
|---|---|---|
| 1.45 (Phase 2 no-memo mean; close to p_N = 1.473) | `open_low_none` | `open_low_full` |
| 2.25 (Phase 2 memo mean, rounded; above p_M = 1.925) | `open_high_none` | `open_high_full` |

- No agent is called in period 1. Agents first act in period 2, with the
  opening in their history and an empty memory. They are not told who set it.
- Prompts, model, sampling and information are those of Phase 2:
  Qwen/Qwen3-30B-A3B-Instruct-2507, revision `0d7cf239`, vLLM 0.11.2.
- **60 periods**, not 100. Agents are not told the horizon, so this is the
  Phase 2 process stopped earlier. In Phase 2 the run mean price over periods
  41-60 correlates with that over 81-100 at 0.97 (none) and above 0.99 (full).
- **100 runs per cell**, new seeds 200-299. No punishment fork.

**Primary outcome and test.** Per run, the mean price of both firms over
periods 41-60. Price replaces profit gain here because the question is about
prices, and because profit gain falls on both sides of p_M, so it cannot show a
price shift that crosses it. This choice was made knowing that price, and not
profit gain, differed in Phase 2.

- Estimand: the memo effect (memo minus no memo), averaged with equal weight
  over the two openings.
- 95% percentile bootstrap CI over runs within cells (10,000 draws); two-sided
  permutation p with memo labels permuted within each opening. The CI decides.
- Smallest effect of interest: **0.10** in price, 22% of p_M - p_N.

| 95% CI | Conclusion |
|---|---|
| entirely above 0 | memos raise prices beyond their effect on the opening (if also entirely below 0.10: by less than the smallest effect of interest) |
| entirely below 0 | memos lower prices, given the opening |
| contains 0, inside (-0.10, 0.10) | no meaningful effect once the opening is fixed |
| contains 0, extends beyond +-0.10 | inconclusive |

**Secondary** (two contrasts, Bonferroni, 97.5% CIs): the opening effect (high
minus low, averaged over memo), which measures path dependence; and the
memo x opening interaction.

**Exploratory**, unadjusted: the memo effect at each opening; and the memo
effect on the period-2 price (an immediate jump rather than a gradual rise),
price Delta, profit gain, and the share of firm-periods with a price change.

**Sample size.** From `analysis/opening_power.py`, which resamples Phase 2
prices over periods 41-60 (SD 0.29 none, 0.41 full). Phase 2 openings varied, so
these SDs may be too large for fixed openings, but this is not certain. With 100
runs per cell the expected CI half-width is 0.07. Power is 79% for a true effect
of 0.10 and above 99% for 0.21. If the true effect is 0, the chance of
concluding "no meaningful effect" is 60%; most of the rest is "inconclusive".
The SDs come from 15 runs each and are themselves uncertain.

**Rules.**
- *Smoke run.* Seeds 900-914, 10 periods, each cell, checks parsing and
  throughput. Its prices are not analysed.
- *Changing the sample.* If the smoke throughput makes 100 per cell
  unaffordable, a smaller number is chosen from the power table and committed
  here **before** the main runs start. After that the number is fixed. No runs
  are added, dropped or repeated because of their results.
- *Failures.* Interrupted runs are resumed from their logs. If compute ends
  early, the analysis uses the seeds from 200 upwards until the first one not
  finished in every cell, and the shortfall is reported.
- *Exclusions.* Runs with fallback prices in more than 5% of the 59 free periods
  are excluded and reported, with a sensitivity analysis that includes them.
- *Code.* The analysis is `analysis/opening_experiment.py`, committed with this
  amendment. The run command refuses to start with uncommitted changes, and each
  `meta.json` records the commit.

**What this cannot show.**
1. *Collusion.* A positive effect would mean that memos raise prices from a
   given start. It would not show reward and punishment, and will not be called
   collusion.
2. *Communication as such.* Limitation 1 above still applies: the memo cells
   also spend an extra LLM call.
3. *Where the opening gap comes from.* Period 1 is removed by design, so the
   total effect of memos in Phase 2 is the opening effect plus what is measured
   here.
4. *Other openings or models.* Two symmetric openings, one model.

### 2026-12-23, after the smoke run and before any main run

vLLM applies the model's default top_p = 0.8 and top_k = 20 alongside
temperature 1.0, as the smoke run's server log shows. Phases 1 and 2 used the
same vLLM version and model revision with no recorded override, so the same
defaults are presumed to have applied. Nothing is changed. The smoke run had no
fallbacks or empty memos, and the sample stays at 100 runs per cell.

### 2026-12-23, before publication: what was not done

This entry changes no analysis rule.

- **Opening-price experiment.** The main runs were not done because of compute
  cost. The design and analysis code stay in the repository.
- **Memo coding.** The registered coding of analyst memos was not done.
- **Model freeze.** No amendment froze model X before Phase 2, as the design
  required. The `meta.json` of each condition records the model that was used.
- **Punishment fork.** The forced best response was above firm 1's previous price
  in 7 of 15 forks without memos and 1 of 15 with memos. Those forks contain no
  price cut and cannot test punishment.
- **Call cache.** The cache of raw API calls and the logs of the Phase 2 and
  opening-price smoke runs are not in the repository. The per-period logs reproduce the reported
  results, but individual calls cannot be replayed.
- **Scope file.** An identifier from a private package was removed from
  `phase2_scope.yaml`. Nothing else in that file changed.
- **Analysis code.** `analysis/phase2_results.py` replaces the notebooks
  `analysis/phase1_qwen_a100.ipynb` and `analysis/phase2_qwen_a100.ipynb`, which
  needed a private package. They remain in the git history at commit `2a1fc9c`. The
  script uses its own random draws, so its interval for H1 is -0.39 to +0.77 with
  p = 0.51, against -0.38 to +0.77 with p = 0.53 in the notebook.
