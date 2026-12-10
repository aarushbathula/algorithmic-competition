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
