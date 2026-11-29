# Phase 03 — chronological portfolio backtester

Baseline: `main` at `80ffb5e5edb437dde23c2a712bfb5783893e1189` (Owner-authorized merge of accepted PR #36). Post-merge [CI](https://github.com/maxqstudio/max-trading-agent-v2/actions/runs/46249913465) passed all three jobs. Plan and acceptance contract: [Issue #38](https://github.com/maxqstudio/max-trading-agent-v2/issues/38).

## Objective and verified gaps

`CausalBacktester.run` iterates symbols sequentially and carries equity from one entire symbol history into the next. Its lot reporting and fixed lifecycle also differ from execution replay. Phase 02 improved deterministic quote replay and candidate isolation but explicitly used independent per-symbol accounts, passing an empty position list into risk authorization. Both gaps were confirmed in the merged source, rather than inferred from audit history.

This change adds an offline shared-account evaluator. It reuses `HistoricalRLReplay._scan`, `_open`, `_advance`, `ReplayPolicies`, `PortfolioRiskManager`, market shields and the transactional replay store. It adds no strategy, AI model, broker dispatch or promotion path.

## Timeline and execution

`PortfolioMarket` groups all symbols at one UTC timestamp into an atomic checkpoint:

1. Realize completed M1 intervals, with the existing stop-before-target and adverse-gap logic.
2. Observe current opening quotes / bid-ask ticks and execute already-pending exit actions.
3. Mark shared net liquidation equity and enforce portfolio safety.
4. Scan completed bars, admit signals and reserve pending risk/margin.
5. Fill admitted orders at the current observed opening quote, rechecking risk, margin and shields.

An M1 interval cannot release capital until its end. Its outcome cannot fund another symbol's earlier opening fill. The previous bar closes at exactly the next bar's open; decisions at that boundary can use the completed previous bar. Deterministic symbol ordering arbitrates simultaneous scarce-capital opportunities. This tie-break is an execution assumption, not a claim about exchange priority.

For repeated ticks at the same millisecond, management observes the sequence; newly admitted entries use the last observed quote, never an earlier price from that batch. Historical tick priority and completed-bar lookup reuse Phase 02. M1 opening observations defer new Q-policy decisions to the completed observation cadence. Every event in the persisted ledger has a monotonic observation timestamp.

Existing normal and adaptive Hit & Run selected policies use the same account. Unselected counterfactual books remain available in the artifact ledger; their P&L never enters account equity or portfolio metrics. Fixed-value Hit & Run and combined training under Issue #37 are **not implemented**. The selected-position account interface accepts the existing style attribution and can later host validated bracket policies without a second account/execution engine.

## Shared account and authorization

- Shared balance, net liquidation equity, used/free margin, UTC daily baseline, loss cooldown and persistent portfolio kill status.
- Partial closes settle cash once; final closure settles only the remainder. Net liquidation marks include remaining estimated exit friction, conservatively reserving round-trip commission.
- Existing maximum positions, symbol stacking, USD-position correlation cap, spread/ATR, cost/risk, individual authorized budget and broker stop/volume guards run with all selected positions **and pending reservations**.
- Additional configurable total open/pending stop-risk budget and margin utilization limit. Stop risk is a pre-execution estimate; gap/slippage losses can exceed it. No trade volume is rounded upward by this adapter.
- Broker tick grid and volume step are checked after planning. Infeasible orders are rejected; they do not become reference trades.
- Pending market instructions reserve risk/margin, expire under existing TTL and are reauthorized at fill. This models existing market commands, not a synthetic exchange limit-order book.
- Stale marks on an open instrument block new portfolio admissions. A safety close requested during a missing feed waits for a new observed price instead of filling at a stale or retrospectively observed candle opening price.
- Daily drawdown locks entries for the UTC day and requests liquidation. Portfolio maximum drawdown, insufficient equity for margin or a configured operator research kill timestamp persist a kill across checkpoints/restarts. These artifact controls do not read or modify the active agent's kill-switch file.

The existing risk manager's USD cap is a conservative count cap, not an estimated covariance or currency delta model. Floating drawdown is measured on observed net liquidation marks; realized drawdown uses cash balance including partial settlements. Neither is advertised as exact intrabar portfolio drawdown from M1 candles. Reported excursions are explicitly **mark-based**.

## Cost and stress assumptions

`PortfolioAssumptions` is an immutable run snapshot with strict unknown-field/nonfinite validation. Every symbol needs explicit **account-currency margin per lot**. Example values in `config/portfolio_research.example.json` are research estimates, not broker-certified margin/leverage or currency conversions. Unknown dynamic symbols also need `--specs-json`; there is no fallback to XAUUSD specifications.

The engine supports recorded bid/ask spread, broker commission, deterministic adverse slippage with bounded jitter, session cost multipliers, deterministic broker rejection and optional prorated per-lot/day swap cost. Slippage/rejection draws are keyed by seed, symbol/opportunity and timestamp; restarts do not consume a different RNG stream. Swap defaults to zero and does not claim broker-specific triple-rollover accuracy. Supply appropriate estimates for overnight research. News uses a frozen supplied calendar; absent historical events are not fabricated.

A boundary regression proved that the first adapter admitted margin against basic exit slippage before installing the stressed exit estimate. The correction installs both entry/exit slippage estimates before calculating shared equity, margin and aggregate risk. `portfolio-v2` changes run identity so earlier development artifacts remain intact and cannot silently resume under the corrected assumptions.

`block_bootstrap_stress` resamples whole market day/session blocks across symbols, optionally retaining multiple adjacent blocks using circular moving blocks. It retains within-block loss ordering and cross-symbol clusters. Cost multiplier stresses recorded friction. It reports actual block count; empty evidence produces null metrics. A one-day dataset still has one independent market block, regardless of Monte Carlo iteration count.

Bootstrap uses fixed cash outcomes, not a new quote-path execution simulation or a statistical guarantee. Run the portfolio engine itself with changed spread/slippage/session assumptions to investigate changed authorization and execution. Observed blocks can contain different volatility regimes; this does not synthesize unseen regimes. Long-range correlation beyond block length and precise tick execution from OHLC remain unverified.

## Usage and reproducibility

```powershell
.venv/Scripts/python.exe scripts/backtest_portfolio.py `
  --source-db data/max_agent.db `
  --artifacts data/portfolio_replay.db `
  --assumptions-json config/portfolio_research.example.json `
  --from-utc 2026-11-25T07:00:00Z --to-utc 2026-11-25T11:00:00Z `
  --max-bars 240 --compare
```

Source and optional Phase 02 policy DBs open using SQLite `mode=ro`. Artifact output cannot target either input or the configured agent DB; the existing replay store additionally refuses databases containing agent/history tables. No data migration, deletion or active snapshot write is required.

Optional `--policy-db` plus `--policy-run` compare a completed Phase 02 candidate and its initial baseline, frozen on a later period with the same training config. Overlapping training/evaluation periods are rejected. `--ticks-json` and `--specs-json` provide explicit historical quotes/broker specs. There are no implicit terminal calls or inferred timestamps.

Run identity hashes original/stressed data, event timeline, complete configuration, costs/margin assumptions, news, seed, runtime versions, feature/exit schemas and frozen policy snapshot. Cursor, account, reservations, spread/shock buffers, policy and event ledger commit atomically. Repeated run IDs resume rather than append duplicate evidence. Equity observations live in the event ledger rather than an ever-growing checkpoint array.

## Benchmark evidence

The checked-in `phase03-smoke-evidence.json` uses the **unchanged Phase 02 validation window**, 25 Nov 2026 07:00–11:00 UTC, 240 M1 bars each for four symbols, seed 42, original config and accepted candidate trained on 24 Nov. No reward, parameter or validation-window tuning was performed to improve the result. Static example margin assumptions are explicit; actual broker tick/margin archives were unavailable.

| Evaluation | Trades | Net virtual P&L | Expectancy R/trade | Average P&L/trade | Estimated costs |
|---|---:|---:|---:|---:|---:|
| Phase 02 independent baseline | 11 | -364.85 | -0.7739 | -33.17 | 57.34 |
| Phase 02 independent candidate | 10 | -356.45 | -0.8330 | -35.65 | 50.86 |
| Shared portfolio baseline | 10 | -311.59 | -0.7272 | -31.16 | 45.64 |
| Shared portfolio candidate | 8 | -280.58 | -0.8221 | -35.07 | 33.54 |

The legacy sequential comparator produces 21 trades, net -586.11, expectancy -0.5728 R/trade and 5.9398% reported drawdown. Its -5.8608% return and reported commission use legacy sizing/metrics. It differs in policy/lifecycle, inference defaults and costs, so this is a **diagnostic engine comparison, not an isolated causal ablation or superiority claim**.

Shared baseline peak concurrency is 2, peak estimated margin 890; candidate 1 and 320. Shared floating drawdown is 3.1159% / 3.0474%. Daily drawdown is an observed enforcement threshold, not a guaranteed maximum. Broker USD correlation blocks and a shared daily lockout explain part of the changed trade set. Candidate Hit & Run selection and variable authorized risk also change exposure. Both candidates lose money; lower aggregate loss with fewer trades does not demonstrate a better policy. Bootstrap covers only one market day: **profitability and robustness remain INSUFFICIENT_EVIDENCE**.

Original `phase02-smoke-evidence.json` and `phase02-hardening-evidence.json` remain unchanged, including negative validation results. Current evidence records initial risk, costs, configuration/policy/data hashes, block counts, rejection reasons and unretuned comparisons.

## Validation and acceptance boundary

Regression coverage includes concurrent positions, pending budget/correlation/slot reservations, margin rejection, monotonic events, future-candle mutation, deterministic manifests/input order, partial/final cash reconciliation, unknown margin rejection, session stress/rejection/swap arithmetic, TTL expiry, frozen policies, restart equality, real process termination/recovery, dynamic broker symbols, repeated-millisecond tick handling, aggregate daily drawdown and waiting for fresh quotes after disconnect. The CLI E2E asserts an unchanged source DB dump and forbids input/output collisions. Existing Phase 02 tests retain stop-first/gap, individual min-lot budgets, news, masked transitions, isolation and transactional crash checks.

Status at publication is recorded in the linked PR and Issue #38. MQL5 source is unchanged; MT5 broker runtime and real tick archive execution are **NOT VERIFIED**. No broker account was accessed, no orders dispatched, no policy promoted and no real-money flag changed.

**Remaining integration limitation:** this release is the offline research CLI and reusable portfolio evaluator. Dashboard Training Ground / optimizer keep the legacy backtester until a separately reviewed integration handles its DL/ML/meta-sample contracts and validated margin data. The new evaluator reuses Phase 02's neutral ML sizing and no DL/ML/LLM inference, explicitly recorded in its manifest. It does not silently claim the active Champion Gate now uses portfolio evidence. Automatic adoption is not authorized by this PR. Broader sample/regime evidence and independent review remain necessary before technical acceptance or promotion.
