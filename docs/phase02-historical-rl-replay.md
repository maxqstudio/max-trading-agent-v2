# Phase 02: Historical replay for adaptive policies

Baseline main: `5357e2f73154bab47249b32e26112c541d56d47d` after Owner-authorized merge of #34. Main CI [46244932066](https://github.com/maxqstudio/max-trading-agent-v2/actions/runs/46244932066) passed all 205 baseline tests, frontend build and secret scan. Local main was synchronized before creating `codex/phase02-historical-rl-replay`. Implementation plan and acceptance: issue #35; roadmap #33.

## Objective and implementation

Reduce cold start using deterministic historical observations while leaving active Champion execution isolated. Existing strategy classes, indicators/regime/HTF/day levels, risk manager, shields, profit lock, hitrun plans and all five adaptive learners are reused. No AI model or strategy was added.

`ReplayMarket` accepts historical bid/ask ticks in preference to candles for each symbol. Only bars completed at an observed tick are available to the scanner. With no ticks, an M1 interval has constant recorded spread, adverse entry/exit slippage, stop-first dual-touch handling and adverse gap fills. Decisions made at a candle close act on the following interval; a missing next quote beyond the configured order TTL rejects the pending entry; newly tightened stops do not retroactively protect that candle. These assumptions do not provide tick-level accuracy.

`HistoricalRLReplay` scans the existing quantitative suite and selects a strategy using the contextual bandit. Historical exploration observes risk-authorized raw setups before adaptive entry filters, so rejected-strategy filter buckets can continue acquiring outcomes. Frozen validation applies the existing adaptive filter rules, exit-style selector and hitrun tuner. Hard risk/shield gates remain enabled. Risk calculations use explicit broker specifications; dynamic symbols need supplied specifications. A strict actual risk-budget check additionally prevents the existing minimum-lot fallback from overspending its individual authorization in this replay path. The global live sizing issue remains Phase 06 work.

Accounts are independent per symbol and events are sorted by observation time. One selected/reference position per symbol affects that symbol's balance, daily drawdown and cooldown. Other exit-policy arms are explicitly counterfactual; their P&L does not enter reference account totals. This is a policy research environment, not the shared-margin portfolio backtester required in Phase 03. Margin, swap, partial broker fills, latency, economic-calendar completeness and portfolio correlation are not claimed to be modeled accurately.

## Learner audit

| Existing learner | Historical learning | Isolation and limitations |
|---|---|---|
| Contextual Thompson Bandit | One net-R outcome per completed normal-policy setup; seed/RNG state persisted | Strategy weighting/exploration uses the existing implementation; no active arms changed |
| Q-Learning Exit | Bellman updates from observed step transitions, masked next-action bootstrap; terminal has no bootstrap | Validated state/action/reward/next-state, times, eligibility, regime and execution costs are recorded; the legacy online final-trade update is retained |
| Exit Style Selector | Normal and configured hitrun outcome statistics on related opportunities | Existing sample/evidence requirements retained; exact snapshot/restore added |
| Hit & Run Tuner | Existing feasible stop/time arms are followed independently; net-money outcome recorded at close | Counterfactual arms are not account profits; `own_stop=false` uses the shared normal stop and configured default arm |
| Adaptive Entry Filters | HTF, session and Ichimoku bucket net-R outcomes from raw authorized setups | Existing sample/evidence requirements retained; frozen evaluation uses these rules |

No DL/ML/LLM inference is invoked in this offline raw-quant research path. The existing components remain intact. The Q state records DL alignment as unavailable/false, and risk sizing uses an explicitly declared neutral untrained ML input p=0.5. This is not an evaluation of the full hybrid AI stack; cohort attribution is Phase 04.

## Transitions and reward

Transitions contain discretized state, selected action, reward, next state, terminal status, current/next action eligibility, entry regime, observation times and incurred execution friction in initial-risk units. Decisions and masks precede execution. A later gap can invalidate a previously feasible modification; the request is not optimistically filled and an invalid-execution penalty is recorded. Broker minimum/step restrictions prevent invalid partial closes.

Reward is the change in net liquidation value divided by the initial authorized risk (including estimated commission), minus incremental adverse excursion, drawdown, elapsed exposure and invalid-execution penalties. Spread, commission, partial realizations and slippage enter net value; incurred friction is separately recorded once per entry/exit allocation, not repeatedly charged for every HOLD. Reward coefficients, Q discount, schemas, seed, configuration, initial learner snapshots, data hashes, news snapshot and broker assumptions are included in the immutable run manifest. Coefficients are research defaults, not proven optimums.

## Exactly-once persistence

`ReplayStore` requires a separate artifact database and refuses existing agent tables such as snapshots, experiences, trades and kv_state. Every step atomically commits its candidate policy state, RNG, open reference/counterfactual positions, pending decisions, account/shield state, cursor and transition/event ledger. Compare-and-swap cursor updates reject a stale/concurrent writer. SQL failure rolls back both state and ledger. A failed worker discards in-memory updates and reloads the committed checkpoint on retry. Reusing the same manifest/run ID returns the completed artifact without applying learning again.

The same sorted-key serialization/learner snapshot boundary is used on uninterrupted and restarted runs. A single-event batching stress test caught and fixed an early bug where dict ordering reassigned RNG draws after restart; version 2 separates these artifacts from earlier development checkpoints. Python/NumPy/Pydantic versions are recorded in the manifest, and unsupported training artifact versions are rejected by validation without deleting old artifacts. Deterministic regression compares complete events, final policy state and reports, including process exit/restart during an open episode. SQLite uses WAL and synchronous FULL. Actual power-loss/storage-failure durability remains NOT VERIFIED.

Historical updates target newly instantiated candidate learners only. No broker bridge or Champion promotion dependency exists in the engine. There is no deployment/import/promote command. Existing online learners continue to use their original live/paper persistence and final-trade learning paths; this phase audits but does not claim exactly-once online updates or full adaptive-state rollback. Those must be completed with Phase 05 governance before historical policies can become Champion.

## Operator use

Run from repository root:

```powershell
.venv/Scripts/python.exe scripts/replay_rl.py --source-db data/max_agent.db --artifacts data/rl_replay.db --from-utc 2026-11-24T07:00:00Z --to-utc 2026-11-24T11:00:00Z --max-bars 240
```

The JSON result contains `run_id`. To compare that complete candidate with its frozen initial baseline on a later period, substitute its ID:

```powershell
.venv/Scripts/python.exe scripts/replay_rl.py --source-db data/max_agent.db --artifacts data/rl_replay.db --mode VALIDATION --candidate-run <run_id> --from-utc 2026-11-25T07:00:00Z --to-utc 2026-11-25T11:00:00Z --max-bars 240
```

Dates require a timezone. Source bars are read with SQLite `mode=ro`; stored broker offset is converted to UTC. Validation must begin at/after the training dataset end, use the same configuration snapshot, and use a completed TRAIN artifact. Both peers use the same quotes, capital and cost assumptions; neither learner snapshot changes. Prior training samples are not validation trades. `--max-events` supports bounded training batches/resume; repeat the exact command to continue. This CLI is not wired to automatic retraining or the dashboard in this phase.

`--ticks-json` accepts a JSON object mapping symbols to arrays of explicit `timestamp_ms`, `bid`, `ask`, `spread_points`, `symbol` records. Missing timestamps and unknown bar contexts are rejected. `--specs-json` maps symbols to existing SymbolSpec fields. No guessed XAUUSD specification is used for unknown symbols. No automatic historical tick downloader or EA modification is introduced.

## Proof and benchmarks

Synthetic regression evidence: Bellman targets exclude ineligible actions; action masks cannot be defeated by very negative Q values; bad transitions fail; exact selector snapshot restore; deterministic retry/restart with open positions; checkpoint abort/CAS conflict; frozen validation/caller policy isolation; source DB unchanged; no execution/promote calls; min-lot individual budget; historical news gate; completed-bar visibility/tick priority; future-tail invariance; stop-first/gap handling; cost accounting; process exit/restart; and CLI later-period comparison.

Before Phase 02, the historical path supplied no persistent stepwise Q transition ledger. In the bounded stored-data smoke run (four symbols, 240 M1 bars each on 24 November 2026, 07:00-11:00 UTC), replay produced 19 normal/reference closed setups and 116 valid transitions; all five candidate learner states changed. Same-input retry produced the identical result without extra updates. [Machine-readable smoke evidence](phase02-smoke-evidence.json) records input hashes, run IDs, runtime versions and changed learners. These results use replay version 2 with canonical serialization. Training virtual net was approximately -$146.31 across independent accounts; it is in-sample and does not establish an edge.

On 25 November 2026, 07:00-11:00 UTC, the frozen baseline made 11 reference trades with approximately -$364.85 simulated net; the candidate made 10 trades with approximately -$356.45 simulated net. Candidate improvement was not demonstrated. No historical tick archive was available for this smoke test; all four symbols used M1 fallback and default/manual research broker assumptions. Actual fills, complete historical news coverage, statistical confidence and optimal weighting remain unverified. The result is INSUFFICIENT_EVIDENCE, not profitability PASS.

Final commit, test totals, CI URLs and any later limitations are recorded on the Phase 02 PR. Isolated compilation of the unchanged MQL source with installed MetaEditor64 passed: 0 errors, 0 warnings (4464 ms). No new MT5 runtime or broker-account verification is claimed.

## Acceptance status

- IMPLEMENTED / regression VERIFIED: deterministic offline replay, valid Q transitions and costs, five isolated learners, transactional candidate checkpoints, retry/concurrency protection, restart recovery, baseline/frozen validation comparison and no live execution/promotion path.
- PASS only where supported by test/build/CI results attached to the PR; existing tests are retained.
- NOT VERIFIED: real historical tick dataset execution, broker runtime, OS power-loss fault injection and complete online-policy rollback.
- INSUFFICIENT EVIDENCE: sustainable positive net expectancy, candidate superiority and empirical reward/weight optimality.
- Owner approval is required before any Phase 02 merge. Research artifacts do not authorize trading or promotion. Full portfolio simulation and broader promotion eligibility remain subsequent phases.

Files: `backend/evolution/{replay_market,replay_policies,replay_store,rl_replay,rl_exit_agent}.py`, `backend/engine/exit_selector.py`, `scripts/replay_rl.py`, `tests/test_rl_replay.py`, README, the smoke evidence JSON and this report. No historical experiences, active snapshots or online learning state are deleted or reset.
