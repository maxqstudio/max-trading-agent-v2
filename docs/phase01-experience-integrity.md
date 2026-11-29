# Phase 01: Experience integrity

Baseline: `66f47a4a66a608a14adb1e357436f66ff5709102`. Fetched main had no subsequent changes, open issues or open PRs. Plan and acceptance: GitHub issue #33.

## Preflight findings

Reviewed README/default configuration, Experience Hub/storage, orchestrator entry/close/persistence paths, optimizer/pretrain and model selection, bandit/exit learners, risk sizing, bridge reconciliation, research/report/paper APIs, frontend research status and CI/test coverage. Existing components are retained.

Confirmed defects addressed here:
- Replaying history deleted prior BACKTEST experiences.
- Random trade UUIDs could produce repeated learning rows on reingestion.
- Related paper books and source outcomes consumed independent learning budgets.
- Entry configuration, feature schema, execution assumptions and model attribution were absent.
- Training selected mutable rows without an immutable dataset snapshot.

Other confirmed findings are reserved for later phases: backtester iterates symbols sequentially, parameter window also truncates final OOS, Monte Carlo resamples individual trades, and online adaptive policy state is outside the DL/ML promotion bundle. This PR does not establish portfolio simulation accuracy or profitability.

## Implementation

- Additive, repeatable SQLite migration adds opportunity ID, feature schema and provenance JSON. All legacy rows remain; unknown attribution/schema is explicit. Old unproven feature schemas are excluded from new datasets, not deleted. No snapshots or learning state are reset.
- Opportunity identity hashes logical symbol, strategy, side and UTC signal candle. Entry delay, execution source and exit policy do not create independent opportunities. Legacy entry-only records use minute-aligned entry time with `ingestion_only` attribution.
- Content identities ignore random trade UUIDs and ingestion clock. Exact retries are ignored; changed policy/configuration/data/outcome records remain append-only, linked by opportunity ID. Replay input hashes describe M1 OHLC data and slippage assumptions.
- Entry provenance travels through paper/shadow positions and broker order tracking, including restart serialization. It captures config snapshot/hash, feature schema, model component attribution and execution specification. Confirmed broker closures add execution attribution. Demo, real, simulator, paper, shadow and historical replay environments remain distinct.
- Each opportunity spends at most its largest source trust weight, split proportionally among related outcomes. A cutoff-anchored exponential decay is applied; when broker evidence exists, virtual weight mass is capped against broker mass. Defaults retain source trusts 1/.85/.85/.30, with a configurable virtual/broker cap of 1. This cap is a conservative research assumption, not an empirically optimal ratio.
- Persist exact selected rows, ordered feature names, labels, weights, cutoff, configuration and algorithm version in a content-addressed dataset manifest. `Database.load_learning_dataset(id)` and `dataset_arrays(payload)` restore the exact training inputs even after more ingestion/configuration changes. Dry runs do not write manifests or replay experiences.
- Research/evolution results and `/api/research` experience status expose dataset ID, source mass/count/label balance, virtual scaling, sample ESS, opportunity ESS and standardized feature mean shift against broker features. ESS is a weighting diagnostic, not a statistical independence guarantee. Shift is descriptive; it does not automatically change policy.

## Evidence and benchmark

Synthetic integrity checks (not profitability benchmarks):

| Scenario | Baseline behavior | Phase 01 assertion |
|---|---|---|
| Four related paper outcomes, trust .85 each | 3.40 total nominal mass | At most .85 before additional age decay |
| Reingest identical replay with new UUID | Replay replaces historical set | One stored outcome; previous history retained |
| Different outcome/policy on same setup | Replay can overwrite prior result | Both preserved, one opportunity budget |
| Many independent virtual samples + broker samples | Virtual mass unbounded relative to broker | Virtual mass <= configured multiple of broker mass |
| New data/config after training | No exact archived dataset | Stored arrays reproduce byte-equivalent numeric values |
| Unknown legacy feature schema | Accepted by shape | Preserved but excluded until schema proven |

Regression coverage: retries/restarts, replay history retention, related sources/books, configurable weighting and source mass cap, recency and distribution diagnostics, frozen entry attribution, future outcomes and incompatible schemas, nonfinite inputs, empty datasets, deterministic dry runs, repeated legacy migration, atomic journal/experience failure rollback, and very old history decay. Existing simulator E2E, promotion, rollback, safety and bridge tests are retained.

Verification results and immutable commit/CI references are recorded in the PR. Frontend production build passed. MQL5 source/protocol is unchanged. Compiled an isolated temporary copy with installed MetaEditor64: PASS, 0 errors and 0 warnings (3426 ms). The copy was not installed or attached to a terminal. Actual broker runtime verification is NOT VERIFIED; no terminal process was running.

## Limits and risks

- No positive net expectancy or optimal source weights demonstrated: INSUFFICIENT EVIDENCE. Weight sensitivity must be compared on later validation/forward periods before claiming an improvement.
- One opportunity groups the same strategy/symbol/direction/signal candle. Different strategies and neighboring candles can still be correlated; group ESS does not remove that dependence.
- Legacy schema/configuration cannot be reconstructed reliably. Exclusion may reduce eligible samples until new attributed experience accumulates.
- Broker environment/specification and position execution are captured; the existing protocol supplies no account/server identity. Attribution across multiple broker accounts requires a later protocol extension.
- Manifest rows retain full provenance/config snapshots and will increase disk use. No automatic pruning is introduced. Per-source selection remains bounded at 4,000 recent rows; manifests document the exact selection.
- Online RL exactly-once updates and complete adaptive policy rollback require phases 02/05. Atomic failure tests cover journal/experience writes; abrupt OS/power-loss fault injection is NOT VERIFIED.
- No terminal/account settings were changed. No live-money authorization or model promotion occurred.

Acceptance: implementation and automated integrity checks are reviewable in the phase PR. Real-data weighting optimality, broker runtime and later-phase learning/profitability criteria are not claimed. Owner authorization is required before merge.
