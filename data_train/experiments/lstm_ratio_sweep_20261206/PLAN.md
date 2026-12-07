# LSTM synthetic ratio sweep

> Execution: inline, using Superpowers planning, TDD and verification. User explicitly authorized the offline experiment; no additional approval gate or system integration.

Goal: compare 0,15,20,25,30,35,40,45,50 percent synthetic windows relative to real train count, three seeds each; identify a validation Pareto knee only if supported.

Architecture: reuse the single-variable 32-unit residual LSTM, 360-minute lookback, 15/30/60-minute outputs and source preprocessing. Fixed MSE and optimizer. Changing loss weights/features in this sweep would confound the effect of synthetic ratio, so defer them.

Spec: accepted user request in this chat, 15–50% by 5%, 0% control, no integration. Research files remain separate under data_train; preserve all prior files and environments. No deletion, replacement, installation, database/hardware calls or Git mutations.

Protocol rulings before training:
- All 27 fits get 60 epochs, N_real examples per epoch from shuffled combined pool. This holds optimizer budgets equal and avoids stopping before the event behavior can be evaluated.
- Retain two checkpoints from each trajectory: lowest real-validation MAE, and lowest 0.5*(real MAE / real persistence MAE + synthetic MAE / synthetic persistence MAE). Both criteria fixed before observing results. Main sweep uses balanced checkpoints; normal-only checkpoints are a diagnostic control. No change of loss weights.
- Same synthetic training pool with nested prefixes; count = round(N_real*ratio). Same initialization seeds and fixed train scaler. Validation synthesis uses only validation backgrounds, test synthesis only test backgrounds. No cross-split windows.
- Use all 409 available validation windows. They cover only March 7–9 after quality filtering; splitting them further would provide very small dependent sets. Existing chronological test is explicitly reused/exploratory, not a newly untouched test. Prior lookback choice and quality masks are inherited limitations.
- Compute knee on nondominated mean validation (real MAE, synthetic MAE), both minimized. Normalize each axis over the Pareto front, choose interior point with largest positive distance below endpoint chord; require distance >=0.05. Fewer than three points, no positive bend, or straight front => no clear knee. This is a declared geometric heuristic, not proof of optimality. Also report per-seed knee stability and best balanced score.
- Check normal-quality feasibility separately: every horizon's mean validation MAE <= 0%-control and normal false-positive rate <= control. Report +5% MAE sensitivity separately, not as acceptance of degradation. A knee is not automatically deployable.
- Freeze all choices before test evaluation; report all ratios on the reused test descriptively without reselecting.

Tasks:
1. Write RED tests for paired/nested ratios, normalized selection, Pareto domination, clear/absent knee, future-rise confusion metrics. Implement pure analysis helpers and GREEN tests.
2. Write exclusive-output runner, lock protocol/checksums, generate lineage-checked pools, train all 27 models and save both checkpoints plus histories. Select ratios using validation only and freeze selection before test.
3. Recompute metrics and predictions from saved checkpoints, confirm source hashes and X/y lineage, produce Vietnamese report, CSV tables and static scientific plots. Inspect plots. Leave all artifacts.

Review focus: no fake elbow; no test-driven selection; all horizons normal-quality checks; zero predicted positives have undefined precision (not fabricated 100%); simulator-only recall is not real-world anomaly accuracy. Test each in helpers or artifact verification.

Prior independent reviewer call failed automatic approval due workspace credit exhaustion. Do not bypass or repeat that failed action; perform the already-authorized local verification and disclose lack of independent review.
