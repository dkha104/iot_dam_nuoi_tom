# Integrate the selected 180-minute forecast

**Goal:** Connect the user's selected L180_common experiment to the existing forecast API and panel.

**Architecture:** Keep the frozen 60-minute teacher paired with the correction checkpoint from the same seed. Package both into one CPU TorchScript artifact under a new directory. Preserve the previous V5 artifact. Use 181 completed minute medians with no interpolation, producing +15/+30/+60-minute forecasts.

**Selection:** Preserve the currently deployed seed17 teacher, then use its L180_common checkpoint selected by validation: seed17, epoch76. Its strict validation flag remains false; present experimental status honestly. The initially packaged seed29 candidate remains under ml/temperature_180, inactive. Active package: ml/temperature_180_seed17.

**Constraints:** Do not alter live configuration, persisted data, or hardware control logic. Do not delete old models or generated test artifacts. Use local fixtures for verification.

- [x] Test 181-point completeness, query coverage, missing/stale/volatile data and CPU inference (RED before implementation).
- [x] Package teacher and correction with source and artifact hashes; refuse overwrite on re-export.
- [x] Match runtime features and forecasts to the locked experiment, including every test-case alarm decision.
- [x] Update forecast service lookback and user-facing description; retain existing endpoint and visual design.
- [x] Run safe regression tests and review the diff. Existing camera tests automatically unlink their generated files, so do not run those deletion paths without explicit permission.

Ruling: original cross-seed ranking picked seed29, but that changes the normal baseline. Enforce baseline compatibility first to honor the user's normal-quality requirement. On 143 real test windows, seed29 MAE was 0.031082C versus deployed seed17 MAE 0.030051C. Seed17 uses the same frozen normal teacher; verify runtime parity directly, without retraining or picking another epoch from test results.

Runtime prerequisites: existing Python environment with NumPy and PyTorch, configurable through FORECAST_PYTHON. No packages installed, no retraining, no service restart against real hardware.

Rollback: previous files remain under ml/temperature_v5. A rollback must restore the matching 61-point query/preprocessing and panel copy together; changing only the model path is insufficient.
