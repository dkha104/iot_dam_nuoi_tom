# Single-LSTM FPR Reduction Extension (guarded_v3)

Motivation from validation-only inspection of `guarded_v2`:
- `guarded_v2` preserved normal forecasts (`gate = 0.15 °C`) and `hard_fpr = 0%`, but froze all recurrent `weight_hh_l0` weights to the `real_only` teacher and used a linear correction head. On `validation_core`, `strict` selection (`max F2` with `core_fpr <= 10%`) selected checkpoints at `9.06%` validation FPR (right against the 10% limit), leaving insufficient margin and resulting in `10.88%` exploratory test FPR.
- Validation error inspection showed false positives concentrated in longer-duration rises (`d30` already large relative to `d15`, nearing plateau), which require non-linear recurrent integration of multi-horizon differences and stronger negative-boundary discrimination.

Authorized offline experiment rules:
- Preserve all prior data, experiments (`results_v1`, `guarded_v1`, `guarded_v2`, `delivery_v1`), live application files, and environments. Zero integration into the live system.
- All new files are additive and write to exclusive directories (`guarded_v3`, `delivery_v2`).

Locked architecture & protocol before training:
1. **Single LSTM Module (`BlockGuardedLSTM`)**:
   - One `nn.LSTM(11, 64, batch_first=True)` module (`base_h = 32` + `corr_h = 32`), one frozen `head = nn.Linear(32, 3)` copied from the paired same-seed `real_only` teacher, and one trainable `correction` MLP (`Linear(32, 32) -> SiLU -> Linear(32, 3)` zero-initialized at the output layer).
   - No second LSTM, no teacher object at inference, no ensemble or external router.
   - Units `0..31` (`base_h`) copy the teacher's `weight_ih_l0` (columns `[0,4,5,7]`, zero on all other columns), `weight_hh_l0[:, :32]` (zero on `weight_hh_l0[:, 32:]`), and biases, with gradient-mask hooks zeroing all updates to `base` rows.
   - Units `32..63` (`corr_h`) are fully trainable (`weight_ih`, `weight_hh`, biases) and feed `correction(h[:, 32:])`.
   - Output: `last[:, None] + 0.5 * (head(h[:, :32]) + gate[:, None] * correction(h[:, 32:]))`.
2. **Causal Features & Activation Gate**:
   - Gate: `observed (T_now - T_15min_ago) >= 0.15 °C`. Future event threshold remains `>= 0.5 °C` at `+15 min`.
   - 11 causal channels scaled by `0.5 °C`: `[rel_level, d1, d2, d3, d5, d15, d30, dd5, d45, d60, dd15]`.
   - When `gate == 0`, gated channels (`[1, 2, 3, 6, 8, 9, 10]`) and the correction term are zeroed; output is verified bitwise identical to the paired `real_only` teacher.
3. **Training & Loss (locked from validation ablation)**:
   - Same `results_v1` native-minute dataset (`train_real` + `train_enhanced`, 25% synthetic ratio, `671` active training examples).
   - Train all `671` active examples per epoch for `150` epochs, batch size `128`, `Adam(lr=0.002, weight_decay=0.0)` with `CosineAnnealingLR(T_max=150, eta_min=0.0002)` and manual L2 regularization `1e-4 * trainable_l2()` applied strictly to trainable parameters (preventing any weight-decay drift on frozen `base` weights).
   - Loss: horizon-weighted MSE `mean((pred - y)^2 * [1.5, 1.0, 0.5]) / sc_std^2` + `0.35 * negative_penalty` (`neg_weight=2.5, pos_weight=1.0, temp=0.08`).
4. **Validation Checkpoint Selection (locked before test)**:
   - `strict_margin` gate: all real-validation horizon MAEs `<=` paired same-seed `real_only` teacher MAE, `real_fpr <= ref_fpr`, `core_recall >= 0.80`, `core_fpr <= 0.075` (explicit safety margin below 10%), `hard_fpr <= 0.05`. Rank qualifying checkpoints by `(-core_f1, core_fpr, core_mae, real_mae)`.
   - `diagnostic` fallback: minimize `(1 - core_recall) + 1.5 * core_fpr + hard_fpr + 0.1 * mean(real_horizon_mae / ref_horizon_mae)`.
   - Test set (`test_real`, `test_core`, `test_hard`) is evaluated once after selection is frozen; test remains exploratory on previously explored calendar data.

Verification & tests:
- RED/GREEN unit tests (`test_guarded_v3.py`) for single LSTM count, causality of 11-channel features, bitwise inactive preservation before/after optimizer + L2 updates, frozen weight invariance, and strict-margin selection rules.
- Independent verification (`verify_guarded_v3.py`) reloading all checkpoints, verifying hashes, single LSTM, frozen parameters, bitwise inactive equality, and recomputing all metrics from `predictions.csv`.
