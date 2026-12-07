# pH LSTM integration plan

**Goal:** Add the trained pH LSTM to the existing analysis page without changing temperature forecasting, configuration, stored records or hardware logic.

**Architecture:** Independent read-only `/api/forecast/ph` service and additive UI panel using existing UI UX Pro Max styles. Package the existing `ph_real_L180_seed17` weights and train-only scaler unchanged. Seed 17 has the lowest validation MAE among the three 180-minute seeds; no test-based selection and no retraining. Keep baseline available as an explicitly named comparison.

**Input contract:** Last 36 completed five-minute bins, each the median of minute medians with at least four observed valid minutes. Exclude unfinished bins. No interpolation. Reject invalid quality, out-of-range pH, truncated queries and stale/gapped windows. Targets align to the final completed bin at +15/+30/+60 minutes. Offline retrospective quarantine cannot be reproduced online; mark results experimental.

- [x] Add failing service tests for aggregation, quality, gaps, alignment, cache and actual CPU inference.
- [x] Package weights with checksum, scaler and provenance; reproduce saved test predictions without retraining.
- [x] Add separate service and authenticated route; preserve temperature paths and files.
- [x] Add pH panel with loading/error/result states, explicit demo labeling and a numerical forecast table. Preserve results across page rerenders and label their issue time.
- [x] Run full Node suite, checkpoint parity and demo browser tests at desktop/mobile sizes. Retain all artifacts.

**Review focus:** incomplete latest minute/bin; missing/invalid data; late-arriving historical data invalidating cache; Python/checkpoint failures; results surviving refresh/navigation without confusing their source or timestamp.
