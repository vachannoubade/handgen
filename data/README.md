# SignBridge AI — Dataset Directory (`data/`)

Owned by **Member 03 (AI & Machine Learning)**.

## Provenance & Privacy Rules

1. **Strict Separation:**
   - `data/simulated/` (gitignored): Synthetic streams for software verification only. Every trial carries `"data_source": "simulated"` and `SIM_` gesture labels.
   - `data/raw/`: Genuine physical glove recordings collected on 9 December with `"data_source": "genuine_isl_glove"`.
   - `data/calibration/`: Per-session open-hand / closed-fist / rest calibration profiles.
2. **Anonymous Consent Only:**
   - Participants are identified strictly by anonymous IDs (`P01`, `P02`, ...).
   - Never store participant names, phone numbers, emails, photos, or raw personal identifiers.
   - `consent_recorded: true` is required before any genuine trial can be saved or used for training.
3. **Session-Isolated Splits:**
   - Trials are organized by session (`train`, `val`, `test`) so overlapping windows from a single trial or recording session never leak across evaluation splits.
