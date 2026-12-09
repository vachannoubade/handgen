# SignBridge AI — Model Registry Directory (`models/`)

Owned by **Member 03 (AI & Machine Learning)**.

## Directory Isolation & Versioning

- `models/simulated/` (gitignored): Mock models trained on `SIM_` synthetic data to test code paths. Blocked from genuine production claims.
- `models/genuine/`: Versioned genuine ISL model bundles (`v1_3words`, `v2_5words`, `v3_10words`, `v4_15words`, `v5_20words`) managed by `ml/registry.py`.
- Validated models are immutable: registering a new version never overwrites an earlier validated bundle, enabling 1-second rollback via `registry.json`.

## Activation and recovery

Run these commands from the repository root. Use the exact version printed by the list command.

```powershell
python -m ml.registry --track simulated
python -m ml.registry --track simulated --activate sim_v2_3words
python -m ml.registry --track genuine
```

A locally trained version is published as an immutable directory. The registry commits the active pointer after the model and metadata are complete. Activation verifies the candidate first. A damaged active version can be bypassed by explicitly selecting or activating a different verified version.

The loader authenticates the exact joblib bytes, track and version before deserialization. The per-installation signing key lives in the trusted code workspace at `ml/.local-signing-key`, outside the model root. Protect that key with the user's filesystem permissions. Back it up separately from model exports. Treat access to the trusted code or key as authority to produce local models. Keep downloaded model directories, pickles, registry indexes and keys outside this trust boundary. Unsigned legacy versions and foreign exports require local retraining from trusted trial data.

If the index is unreadable, stop registry writers, preserve the damaged index, inspect the previous `registry.backup.json`, and restore that known-good JSON as `registry.json`. Then list versions and explicitly activate a verified one. A power interruption between directory publication and index publication can leave a complete unlisted version or a pending directory. Preserve it for diagnosis and register a new, unused version name. Do not add a signature to an unknown artifact. After losing the signing key, retrain under a new version from trusted data.
