# SignBridge AI — Member 03 Git Reconciliation & Safe Publication Strategy

## 1. Repository Ancestry Findings (Verified 5 December 2026)

| Location / Branch | Head Commit | Relationship | Contents Summary |
|---|---|---|---|
| Local `D:\hand gesture` (`feature/ml`) | `1a348e502be8378c22beeaa1cf7561c023b4ee3f` (plus new compat updates) | **Unrelated** to remote GitHub commits; no remote configured in `D:\hand gesture` | Complete verified Member 03 pipeline (89 baseline tests + new firmware v1.0 compat suite, Studio, HMAC registry, 600s soak) |
| Remote `main` | `4a2a83326fe76892575b0b428433fc691a7dce87` | Root team repo (`9c60b60..4a2a833`) | `AGENTS.md`, `README.md`, `docs/protocol.md`, empty module folders |
| Remote `feature/hardware` | `9addcd3b6f14fa54f16e5766fd0b1769a28e568e` | Branched from `16cb326 -> 9addcd3` | `README.md`, `docs/.gitkeep` only |
| Remote `feature/firmware` | `1fdc7d67bd413530f79b53480ab0a2201ccce4be` | Branched from `16cb326 -> 9addcd3 -> 98ffe16 -> 8501a7e -> 1fdc7d6` | `firmware/` skeleton (`sensors.cpp` stubs), `docs/protocol.md` v1.0, older overlapping `ml/` + `tests/` |
| Remote `feature/ml` | `0ca9a429fba16836f980c104be017adbe0c18807` | Branched from `8501a7e -> 0ca9a42` | Older `ml/` skeleton (`config.py`, etc.), `docs/protocol.md` v1.0, `tests/` |
| Remote `feature/application` | `84d47ade8af75792e5231276aef73fbd08a6705d` | Branched from `main` (`4a2a833`) | `backend/` FastAPI mock + `mobile-app/` Expo prototype |

**Critical Finding:** Remote `feature/ml` (`0ca9a42`) and local `feature/ml` (`1a348e5`) share **zero common commits** (`unrelated histories`). Remote `feature/firmware` also inherited earlier `ml/` and `tests/` files from `8501a7e`.

---

## 2. `.gitignore` Privacy & Secret Coverage Audit

Verified across root `.gitignore`, `data/.gitignore`, `models/.gitignore`, and `ml/.gitignore`:
- `ml/.local-signing-key` — **EXCLUDED** (`ml/.gitignore`)
- `data/simulated/` — **EXCLUDED** (`data/.gitignore`)
- `data/calibration/` — **EXCLUDED** (`data/.gitignore`)
- `data/raw/*/consent_private*` — **EXCLUDED** (`data/.gitignore`)
- `models/simulated/`, `models/.last_event_id.json`, `models/.registry.lock`, `models/.pending-*/` — **EXCLUDED** (`models/.gitignore`)
- **Prepublication check:** Run `git check-ignore` on representative recordings, consent, calibration, model, signing-key, wheelhouse and cache paths in the candidate. Review every staged path against the copy manifest.

---

## 3. Safe Publication Strategy (When User Authorizes Push)

Never force-push (`git push --force`) and never run `git merge --allow-unrelated-histories` blindly.

1. **Keep `D:\hand gesture` intact** as the verified local working tree + backup.
2. **Create a clean candidate integration clone** derived from remote `main` (`4a2a83326fe76892575b0b428433fc691a7dce87`):
   - Branch `feature/ml-reconciled` (or update `feature/ml` via a clean PR strategy after team review) from `main`.
   - Include the root `.gitignore` privacy rules (append missing rules if main already has its own file). Copy **only approved Member 03 tracked files** into `ml/`, `data/README.md`, `data/.gitignore`, `models/README.md`, `models/.gitignore` (excluding `ml/.local-signing-key`, `data/simulated/`, `data/calibration/`, `data/raw/` recordings, `models/simulated/`, `models/.last_event_id.json`, `.agents/`, `skills-lock.json`, `.pytest_cache/`).
   - Preserve `main`'s `AGENTS.md`, `README.md`, `docs/protocol.md`, `backend/`, `firmware/`, `hardware/`, `mobile-app/`, `simulator/`.
3. **Run full verification (`python -m pytest ml/tests -q`) inside the candidate worktree** before committing.
4. Never merge the historical remote `feature/ml` tree. Review the proposed firmware PR diff against current main and block overlapping `ml/`, `data/`, `models/` and stale root ML tests. **Coordinate with Member 2** to remove the stale `ml/` and root `tests/` inherited from `8501a7e` on `feature/firmware` before opening PRs to `main`, so `feature/firmware` owns strictly `firmware/`, `simulator/`, and shared `docs/protocol.md` proposals.
5. **Open PR from Member 03's candidate branch -> `main`** only after explicit user authorization.
