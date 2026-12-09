# Indian Sign Language (ISL) Wearable-Sensor Dataset Research

> **Status:** Completed pre-hackathon verification (3 December 2026)
> **Owner:** Member 03 (AI & Machine Learning)
> **Scope:** Publicly downloadable datasets combining genuine Indian Sign Language (ISL) with wearable 5-flex + 6-axis IMU glove telemetry.

---

## 1. Executive Conclusion

**No publicly downloadable, open-licensed dataset exists that provides genuine Indian Sign Language (ISL) recordings captured from a wearable flex-sensor + IMU glove.**

1. **Public ISL datasets** on Kaggle, Mendeley Data, and Zenodo are **camera/video or MediaPipe-landmark datasets** — prohibited as direct training data for our sensor-only classifier (Master Prompt §5), though valid as visual sign execution references alongside the official ISLRTC dictionary.
2. **Public flex + MPU6050 data-glove datasets** on Figshare and UCI are **American Sign Language (ASL)** or **Australian Sign Language (Auslan)** — strictly prohibited for final ISL model training (Master Prompt §5).
3. **Published IEEE / Springer / Indian engineering journal papers** describing ESP32/Arduino + 5-flex + MPU6050 ISL gloves keep their raw CSV logs private ("available from corresponding author upon request" or unarchived).

**Mandatory Action for Hackathon Day (9 December 2026):** Collect genuine, consented, calibrated ISL sensor recordings using `ml/collect_data.py`, expanding incrementally from 3 → 5 → 10 verified one-handed ISL words (+ `IDLE` and `OTHER`).

---

## 2. Verified Repository & Literature Matrix

| Dataset / Resource | Platform & Persistent ID | Modality & Channels | Rate & Units | Sign Language | Access & License | Compatibility & Permitted Use |
|---|---|---|---|---|---|---|
| **ISLRTC Official ISL Dictionary** (Govt. of India, DEPwD) | `https://islrtc.nic.in` · DIKSHA Portal · *Sign Learn* Android App | Official reference videos (10,000+ standardized entries) | Video reference | **Authoritative Standard ISL** | Public educational access | **Primary linguistic reference** for verifying genuine one-handed ISL sign mechanics before recording. Cannot train sensor models directly. |
| **ISL-CSLTR** (Elakkiya & Natarajan, 2021) | Mendeley Data · DOI: `10.17632/kcmpdxky7p.1` (`https://data.mendeley.com/datasets/kcmpdxky7p/1`) | RGB video & extracted frames (7 signers, continuous sentences & glosses) | Video FPS (pixels) | **Genuine ISL** | Open download · CC BY 4.0 | **Incompatible modality** (camera-based). Permitted only as visual sign reference, never as sensor training data. |
| **Kaggle ISL Image / MediaPipe Hand Landmark Datasets** | `https://www.kaggle.com` (multiple community uploads) | RGB images or 21×3 2D/3D MediaPipe vision landmarks | Static images / webcam FPS | ISL (mostly two-handed alphabets & static poses) | Public download (various licenses) | **Incompatible & prohibited** (§5). Optical joint coordinates do not capture resistive flex non-linearity, glove slip, or wrist inertial acceleration/angular velocity. |
| **DU-ASL-DATA-GLOVE-DB** (*ASL-Sensor-Dataglove-Dataset*, Faisal, 2022) | Figshare · DOI: `10.6084/m9.figshare.20031017` (`https://figshare.com/articles/dataset/ASL-Sensor-Dataglove-Dataset_zip/20031017`) | **5× 2.2" flex sensors (SEN-10264) + 1× MPU-6050** (3-axis accel, 3-axis gyro, quaternions) | **100 Hz** · 25 subjects × 40 signs × 10 trials | **ASL** (26 static letters + 14 dynamic words) | Open ZIP download · CC BY 4.0 | **Hardware-matching, Linguistically Prohibited:** Matches 5-flex + MPU6050 architecture, **must NEVER be used to train or claim ISL recognition** (§5). Confirms trial-count and static/dynamic feasibility in literature. |
| **Australian Sign Language Signs (High Quality)** (Kadous, UNSW) | UCI ML Repository ID `207` · DOI: `10.24432/C5VG6R` (`https://archive.ics.uci.edu/dataset/207/australian+sign+language+signs+high+quality`) | Two 5DT data gloves + two Ascension Flock-of-Birds magnetic trackers (22 channels) | ~100 Hz · 1 native signer, 95 signs × 27 trials | **Auslan** | Open download · CC BY 4.0 | **Incompatible:** Auslan (not ISL), two-handed, magnetic 3D position `(x,y,z)` trackers rather than single-glove MPU6050 IMU. |
| **Open-Source Smart Glove Codebases** (`FrazzledTurtle/Gesture-Recognition-Glove`, `saumitrasapre/Gesture-Recognition`, `quantcat26/smartGlove`) | GitHub public repos | ESP32 / RPi / STM32 + 5 flex + MPU6050 firmware & scripts | Custom serial streams | Generic gestures / ASL | Public source code | No genuine multi-session ISL dataset included. Confirms ESP32 + 5-flex + MPU6050 @ 50 Hz hardware pattern. |
| **Published ISL Smart Glove Papers** (IEEE / Springer / IJSREM / IJERA) | Journal PDFs only | Arduino/ESP32 + 5 flex + MPU6050 | 10–50 Hz private CSVs | Genuine ISL (typically 5–15 signs) | **Raw sensor files not hosted publicly** | Unavailable for download; confirms 5–10 sign vocabulary on 11 channels is achievable when custom-collected. |

---

## 3. Critical Linguistic & Hardware Constraints Identified

1. **ISL Fingerspelling vs. One-Handed Lexical Words:** Unlike ASL, standard **ISL fingerspelling (A–Z) is predominantly two-handed**. With a single-glove prototype, we must target **verified one-handed (unimanual) everyday ISL words** rather than two-handed alphabet letters or two-handed signs (such as two-palm *Namaste* or two-handed *Help*).
2. **Single-Glove Physical Observability:** Five flex sensors + one wrist IMU observe **finger flexion (5 DOF)**, **hand orientation relative to gravity (roll/pitch)**, and **linear/angular wrist motion**, but **cannot** directly observe:
   - Finger abduction/spread without flexion change (e.g., V-spread vs. adjacent extended index+middle).
   - Absolute spatial contact location on the body (e.g., forehead vs. chin when handshape and wrist angle match).
   - Non-manual markers (facial expression, headshake/nod).
3. **Mitigation:** Pre-screen every candidate ISL sign on 9 December with `ml/separability.py` (5-trial pilot) before full session collection, replacing any aliased pair with a biomechanically distinct ISLRTC-verified one-handed sign from `ml/labels.json`.
