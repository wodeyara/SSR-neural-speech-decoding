# Review notes: code, numbers, and SSR-vs-bandpass comparability

These notes accompany the revised `main.tex`. Items still open are marked **TODO** here and in red in the PDF
(`\showtodosfalse` in `main.tex` hides the red markers). Modules named here (`extract_features.py`, `phaseEM.py`, `ssr_filter.py`, …) are in
`src/ssr_decoding/`, command-line programs in `scripts/` and notebooks in `notebooks/`; the commands that reproduce the paper are in
[`docs/REPRODUCING.md`](../docs/REPRODUCING.md).

How the checks were done: the code was read in full; the saved outputs of the notebooks (`report_figures.ipynb`, `PAC.ipynb`)
were extracted and compared with the manuscript; the per-participant results printed during the PLS grid search
(`report_figures.ipynb`, cell 15) were used to recompute the group statistics; and the public dataset was downloaded to rerun parts of the
pipeline for sub-01 (SOMATA initialisation, feature extraction, decoding).

---

## 1. Are the numbers in the manuscript right?

| Claim in the draft | Status | Evidence / correction |
|---|---|---|
| Mean r: HG 0.728, HG+LP 0.761, SSR amp 0.719, amp+phase 0.763, full 0.765/0.766 | ✅ except rounding | Grid search: 0.72813, 0.76139, 0.71872, 0.76284, **0.76548**. The full model is **0.765**; abstract, Discussion and Limitations said 0.766. Fixed. |
| Six contrasts: t = 4.03, −0.47, 4.37, 0.37, 2.04, 0.77; p_FDR = 0.009, 0.723, 0.009, 0.723, 0.143, 0.689 | ✅ consistent | The paper's own t-values reproduce its BH-corrected p-values exactly. Participant-level Fisher-z tests on the per-participant means give t = 4.16, −0.39, 4.44, 0.41, 1.92, 0.78: same signs and same significance. The code that produced the paper's fold-level numbers was not in the repo; `stats_contrasts.py` now implements the described procedure. |
| The repo's stats cell (`report_figures.ipynb`, cell 24) | ⚠️ different analysis | Holm correction on raw r over different families: t = 3.60, −0.65, 3.67, 0.19, 1.97, 0.52. This is where the abstract's p_corrected = 0.01 / 0.08 came from. Abstract now uses the BH values (0.009 / 0.14). |
| "Full SSR … while it **did** differ significantly from HG+LP (t = 0.77, p = 0.689)" | ❌ | Should be "did **not**". Fixed. |
| HG+LP better in 9/10; +phase better in 9/10; +PAC better in 6/10; full vs HG+LP better in 5/10 | ✅ | Recomputed from the participant means. |
| Limitations: PAC "improved performance in 7 of 10 participants" | ❌ | 6/10 (the 7/10 is from an older run). Fixed. |
| Limitations: "weaker or absent SSR benefit in sub-03 and sub-06" | ❌ outdated | With the final models sub-03 (+0.037) and sub-06 (+0.010) gain. The participant who loses with every alternative feature set is **sub-09**; amplitude-only SSR loses most in sub-01, sub-02, sub-05 and sub-09. Fixed. |
| Table 2 random control / z-scores | ✅ but mis-described | The values match cell 22. However, the "random control" correlates the ground-truth spectrogram with a circularly shifted copy **of itself** (inherited from Verwoert et al.), so it does not depend on the features. That is why it is ≈0.000 ± 0.160 for every model. The caption and Methods now say so. |
| SSR-vs-bandpass HG correlation: mean 0.57, 30.3% > 0.70, medians up to 0.765 | ⚠️ not reproducible from repo | The saved notebook output (cell 1) gives mean **0.10**, 0.1% > 0.7, because it uses the causal FIR features, which lag by 199 ms (see §3). The paper numbers came from an earlier zero-phase run that is not in the repo. Regenerated with the offline envelope (§9): mean 0.61, 41% > 0.70. |
| Error-track correlations "0.54 (sub-05) to 0.76 (sub-10)" | ❌ | Notebook cell 7 gives **0.64 (sub-01) to 0.78 (sub-10)**, and it reads `{pt}_bandpass_predicted_spec.npy` / `{pt}_PAC_predicted_spec.npy`, which are not the final `res_*` models. Recomputed from the predictions of the main analysis (§9): 0.72 (sub-08) to 0.86 (sub-04). |
| "Smoothing more prominent for the bandpass reconstruction" | ⚠️ unquantified | The variance figure was commented out. Quantified as the ratio of standard deviations, reconstructed to recorded (`figure_numbers.txt`). |
| HG cluster "75–90 Hz for participants 1–8" | ⚠️ | sub-05 clusters at 100–110 Hz (next to an un-notched 100 Hz line-noise peak, see §2). sub-06 / sub-09 spikes at 75/125 Hz and >130 Hz are template oscillators. Reworded. |
| PLS components 6 / 9 / 8 | ✅ | Grid search output. Note: n_comp was chosen on the reporting folds (not nested). |
| Runtime: "per-frame execution completes within 7 ms … substantial headroom" | ❌ | The 5.37 ms covers feature derivation only. Kalman filtering costs 1.44 ms per channel per 50 ms block, i.e. ~0.29 ms per channel per 10 ms frame. For 127 channels on 4 threads that is ~9 ms per frame, so ~14.5 ms in total, which is over the 10 ms budget in Python. The steady-state filter (§3) fixes this. Text corrected. |
| Fold length "30-second" | minor | 290 s after dropping 10 s → ~29 s per fold. |
| Introduction: HG "80–150 Hz" | ❌ | Methods and code use 70–170 Hz. Fixed. |
| Zoomed spectrogram figure | ❌ | x-axis labelled 10–300 s but shows a 10 s excerpt (frames 27500–28500); titles "Ground-Thruth", "PCA". Replaced by `paper_figures.py` (§9). |

### Template fallback (should be reported)
The high-gamma template was appended to **428 of 1103 channels (39%)**:
sub-01 50/127, sub-02 62/127, sub-03 17/127, sub-04 45/115, sub-05 7/60, sub-06 114/127 (90%), sub-07 7/127, sub-08 15/54, sub-09 60/117, sub-10 51/122.
These are the numbers of the draft; with the 100 Hz notch the template is needed in 227 channels (21%, table in §2), which is what the paper now
reports. Note that sub-06, where 90% of the HG oscillators are template copies, is also the participant with the smallest SSR gains.

---

## 2. Code review

### Fixed (committed, behaviour of the published pipeline unchanged)
* `phaseEM.causalPhaseEM_MKmdl_noSeg(time=True)` crashed: the `time` argument shadowed the `time` module, and the `except` block swallowed the error and returned `None`. So the timing in `PAC.ipynb` cannot have come from this version of the file (that cell also uses an undefined `initParams_`).
* `phaseEM`: `float()` of 1×1 arrays raises on NumPy ≥ 2.5, which again made every channel silently return `None`. Replaced by `.item()` (identical result).
* `run_extract_features` always stacked before saving, while `run_pipeline` then called `reconstruct(..., unstacked=True)`, which **double-stacks** SSR features. It also used n_comp 9/5 instead of 8/6/9 and lacked HG+LP. The function now saves unstacked features (as for all published results) and `run_pipeline` mirrors the published runs.
* `highest_hg_mel_correlations` called `extractHG(eeg, eeg_sr)`, which passed 1024 as `low_pass` and returned 4 features per channel. It also compared features with a spectrogram trimmed by 20 frames.
* Circular import `extract_features` ↔ `notebookfunctions` ↔ `reconstruction_minimal` (it worked only with the notebooks' import order).
* `phaseEM` demo unpacked 5 return values from a 3-value function.

### Fixed after review: 100 Hz line noise (changes all SSR numbers; SOMATA is being rerun)
`range(0,4)` with `(i*100+49, i*100+51)` notched 50/150/250/350 Hz but **not 100 Hz**, before SOMATA and before SSR.
100 Hz line noise is prominent mainly in **sub-05**: in the 10 s SOMATA segment, the 100 Hz bin is >3 dB above 92–97/103–108 Hz in 55/60 channels
(>10 dB in 12, max 16.7 dB). Elsewhere it is ≤11 channels per participant and mostly <6 dB (sub-08: 2 channels >10 dB).
Direct test on sub-05's two worst channels (22, 23):

| channel | SOMATA, no 100 Hz notch (published) | SOMATA, with notch |
|---|---|---|
| 22 | 0.2, **99.7**, 188.1 Hz | 0.2, 172.5, 197.2, 205.8, 258.5, 162.2 Hz (no 70–170 Hz osc. → template) |
| 23 | 0.2, **99.7**, 183.7 Hz | 0.2, 172.2, 230.7, 168.4 Hz |

So the line-noise component was not an extra oscillator next to a genuine one: it was the channel's **only high-gamma oscillator**, i.e. its
"HG amplitude" and PAC partner. Dropping it afterwards would have left these channels without HG (→ template), and line-noise oscillators would
also have shaped the sub-05 template (peaks at 104/110 Hz). We therefore notch all 50 Hz harmonics (50–450 Hz) before SOMATA and SSR
(`extract_features.LINE_NOISE_HZ`; `SSR_LEGACY_NOTCH=1` restores the old behaviour) and rerun SOMATA. `run_somata.py` reports any oscillator
within ±2 Hz of a harmonic. Because no SOMATA results were saved, all SSR numbers had to be regenerated anyway. The bandpass HG pipeline already
notched 100 Hz, so HG and HG+LP numbers do not change (sub-01 reproduced exactly).

#### SOMATA rerun with the notch (all participants; `somata_results/*.json`)
| participant | channels | oscillators | near line-noise harmonics (dropped) | of which ~100 Hz | channels needing HG template (new) | (old pipeline) |
|---|---|---|---|---|---|---|
| sub-01 | 127 | 730 | 10 | 4 | 10 (8%) | 50 |
| sub-02 | 127 | 665 | 17 | 10 | 23 (18%) | 62 |
| sub-03 | 127 | 570 | 17 | 8 | 13 (10%) | 17 |
| sub-04 | 115 | 591 | 6 | 5 | 8 (7%) | 45 |
| sub-05 | 60 | 242 | 4 | 3 | 4 (7%) | 7 |
| sub-06 | 127 | 492 | 10 | 0 | 98 (77%) | 114 |
| sub-07 | 127 | 542 | 14 | 6 | 7 (6%) | 7 |
| sub-08 | 54 | 251 | 6 | 4 | 14 (26%) | 15 |
| sub-09 | 117 | 527 | 24 | 0 | 39 (33%) | 60 |
| sub-10 | 122 | 628 | 6 | 3 | 11 (9%) | 51 |
| **total** | 1103 | 5238 | 114 | 43 | 227 (21%) | 428 (39%) |

Oscillators within 2 Hz of a harmonic are dropped in `get_initParams`; a channel left without a high-gamma oscillator gets the template.

### Not changed (they would change published numbers): decide and rerun
1. **Observation noise fixed at σ²_R = 1 µV²** instead of SOMATA's estimate (`obs_noise_R`, ≈0.3 µV² for sub-01 ch 1; signal variance ≈3×10⁴ µV²). The steady-state filters for R = 1 and R = 0.31 are practically identical (same bandwidths/delays to <0.1 Hz / 0.1 ms), so this is harmless. It is now stated in Methods.
2. **Preprocessing is not causal in either pipeline**: whole-recording detrend, zero-phase notch filters, and (bandpass) a Hilbert transform of the whole recording. For the online claims, use causal notches for SSR. A truly causal bandpass needs a causal analytic signal (e.g. complex FIR / cFIR, Smetanin 2020).
3. **Oscillator–spectrogram correlations (Fig. 5A, `report_figures` cell 4)**: SSR features (row j = window j) are correlated with `_spec.npy` (row j = window j+20). So neural activity at t is compared with audio at t+200 ms, and the initialisation segment (with zero states before 2 s) is included. The Mann–Whitney test treats oscillators of the same channel as independent.
4. **PLS weights (Fig. 5B)** come from the last CV fold only (`est.coef_`), and weight magnitude ≠ relevance (Haufe et al. 2014). The cache branch in cell 9 leaves `weights` undefined.
5. **`report_figures` cell 21** uses stale indices after HG+LP was added: `amp_sf = results[1]` is HG+LP. Its printed "gains" are amp+phase SSR − HG. Cell 25/26 labels are also off (e.g. "Adding phase improved … 4 of 10" compares amp+phase SSR with HG+LP).

---

## 3. What happens between the bandpass filter and the SSR model?

**SSR with fixed parameters is a causal, linear filter bank.** The Kalman gain converges in <1 s, after which
`X_t = A X_{t-1} + K y_t` with `A = (I − K M) Φ`. Each oscillator's complex state is the output of a complex (quadrature)
IIR filter `H_j(e^{iω}) = c_jᵀ (I − A e^{−iω})⁻¹ K` applied to the channel signal (`ssr_filter.py`; matches the Kalman loop to
<10⁻⁸ and runs ~50–1000× faster). This gives a common language for both feature types:

| | bandpass HG (published) | SSR HG oscillator (sub-01, ch 1, example) |
|---|---|---|
| passband | 70–170 Hz (100 Hz) | 62.7–81.4 Hz (18.7 Hz), centred on the channel's own peak |
| delay | **199 ms** (409-tap linear-phase FIR, applied causally) | **18.5 ms** group delay |
| analytic signal | Hilbert transform of the whole recording (non-causal) | the state itself (causal) |
| LF features | 0–20 Hz low-pass, 199 ms delay, one broadband "phase" | separate oscillators (e.g. 2.6, 16.2 Hz), 30–40 ms delay |

All participants (`compare_filters.py`, notched SOMATA, outputs in `results/filters/`; `--aggregate` for the summary):

| | SSR HG oscillators (n = 1625) | SSR LF oscillators < 20 Hz (n = 2298) | Butterworth 70–170 Hz, causal | draft FIR |
|---|---|---|---|---|
| −3 dB bandwidth | median 56.5 Hz [IQR 30.6–82.0] (sub-01 narrowest: 21.7) | median 9.3 Hz [4.5–18.4] | 100 Hz | 100 Hz |
| group delay | median 6.2 ms [4.5–11.4], 95th pct 18.6, max 28.8 | median 47.8 ms [29.1–104.4]; 22 oscillators < 4 Hz above 500 ms | 7.6–19.4 ms (7.7 at 120 Hz) | 199 ms |

* Lagged correlation SSR-HG amplitude vs bandpass HG envelope (mean over HG oscillators, then over participants): offline Verwoert
  r(0) = 0.61 (0.39–0.80), peak at 0 or −10 ms; buffered causal r(0) = 0.59, peak at 0 or −10 ms; draft causal FIR r(0) = 0.11, peak at +190/+200 ms.
* Stop band: SSR oscillators leak. Sub-01 HG oscillators keep a median 17 % of peak gain at 250–500 Hz (1.3 % below 20 Hz); the
  Butterworth is > 29 dB down there. Stated in the paper as a property of the filters, low impact given the 1/f spectrum.
* Streaming steady-state update of all channels: 0.05–0.13 ms per 10 ms frame (p95 0.07–0.21 ms), one core, 2.1 GHz Xeon.
* 20 of 5578 oscillators (all < 1.1 Hz, mostly sub-06 and sub-09) have SOMATA damping marginally above 1 (≤ 1.0002), i.e. a slightly
  explosive drift component. The steady-state filters are all stable (max |eig(A)| = 0.9995 over all channels), so features stay bounded;
  worth constraining damping < 1 in SOMATA in a later version.

Consequences:
* The causal bandpass features **lag the SSR features by ~180–200 ms**. With the ±200 ms context, the decoder sees bandpass
  activity from about −400 to 0 ms relative to each audio frame, but SSR activity from about −200 to +200 ms. The two models therefore use
  different effective neural windows, which confounds the comparison in either direction. This is also why the causal-FIR features
  correlate at r ≈ 0.1 with SSR HG amplitude, versus ≈0.57 for the zero-phase run.
* The **decoder is not causal for any model**: ±200 ms stacking means 200 ms of look-ahead. With past-only context the SSR's short delay should be
  an advantage.
* The SSR and bandpass "phase" features measure different things. The bandpass phase is the Hilbert phase of a 0–20 Hz broadband signal; together with
  the LP amplitude it largely encodes the low-frequency voltage itself (A·cos φ is the low-passed signal; cf. LMP, Schalk 2007).
* **PAC as implemented is almost a copy of HG amplitude.** Within 50 ms the phase of a <20 Hz oscillator barely moves, so
  |mean(A_HG e^{iφ})| ≈ mean(A_HG)·|mean(e^{iφ})| ≈ mean(A_HG). All participants: corr(PAC feature, HG amplitude feature) median 0.83 (participant medians 0.70–0.93; < 8 Hz: 0.89). This explains the tiny PAC gain.
  The phase-resolved variant (Re/Im of the same complex mean = A_HG cos φ, A_HG sin φ) carries the amplitude–phase interaction
  that a linear decoder cannot construct; it is implemented as `pac_mode='complex'`.

### How the bandpass features compare with the literature
| pipeline | bandpass | analytic signal / feature | context | delay |
|---|---|---|---|---|
| **Verwoert et al. 2022** (code in this repo's history, commit `3a7c314`; paper: "IIR bandpass filter (filter order 4)") | 4th-order Butterworth IIR 70–170 Hz, `sosfiltfilt` on the whole recording | Hilbert of the whole recording, mean envelope per 50 ms | ±200 ms | none (offline, non-causal); PCA(50) + linear regression |
| **Angrick et al. 2021** (real-time sEEG synthesis, same group) | 8th-order IIR bandpass + elliptic notches, causal, filter state preserved across packets | log power per 50 ms window | −200 … 0 ms ("context stacking of future frames is not utilized to avoid additional latency") | a few ms (IIR phase) |
| **Draft paper (Lisa)** | 409-tap FIR, causal (`lfilter`) | Hilbert of the whole recording (non-causal) | ±200 ms | 199 ms |
| **Buffered (proposed)** | Verwoert IIR, `sosfiltfilt` on the 400 ms ending at each window's last sample | Hilbert within the buffer, mean of the last 50 ms | either | none nominally; causal, but the estimate sits at the buffer edge |

`extractHG(timing=...)` now implements all four: `'verwoert'` (reproduces the original code to 1e-13), `'streaming_iir'`, `'causal'` (draft default) and
`'buffered'`. On 60 s of sub-01 the buffered HG envelope correlates 0.92 (median over channels, log scale) with the offline Verwoert envelope at zero lag.
Streaming IIR log power correlates 0.72, with a ~7–10 ms delay in the high-gamma band.

#### Sub-01: decoding with each bandpass definition (PLS, 8 components; preliminary, one participant)
| bandpass definition | causal features? | HG, ±200 ms context | HG, past-only context | HG+LP, ±200 ms | HG+LP, past-only |
|---|---|---|---|---|---|
| Verwoert (zero-phase IIR, whole recording) | no | 0.591 | **0.684** | 0.726 | **0.728** |
| buffered (zero-phase IIR on 400 ms buffer) | **yes** | 0.590 | 0.679 | 0.700 | 0.714 |
| streaming IIR, log power (Angrick 2021) | **yes** | 0.610 | 0.679 | — | — |
| FIR, causal (draft) | no (Hilbert/notch) | 0.673 | 0.660 | 0.725 | 0.672 |
| FIR, delay-compensated | no | 0.580 | 0.673 | 0.725 | 0.725 |

* For HG, **past-only context beats ±200 ms by 0.07–0.09 for every zero/low-delay definition**. Activity 200–400 ms before an audio frame
  carries more information than activity after it, as expected for speech production. The draft FIR only did well with ±200 ms
  because its 199 ms delay turned the context into a past window.
* **Causal estimation costs little for HG:** buffered and streaming IIR with past-only context (0.679) are within 0.005 of offline Verwoert (0.684).
* **For low-frequency features the buffer edge costs more:** HG+LP buffered 0.714 versus 0.728 offline (past-only). A 400 ms buffer is short for <20 Hz phase
  at its edge. This is exactly where SSR's model-based phase should help, so the comparison is informative.
* Proposal for the full analysis: causal baseline = **buffered** (or streaming IIR for HG) **with past-only context**; offline reference =
  **Verwoert** (past-only, plus ±200 ms to connect with the original framework); SSR with the same contexts.

### How to make the two frameworks comparable (implemented in `run_comparisons.py`)
1. **Symmetric ladders.** Each SSR feature set gets a bandpass counterpart that differs in one factor (paper Table 1):
   `HG_LPamp` (mirrors amplitude-only SSR, which also has LF amplitudes), `HG_LP` (mirrors +phase), `HG_LP_PAC`
   (**bandpass PAC**, computed exactly like SSR PAC), `HG_LP_PACc` / `SSR_pacc` (phase-resolved PAC), and `HG_LP_LMP` (LF-voltage control).
2. **Equal delays.** `*_dc` sets use the same FIR filters, centred (zero phase): identical magnitude response, no 199 ms lag.
3. **Same frequencies, different estimator.** `BPm_*`: FIR bandpass + Hilbert at each SSR oscillator's frequency **and** −3 dB
   bandwidth, with identical preprocessing, windows and feature definitions as SSR (`extractBandpassMatched`). SSR vs BPm isolates the
   Kalman estimator; HG/HG_LP vs BPm isolates subject-specific frequency selection.
4. **Online setting.** `--causal-stack` uses only past context (0 to −400 ms) for any feature set.
5. **Hyperparameters.** `--n-comp nested` selects the PLS components inside each training fold (exact and cheap: one fit per inner fold). At a
   common n_comp = 8 the published conclusions hold; at n_comp = 5, HG+LP vs HG is not significant (t = 2.02, p_BH = 0.22). So nested CV matters.

### First results, sub-01 only (n_comp = 8; preliminary, not in the paper)
Bandpass sets (unaffected by the notch change; HG n6 = 0.671384 and HG+LP n9 = 0.725876 reproduce the published sub-01 values exactly).
Contrasts are within-participant corrected resampled t-tests over the 10 folds.

| feature set (sub-01) | neural window seen by the decoder | r |
|---|---|---|
| HG, causal FIR (published), ±200 ms context | −400 … 0 ms (delay shifts it back by 199 ms) | 0.673 |
| HG, delay-compensated FIR, ±200 ms context | −200 … +200 ms | **0.580** (−0.092, t = −9.0, p < 0.001) |
| HG, delay-compensated FIR, past-only context | −400 … 0 ms | 0.673 |
| HG, causal FIR, past-only context | −600 … −200 ms | 0.660 |
| HG + LP amplitude | | 0.667 (vs HG −0.006, n.s.) |
| HG + LP (amp + phase) | | 0.725 (vs HG + LP amp +0.058, p = 0.001) |
| HG + LP, delay-compensated | | 0.725 (no change) |
| HG + LP, causal FIR, past-only context (fully causal) | −600 … −200 ms | 0.672 (−0.053, p < 0.001) |
| HG + LP, delay-compensated FIR, past-only context | −400 … 0 ms | 0.725 (same as published) |
| HG + LP + PAC (bandpass PAC) | | 0.726 (+0.001, n.s.) |
| HG + LP + phase-resolved PAC | | 0.724 (n.s.) |
| HG + LP + LMP | | 0.727 (+0.003, n.s.) |

**Key observation: the FIR delay helps the bandpass baseline.** The 199 ms delay shifts the bandpass HG features so that the ±200 ms context
effectively covers the 400 ms *before* each audio frame, and that window is far more informative than −200…+200 ms (−0.09 in sub-01).
Removing the delay and using past-only context gives exactly the same r (0.673) as the published causal FIR with ±200 ms context. The SSR
features have a ~20 ms delay, so with the ±200 ms context they were decoded from the *less* informative window. **The published SSR-vs-HG
comparison was therefore biased against SSR.** The fair comparisons are (i) both feature sets with past-only context (the realistic online
setting) or (ii) matched effective windows. In a genuinely causal pipeline (causal FIR **and** past-only context), the bandpass HG + LP model loses 0.053 in sub-01, because its features then lag the audio by 200–600 ms. SSR, with ~20 ms delay, should not pay this price. This is the most important analysis to run for all participants.
Other sub-01 observations: low-frequency *amplitude* adds nothing; the HG + LP gain comes entirely from the phase features. Bandpass PAC
(either form) adds nothing.

SSR and matched-bandpass sets (with the 100 Hz notch): see the main analysis in §6.

---

## 4. Text and references

* The Introduction is reframed around parity as the benchmark. The pipeline was built for bandpass envelopes, so matching it means that SSR's extra
  properties (sample-by-sample, low-delay, subject-specific amplitude/phase, native phase/PAC) come at no accuracy cost. New Methods subsections:
  "SSR oscillators as causal quadrature filters", "Bandpass features", and the matched comparison design (Table 1). New Results subsections on filters/delays
  and PAC redundancy, and a Discussion subsection on latency.
* The abstract is restructured into JNE's Objective / Approach / Main results / Significance format.
* Bibliography moved to `references.bib` (BibTeX, `iopart-num`). Corrections:
  * `Silva2024` combined the title/pages of **Metzger et al. 2023** with another author list. Now two entries: Silva et al. 2024 *Nat Rev Neurosci* (review) and Metzger et al. 2023.
  * `dataset` (Verwoert et al. 2022) had the **wrong author list**. The authors are Verwoert, Ottenhoff, Goulis, Colon, Wagner, Tousseyn, van Dijk, Kubben, Herff.
  * `Kearney2019` ("High gamma power features for speech decoding from EEG", JNE 16 066015) could not be found and appears not to exist. Replaced by Crone et al. 2006 and Ray & Maunsell 2011.
  * `Wairagkar2024` (bioRxiv) is now published: *Nature* 644, 145–152 (2025).
  * `Beck2023SOMATA`: preprint is 2022 and the authors are Beck, He, Gutierrez, Purdon (no "G.C. Hotan").
  * `Canolty2006`: pages 1626–1628 (not "5793").
  * `benjamini1995` and `nadeau2003` were cited but missing from the bibliography.
  * `Chang2010` (speech *perception* in STG) was cited for the speech-production network. Now Flinker 2015 and Bouchard 2013.
  * Added: Moses 2021, Metzger 2023, Willett 2023, Card 2024, Anumanchipalli 2019, Herff 2015/2019/2020, Angrick 2019, Crone 2006,
    Ray & Maunsell 2011, Giraud & Poeppel 2012, Proix 2022 (low- and cross-frequency iEEG features decode imagined speech: very relevant),
    Schalk 2007 (LMP), Tort 2010, Aru 2015, Beck 2018, Soulat 2022 (state-space PAC), Zrenner 2020, McIntosh & Sajda 2020,
    Kalman 1960, Anderson & Moore 1979, Wold 2001, Haufe 2014, Donoghue 2020.
* The spectrogram figures of all participants are in `paper/images/` (§9). A figure included with `\figorplaceholder` renders as a labelled
  box if its file is missing.

## 5. Where to run SOMATA and the comparisons

*Written before the runs; all of them are finished and committed (§2, §6).*

No SOMATA results were saved, and the 100 Hz notch requires a rerun anyway, so everything SSR-related starts from SOMATA. Measured costs on a 4-core cloud container:

| step | cost | notes |
|---|---|---|
| SOMATA (`run_somata.py`) | ~3 min per channel per core → **~60 core-hours** for 1103 channels | embarrassingly parallel over channels; checkpointed per channel; `--channels 0-63` splits a participant |
| SSR / matched-bandpass / bandpass features | seconds to a few minutes per participant | steady-state SSR engine |
| decoding (`run_comparisons.py`) | ~4–15 min per feature set per participant per core at fixed n_comp; nested selection ~4–6× | ~19 feature sets × 10 participants |

Options:
1. **Many-core machine or cluster (recommended if available).** With 32–64 cores SOMATA takes ~1–2 h. On a cluster, use one array job per
   participant: `python scripts/run_somata.py --pts sub-0X --n-jobs $NCPU`. Commit `somata_results/*.json` (small) so nobody has to rerun it. Then run
   `python scripts/run_comparisons.py --sets all --n-comp nested` (also parallel over participants via `--pts`).
2. **This cloud session (running now).** `run_somata.py` is running here on 4 cores in the order sub-01, sub-05, sub-08, sub-02 … sub-10, writing
   into `somata_results/`. Expect ~1.7 h per 127-channel participant, ~15 h in total, followed by decoding. Results are committed as they finish.
   A long idle session may be reclaimed. The per-channel checkpoints make restarts cheap, but the checkpoints themselves are not committed.
3. **Parallel cloud sessions.** One session per participant (each downloads the dataset, runs SOMATA and the comparisons for its participant and
   pushes the JSON/result files to a branch) finishes in ~3–4 h wall time, at ~10× the compute of one session.

## 6. Main analysis (all ten participants; in the paper, Tables 2-3 and Fig. 7)
Fully causal pipeline: buffered bandpass and SSR features, past-only context (−400…0 ms), nested PLS (grid 4–12, 3 inner folds).
Also the offline Verwoert pipeline and the ±200 ms context. 21 configurations × 10 participants, run on 9 cloud sessions + this machine.
Tables: `stats_contrasts.py --preset main`, `summarize_main.py`; figure: `plot_main.py`.

| past-only, mean r over 10 participants | causal bandpass (buffered) | matched bandpass | SSR (causal) | offline bandpass (Verwoert) |
|---|---|---|---|---|
| high gamma only | 0.736 | | | 0.740 |
| amplitude (HG + LP amp. for bandpass) | 0.725 | 0.729 | 0.729 | |
| + LF phase | 0.755 | 0.753 | 0.753 | 0.763 |
| + PAC | 0.755 | 0.756 | 0.756 | 0.764 |
| + phase-resolved PAC | 0.755 | | 0.752 | |
| ±200 ms context (+ LF phase / + PAC) | | | 0.765 / 0.765 | 0.773 / 0.772 |

Key contrasts (Δr, 95% CI over participants; p_FDR within family):
* SSR vs causal bandpass: amplitude +0.003 [−0.007, 0.013]; + phase −0.002 [−0.010, 0.007]; + PAC +0.001 [−0.006, 0.008]; all n.s., 3–6/10 favour SSR.
* SSR vs matched bandpass: |Δr| ≤ 0.0005 at all three levels (CIs within ±0.015) — the estimator does not matter at fixed frequencies.
* Causal vs offline: buffered bandpass −0.004 (HG) and −0.008 (HG + LP), p_FDR = 0.012, 9/10; SSR −0.008 to −0.011 vs offline, p_FDR 0.055–0.12.
* LF phase gain: SSR +0.024 [0.002, 0.047] (8/10, p = 0.021, p_FDR = 0.16); bandpass HG + LP vs HG +0.019 [−0.001, 0.039] (p_FDR = 0.16).
* PAC: +0.003 (SSR), +0.000 (bandpass); phase-resolved PAC −0.004 / −0.000. No gain from cross-frequency features.
* Context: no consistent effect (all p_FDR ≥ 0.29); ±200 ms slightly better for sets with LF phase, past-only better for HG only (6/10).
* n_comp: grid edge 4 chosen in 13.6 % and 12 in 7.3 % of outer folds; HG-only sets choose 4 in half the folds (possible slight underestimate; a
  grid starting at 2 would settle this).

What changed relative to the draft: the draft's SSR-vs-bandpass parity holds in the causal setting, but the draft's significant gains from LF
features (p_FDR = 0.009) are not significant after FDR in the causal analysis (p_FDR = 0.16), and the PAC conclusions are now negative.

## 7. Why the old and new results look so similar
The draft's bandpass features came from a 409-tap FIR filter applied causally (199 ms delay) and were stacked with
±200 ms context, so the decoder saw bandpass activity from −400 to 0 ms relative to each audio frame — exactly the
past-only window of the new analysis. Its SSR features (delay of a few ms) were stacked ±200 ms, i.e. −200…+200 ms.
* Rerun of the draft's HG pipeline (`results/old_pipeline/`, FIR causal, ±200 ms, nested PLS) vs the new configurations:

  | new configuration | mean r | mean \|Δ\| to old | max \|Δ\| | r across participants |
  |---|---|---|---|---|
  | offline (Verwoert) HG, past-only | 0.740 | 0.008 | 0.017 | 0.999 |
  | buffered causal HG, past-only | 0.736 | 0.005 | 0.019 | 0.997 |
  | offline HG, ±200 ms | 0.718 | 0.034 | 0.085 | 0.914 |

  (old pipeline mean r = 0.732; published with fixed n_comp = 6: 0.728.)
* Old SSR numbers (±200 ms; 0.719 / 0.763 / 0.765) ≈ new SSR with ±200 ms (0.724 / 0.765 / 0.765).
* So the draft compared SSR(−200…+200 ms) with bandpass(−400…0 ms). The 199 ms delay looked dramatic in the lag
  analysis (r ≈ 0.1 at zero lag) but a delay only shifts the neural window; it does not remove information, and the
  temporal context has little effect on average (family D), so the old comparison still came out at parity.

## 8. Low-frequency 'phase' features: what they carry (post hoc, `lf_phase_analysis.py`)
* sub-01, median over 127 channels: window-mean low-passed voltage (LMP) explained by the same window's bandpass
  [LP amp, sin, cos] with R² = 0.80 (causal) / 0.81 (offline); by SSR low-frequency oscillator features R² = 0.81;
  by LP amplitude alone 0.03. Buffered vs offline LP phase: median |Δφ| = 18°, cos-feature r = 0.97; phase
  concentration within a 50 ms window 0.92 (the 50 ms average smooths little); 50 % of 0–20 Hz power < 4 Hz.
* Decoding control HG + LP amp + LMP (buffered, past-only, nested): r = 0.762 vs HG + LP (phase) 0.755
  (+0.007 [0.002, 0.012], p = 0.004, 8/10), vs SSR amp + phase 0.753 (+0.009, p = 0.02), vs HG 0.736 (+0.026, p = 0.008,
  9/10); equals offline HG + LP (0.763). → the useful low-frequency information is the slow voltage.
* Narrowband phase accuracy (reference: offline zero-phase matched bandpass at each SSR oscillator's band), sub-01:
  SSR 29° / 22° / 22° / 48° vs buffered matched bandpass 60° / 61° / 59° / 70° median error for 0–4 / 4–8 / 8–13 / 13–20 Hz.
  All participants (2298 LF oscillators): SSR 27° vs bandpass 52° median error; SSR more accurate for 93 % of oscillators
  (77–99 % per participant); by band 26/24/26/46° vs 50/51/52/68°. Files in `results/lf_phase/`.
* Interpretation: SSR gives much better causal narrowband phase, but the linear spectrogram decoder uses the slow
  voltage, which both frameworks (and the LMP) provide; the 50 ms average is not what makes them equal.

## 9. Regenerated figures (`figure_inputs.py`, `paper_figures.py`; numbers in `paper/figure_numbers.txt`)
Model fits, single-channel example (now sub-01 ch 6), SSR-vs-bandpass correlation grid (offline envelope), feature–audio
correlations (neural window 200 ms before the audio; the notebook's version had this lead by accident), PLS weights
(decoder fitted to all data), SOMATA templates, n_comp heatmap (replaces the old grid search), fold stability, zoomed and
per-participant spectrograms (all ten, ~250 kB each) and error-track correlations — all from the causal main analysis.
Predictions are recomputed with the per-fold n_comp of the nested runs and match the committed results exactly.

## 10. Open TODOs (in order of importance)
1. ~~SOMATA illustration figures are schematic and were not regenerated.~~ Done in §13 (`plot_somata_example.py`).
2. Optional: extend the PLS grid down to 2 components for the HG-only sets; Kalman-smoother (offline) SSR as the non-causal
   SSR reference; LMP as a planned feature set in a confirmatory analysis.
3. Forward-chaining stability analysis (train early, test later) if parameter stability is to be claimed strongly.
4. Author list (R. Cavill?), affiliations, funding, CRediT, code DOI.

## 11. Timeline: where each pipeline looks and where the information is (`timing_analysis.py`)

Figure: `paper/images/timing_overview.png` (Fig. 9; last Results section "Timing of the features and of the speech-related information", with a Methods subsection, a sentence in the abstract and the Latency part of the Discussion). Results in `results/timing/`.

**Footprints (measured with 30 ms high-gamma bursts through the actual feature code).** Feature delay: earlier
409-tap FIR 200 ms; SSR high-gamma oscillators of sub-01 11 ms (range 2–18 ms; group delay over all participants
median 6 ms); buffered causal bandpass peak at 0 ms with a one-sided tail (centre of mass 31 ms; it cannot see
the future); offline 0 ms. With the context stack, the decoder input for one audio frame covers about
−400…0 ms for the earlier bandpass, the buffered bandpass, SSR past-only and the offline reference, and
−200…+200 ms for the earlier SSR. Last neural sample needed: +225 ms for both earlier pipelines, +25 ms (end of
the current window) for both causal main pipelines.

**SSR delay by frequency (group delay, all participants, median):** <4 Hz 95 ms, 4–8 Hz 45 ms, 8–13 Hz 30 ms,
13–30 Hz 29 ms, 30–70 Hz 22 ms, 70–170 Hz 6 ms.

**Cost per 10 ms frame, sub-01, 127 channels, one core:** buffered bandpass (filtfilt + Hilbert on 400 ms) 5.2 ms
for high gamma, 8.1 ms with the low-pass branch (95th percentile 11.3 ms); steady-state SSR update 0.11 ms.

**Where the information is (delay-free offline features, n = 10).**

* The log-mel spectrogram is slow: autocorrelation 0.79 at ±100 ms, 0.59 at ±200 ms, 0.25 at ±400 ms.
* One 50 ms window per channel: high gamma decodes best 150 ms before the audio (r = 0.56; 0.55 at −200 ms,
  0.52 at 0 ms, 0.45 at −400 ms, 0.32 at +200 ms; half-height −500…+100 ms). LMP peaks at 0 ms (r = 0.67) and is
  nearly flat (0.59–0.67 from −400 to +200 ms). Other bands 0.24–0.28 with flat profiles. The best high-gamma lag
  ranges from −250 to 0 ms across participants.
* Sliding the 9-window context (PLS, 8 components): high gamma 0.544 / 0.663 / 0.738 / 0.739 / 0.719 / 0.601 at
  centres −600 / −400 / −200 / −100 / 0 / +200 ms; with LMP 0.635 / 0.717 / 0.772 / 0.777 / 0.769 / 0.718. The
  values at −200 and 0 ms reproduce the main analysis (offline HG 0.740 past-only, 0.718 with ±200 ms).
* Past-only minus ±200 ms: high gamma +0.019 on average, but −0.043 to +0.092 per participant; with LMP +0.003
  (−0.041 to +0.034). Best centre per participant: −300 to 0 ms (high gamma), −200 to +100 ms (with LMP).

**Reading.** Timing matters (r drops by 0.14 to 0.2 when the window is moved 400 ms off the peak), but the peak
is broad and lies between the two windows that were compared, so the 200 ms shift of the earlier bandpass
features cost almost nothing on average. Within the main analysis the remaining timing difference between SSR
and the buffered bandpass is about 10 ms.

## 12. Figure style (`figstyle.py`)

All result figures drawn by the scripts of this repository now use the shared style file (copied from
`mssr_burstiness/scripts/figstyle.py`): 12-in canvas (narrower figures are drawn on a proportionally narrower canvas
and included at the same fraction of the text width), 12/14/16 pt text, panel letters, colour by framework (SSR
blue, buffered bandpass orange, matched bandpass aqua, offline reference grey, earlier FIR pipeline violet), and
no analysis details inside the panels. Details that were printed in the panels (medians, slopes, component counts,
template counts, statistics insets, subtitles) were moved to the captions or are in `paper/figure_numbers.txt`.
No analysis was rerun; figures were redrawn from saved results, features and predictions.

Not restyled (not drawn by these scripts): the two pipeline schematics (Fig. 1), the SOMATA illustration and
likelihood panels (Fig. 2), the electrode-location figure adapted from Verwoert et al., and unused images in
`paper/images/`. The appendix spectrogram figure was split in three (four panels per page) because the restyled
panels are taller.

Later changes: panel A of the timing figure shows only the pipelines and contexts of the main analysis (buffered
bandpass, SSR and offline bandpass with past-only context; SSR and offline bandpass with ±200 ms context); the
earlier FIR pipeline is mentioned in the text only. The sub-01 spectrogram excerpt (formerly Fig. 8) was removed;
the full-length spectrograms of all participants remain in the appendix.

## 13. Standalone revision (no references to the earlier draft)

The paper now describes only the pipelines of the present analysis. Removed from the text, figures and tables:
the 409-tap causal FIR bandpass of the earlier draft (filter figure B/C, timing methods and footprint, Results and
Latency discussion), the SSR models with the ±200 ms context (Table 2 column, contrast family D, main-results
panel C, timing panel A), the earlier un-notched SOMATA run (39 % template channels), the earlier non-nested PLS
search, the "pilot participant" streaming-IIR comparison and the rerun of the old pipeline. The ±200 ms context is
kept for the offline Verwoert pipeline only, as the link to the original framework (family D now has two contrasts,
p_FDR = 0.236 for both; families A, B, C and E are unchanged because the correction is within family).

* Fig. 1 is a new schematic of this paper's pipeline and the four feature extractors (`plot_pipeline_schematic.py`),
  replacing the figures adapted from Angrick et al. 2021 and Wodeyar et al. 2021.
* Fig. 2 (SOMATA) was regenerated with the current pipeline for sub-01 channel 29 (`plot_somata_example.py`; fit in
  `results/somata_example_sub-01_ch029.npz`). The rerun reproduces the committed SOMATA model exactly. The old
  images were from the un-notched pipeline (notches only at 50/150/250/350/450 Hz). The example shows the
  high-gamma rule: the knee model (3 oscillators) tops out at 69.7 Hz, so the search moves on; the 5-oscillator model
  is selected by the one-model look-ahead. That look-ahead rule (next model adds a high-gamma oscillator > 5 Hz away
  from all selected ones) is in `run_somata_single_channel` but was missing from Methods and Algorithm 1; both now
  state it. The selection rule now lives in `notebookfunctions.select_somata_model` (behaviour unchanged).
* Runtime: the Apple M1 per-sample Kalman benchmark (earlier implementation) is replaced by a streaming benchmark
  of what the paper uses (`benchmark_runtime.py`, results in `results/timing/runtime_streaming.csv`; one core,
  2.3 GHz Xeon VM, Python 3.13, NumPy 2.5, SciPy 1.18). Per 10 ms frame: SSR state update + window features +
  stacking/read-out 0.40-1.38 ms (median 1.05, p95 at most 2.1); buffered bandpass 3.2-6.9 ms (median 6.3, p95 up
  to 10.1). The streaming SSR features equal the offline extractor on sub-01 (max relative difference 1e-13).
* Appendix B: the per-participant template counts and the description of the template peaks were from the earlier
  pipeline (428 channels); they now match Methods and the template figure (227 channels).
* Methods state that all SSR features were computed with the steady-state filter (the `run_comparisons.py` default).
* Unused images removed from `paper/images/`.

## 14. Restructuring of the repository

The code was reorganised into a package (`src/ssr_decoding/`), scripts, notebooks and tests; `docs/REPRODUCING.md` lists the command for every
table and figure. The style file is `src/ssr_decoding/figstyle.py`, an unchanged copy. All tables, quoted numbers and figures are identical to
those of the version before the restructuring, on the committed results and on synthetic recordings.

**Corrected in the manuscript**

| Where | Was | Now | Source |
|---|---|---|---|
| Results, oscillators with a delay above 500 ms | below 3 Hz | below 4 Hz (three lie at 3.2–3.5 Hz) | `results/filters/filter_summary_*.csv` |
| Results, causal − offline HG, 95% CI | −0.007 to −0.001 | −0.006 to −0.001 | Table 3 |
| Results, runtime of the SSR state update | 0.14–0.53 ms | 0.14–0.52 ms (maximum 0.52499) | `results/timing/runtime_streaming.csv` |
| Results, model selection: smallest / largest number of components | 13.6% / 7.3% (included the SSR sets with ±200 ms) | 15.5% / 6.9% (feature sets of Table 2) | `results/all/*nComp.npy` |
| Appendix C, largest number of components | 7% of all folds | 5% of the folds in Figure 11 | `results/all/*nComp.npy` |
| Limitations, amplitude-only SSR − HG per participant | from −0.029 | from −0.030 | `results/all` |

Appendix C and Figures 13–15 are now referred to in the text, all figures appear before the acknowledgements, plots are included as vector
graphics, and the open points of the back matter are marked as red TODOs like the others.

**Images** were renamed to describe their content, e.g. `SSR_model_fits_all_subjects` → `ssr_model_fits`, `hyperparameter` →
`pls_component_selection`, `sub-01_spectograms_vertical` → `spectrograms_sub-01`.
