# Paper 2 — pre-registration (frozen 2026-12-15)

Status: **frozen on 2026-12-15** by the commit tagged `paper2-prereg-v1` in the private paper-2 repository (local, never
pushed), before the first sealed-test cell was scored (`STUDY_DESIGN.md` section 9). The OSF deposit of the same text is made by
the owner. On 2026-12-15 the owner delegated the decisions this file left open ("continue until the paper is finished"); they
are recorded in sections 5, 6, 8 and 9. After the tag, every change is listed under "Deviations" in the paper.

Sections 1–7 of `STUDY_DESIGN.md` are part of this registration as they stand at the tagged commit. This file adds what those
sections leave open: which hypotheses are confirmatory, the split rule and its salt, what "sealed" means in practice, the
primary comparisons, and the decisions still to be made before the freeze.

## 1. Confirmatory, pilot-informed, exploratory

| Hypotheses | Status | Why |
|---|---|---|
| H1, H3, H4 | Pre-specified, pilot-influenced | Text unchanged since commit `80da086` (2026-10-05), written before pilot P0 (2026-10-09). The pilots P0–P2 later used the same sources on random or lineage halves, so the direction of some effects was seen in exploratory form; no pilot touched the sealed partitions defined below, which did not exist yet. Tested as primary comparisons (section 5). |
| H2, H5 | Pre-specified, pilot-influenced; secondary | Same history as H1. H2 is reported inside RQ1 without a test; H5 (version ladder) is outside the paper's scope. |
| H9, H10 | Pilot-informed | Written on 2026-12-08 after pilots P2/P3 on the same corpora. Tested on the sealed partitions with the conditions and parameters fixed in `pilot/p2_transform.py` (section 9.6); reported as pilot-informed, not as independent confirmation. |
| H6, H7, RQ5–RQ8 | Exploratory | Secondary questions; reported without multiplicity claims. |

## 2. Data

Sources, roles and licences: `DATA_MANIFEST.md` and `STUDY_DESIGN.md` section 3. The file-level manifest is built from the
downloads by `tools/build_canon.py` and `tools/build_manifest.py` (path-free IDs, SHA-256 of the source member and of the
stored PCM, lineage, licence, original format). Exclusions fixed before any score:

- macOS resource-fork entries inside `FakeMusicCaps.zip` (`__MACOSX/`, `._*`);
- Echoes files that its `dataset_manifest.csv` does not list (24), and two Echoes files whose three Cyrillic reference titles
  collapse to one file name, so their reference is not unique;
- members that fail to decode (listed in the manifest build log, never dropped silently);
- for Echoes' bona fide references (R4), the 5 titles that FMA holds twice in the `large` subset only are kept but flagged
  `ambiguous`; the paired analysis E6 reports results with and without them.

MUSIC8K is used only as unseen-generator test sets (decision D9).

## 3. Splits

- Unit: the lineage group. Groups are connected components of shared lineage keys (artist for FMA, MTG-Jamendo and Song
  Describer; prompt for SONICS and AIME, AIME's MTG-Jamendo reals included; MusicCaps caption for FakeMusicCaps; reference track
  for Echoes), plus two kinds of links: an Echoes fake and the FMA artist of its reference track, and the pairs found by the
  de-duplication audit (`audit/lineage_links.csv`).
- Rule: `u = int(SHA-256("fd115544078b7fc2|" + group)[:15], 16) / 16^15`; train if u < 0.60, calibration if u < 0.75, test
  otherwise (`tools/make_splits.py`). The salt was drawn on 2026-12-10, before any detector score on these files existed.
- Partition sizes per source and label: `audit/splits_summary.csv`, copied into the frozen version of this file.

## 4. What "sealed" means

- Label-free preprocessing may touch test files: decoding, the canonical store, the format census, feature and embedding
  extraction with frozen models.
- No model is fitted on, tuned with, or scored on a test file before the tag. Scalers, PCA, feature selection, thresholds and
  hyper-parameters use training or calibration partitions only (`STUDY_DESIGN.md` section 7).
- The first script that scores test rows checks for the tag and logs the opening time.

## 5. Primary comparisons (Holm family)

Confirmed 2026-12-15. Seven tests form one Holm family at α = 0.05; everything else is exploratory. All use the sealed test
partitions, with models, scalers, layers and thresholds fitted on training or calibration partitions only (section 9). Each
p-value is one-sided from the 2,000 paired lineage-bootstrap replicates of section 9.5: (1 + replicates on the null side) /
2,001.

1. H1 (R1+lp7). Per system, Δ_gen = mean AUROC of the in-domain cells minus mean AUROC of the generator-shift cells; Δ_real the
   same for the real-shift cells (section 9.3). Test: (Δ_real − Δ_gen) of AURIS-47 minus the mean of (Δ_real − Δ_gen) over the
   four frozen-SSL systems is greater than 0.
2. H3 (R1+lp7). Source-fixed threshold at 5 % FPR on the calibration reals of the training pair (policy P2-5). For every system
   among S1, S5, S6, S8, S9, the TPR on at least one held-out generator (generators of the other fake sources and of MUSIC8K) is
   below 0.5. Per system p = share of replicates in which the minimum TPR over held-out generators is at least 0.5; the H3
   p-value is the largest over systems.
3. H4a (R0). The nuisance-only system S0 (LightGBM head) reaches AUROC ≥ 0.70 on at least one of the eight in-domain pairs. Per
   pair p = share of replicates with AUROC below 0.70; the H4a p-value is 8 × the smallest (Bonferroni inside the test).
4. H4b. AURIS-47 loses AUROC under equalisation: the mean over the eight in-domain cells of AUROC(R0) − AUROC(R1+lp7) > 0.
5. H9a (R1+lp7). At the clean threshold, the FPR of human probes at EnCodec 1.5 kbit/s minus the FPR at EnCodec 24 kbit/s,
   averaged over the four SSL systems, is greater than 0. The pattern over 24, 6, 3 and 1.5 kbit/s is reported per system.
6. H9b (R1+lp7). Delivery codecs (MP3 64 and 128, AAC 128, Opus 64) keep the FPR of human probes within ±0.01 of the clean
   FPR: two one-sided tests with margin 0.01 per codec and SSL system; the H9b p-value is the largest of them.
7. H10a (R1+lp7). Hard negatives lower the FPR on a held-out production-tool condition (section 9.7): the mean over the held-out
   tool conditions and the four SSL systems of FPR(base) − FPR(hard negatives) is greater than 0.

H10b (no gain on a held-out codec family) is a claim of absence and is reported with its interval, not tested. The conformal and
Mondrian thresholds of H10 (E14) and every AURIS-47 result of E12 are exploratory.

## 6. Bandwidth and the headline regime

The E0 census (`tools/e0_census.py`, 2026-12-10; bandwidth = highest frequency within 60 dB of the spectral peak of the stored
window, medians per generator) shows that much of the fake data is distributed band-limited:

- SONICS: 16 kHz mono MP3 at 36-38 kbit/s; every file stops at 7.26-7.30 kHz, the low-pass of the MP3 encoder.
- FakeMusicCaps: 16 kHz WAV; 7.68-8.00 kHz.
- AIME: AudioLDM 2 (Large and Music) and Mustango at 16 kHz (8.00 kHz); the other nine generators at 32-48 kHz.
- Echoes: AudioLDM and SongGen at 16 kHz MP3 (7.28 and 7.29 kHz); the other eleven generators at 32-48 kHz, most of them
  128 kbit/s MP3 with the encoder's 16 kHz low-pass.
- Real sources are full band: FMA 18.2 kHz, MTG-Jamendo 18.2 kHz, Song Describer 19.7 kHz, the AIME real class 19.2 kHz;
  MusicNet (older recordings) 9.5 kHz.

On the 44.1 kHz store, energy above 7.3 kHz alone separates SONICS from the real corpora.

Decision (confirmed 2026-12-15): the headline regime is R1+lp7, a low-pass below the band edge of the narrowest sources for every file, on top of
silence trimming, loudness normalisation and the peak limit (section 7). The first proposal was an 8 kHz low-pass (a round
trip through 16 kHz). It is not enough: it keeps real files up to 7.8 kHz, 0.5 kHz above the SONICS edge. In a check on 60
windows per source (`tools/check_lowpass.py`, output `D:/paper2_data/audit/lowpass_check.csv`), the 60 dB bandwidth after
it still separated SONICS from FMA and MTG-Jamendo at AUROC 0.918, the 16 kHz Echoes generators at 0.925 and FakeMusicCaps at
0.813. After lp7 (a round trip through 14 kHz) the same measure gave 0.333, 0.510 and 0.620: it now reads spectral tilt
inside the 270 Hz transition band, not a band edge (0.333 means SONICS sits slightly above the real files). The energy
between 6.9 and 8 kHz fell to about −125 dB relative to 0.1-6 kHz for every source.

Files whose own bandwidth is narrower than the lp7 band keep that difference (10th percentiles: FakeMusicCaps MusicGen and
MusicLDM 4.9 kHz, AIME MusicGen Small 4.8 kHz and Suno v3.5 4.3 kHz, MusicNet 6.0 kHz); the nuisance probe of H4 measures
how much it is worth. R0 (raw, full band) is the sensitivity regime that measures the whole bandwidth shortcut. The 44.1 kHz
store stays as decided on 2026-12-07, because E12 (codecs, low-pass conditions) and AIME/MUSIC8K need the full band. Table II
gives the census per source and generator.

## 7. How the regimes are implemented (`tools/canon_io.py`)

Section 3.4 of the design names the regimes; these are the settings, fixed before any score:

- R1: leading and trailing silence trimmed (25 ms frames more than 60 dB below the loudest frame, then to the first and last
  sample above that level); the 10 s window cut from what is left; a trimmed file shorter than 10 s filled by repeating it,
  never by zeros; loudness to −14 LUFS (BS.1770 integrated, pyloudnorm); a sample-peak limiter with a −1 dBFS ceiling (gain =
  10 ms moving average of the 20 ms moving minimum of the gain each sample needs, so the ceiling holds at every sample).
  Limiting lowers the loudness of very peaky windows slightly below −14 LUFS (−14.9 LUFS was the lowest in a 31-window check);
  the achieved loudness is reported.
- lp7: low-pass by a round trip through 14 kHz (soxr, very high quality): flat to 6.55 kHz (within 0.1 dB), 3 dB down at
  6.62 kHz, 60 dB down by 6.82 kHz (measured on white noise); applied after the window is cut and before loudness is
  measured. The limiter's ceiling holds at the store rate; resampling to a model's rate can move peaks by about 0.1 dB.
- An unknown regime step is an error (`canon_io.load_window`), so a misspelt regime cannot silently skip a step.
- Length: the SSL models always get exactly 10 s (R1 fills by repetition, R0 by zeros). AURIS-47 and the nuisance
  descriptors take the window at its own length, without padding or repetition, as the first paper's extractor did.
- R0: the stored window as it is; a file shorter than 10 s is zero-padded, as the store holds it.
- Every system runs under R1+lp7 (headline) and R0. H4 compares AURIS-47 before and after equalisation, so AURIS-47 is
  extracted under both regimes; its vocal analysis (librosa pYIN) costs about 11 s of CPU per 10 s window with vocals, so each
  regime takes about 14-17 h for the analysis sample, and the two regimes run on consecutive nights.

## 8. Deviations from `STUDY_DESIGN.md` so far

- Canonical store keeps one 30 s centre window per file; the 10 s main window is its centre and the sensitivity crop its first
  10 s (section 3.3 asked for a second crop position; full-length analyses read the original archives).
- MTG-Jamendo artist IDs come from `data/raw_30s.tsv` of the MTG-Jamendo repository at commit `cafd8e2`, fetched on 2026-12-10
  (SHA-256 `4673e719…01fe784`).
- Files left out at decoding (`tools/build_canon.py`; FFmpeg 9.0.1 agrees on each): 23 of the 25,000 FMA medium files.
  15 are truncated stubs of 0.9-1.8 KB; 5 (folder `098`) are broken MP3 streams that FFmpeg decodes for only 0.5-6.6 s;
  2 are digital silence (−91 dB); 1 (`107535`) is stereo with its channels in opposite phase, so the mono downmix of the
  store is silent although the stereo file peaks at −12.1 dB. One more FMA window decodes but is silent (peak 0) and is
  left out by the silence rule (`audit/silent_windows.csv`). Two Echoes MusicGen files (`_musicgen_ATA_001.wav`,
  `_musicgen_TTA_001.wav`) decode but stay out of the manifest: three Cyrillic reference titles collapse to the same file
  name in Echoes' `dataset_manifest.csv`, so their reference track, and with it their lineage, is ambiguous.
- Decoding: 8 of the 67 range-read Echoes references have 835 zero bytes between the ID3 tag and the first MPEG frame;
  libsndfile cannot identify them from memory, so the build reads such a file again through a temporary file with its
  extension (same decoder). Memory and file decoding gave identical samples on five other references.
- De-duplication (`tools/dedup_audit.py`) fingerprints the whole original file of every row, not only the stored window,
  so a duplicate is found wherever it sits in a long track.
- Overlap with the paper-1 pool (`tools/overlap_audit.py`): Chromaprint of each pool file (all 5,197; the first paper
  analysed 5,195) against the whole original of every paper-2 file. Pool files are identified by their path below the pool
  root, because file names repeat across genre folders. A first version matched log-mel frames against the stored 30 s
  centre windows and missed pool clips cut from elsewhere in the track (Echoes clips are the first 30 s of each file).
- Link threshold: LINK_BER was set to 0.30 from equal-length prints at one alignment. With whole files the audits keep the
  best of hundreds of shifts, which reaches low rates by chance: on the first run (2026-12-10) 0.30 linked 1,026 of 6,206
  candidate pairs and joined 411 lineages into one group, and the same pairs aligned with one print reversed in time gave
  802 links. `tools/calibrate_link.py` sets the threshold by a rule written before the null was computed (its 0.1 % quantile,
  rounded down): 0.09, with 213 observed links against 6 in the null (`audit/link_null.csv`). The audits were run again
  with it; no detector had been trained or scored.
- Bandwidth check before the splits: `tools/check_lowpass.py` ran on 2026-12-10 at 11:35, before the partitions existed
  (`splits.csv` 12:45). It drew 60 windows per group at random (300 windows) and computed, with the labels, the AUROC of
  two signal measures (60 dB bandwidth, energy at 6.9-8 kHz); no model was fitted. Its result moved the headline low-pass
  from 8 kHz to lp7 (section 6). Of the 300 windows, 86 now fall in the test partition, 35 in calibration and 179 in
  training. The confirmatory results are also reported with those 86 test windows left out.
  Rerun on 2026-12-12 with training and calibration windows only (`check_lowpass.py --partitions train,calibration`, new
  draw of 60 windows per group: 253 training, 47 calibration, 2 shared with the first run; output
  `audit/lowpass_check_train_calibration.csv`). After lp8 the 60 dB bandwidth still separated SONICS, the 16 kHz Echoes
  generators and FakeMusicCaps from FMA and MTG-Jamendo at AUROC 0.951, 0.953 and 0.805 (first run 0.918, 0.925, 0.813).
  After lp7 it gave 0.302, 0.458 and 0.529 (first run 0.333, 0.510, 0.620), and the energy at 6.9-8 kHz 0.318, 0.463 and
  0.514, with medians between −124 and −130 dB relative to 0.1-6 kHz. The lp7 decision holds. SONICS keeps a small residual
  (AUROC about 0.30 on both measures, that is 0.70 with the direction reversed: median bandwidth 6,735 Hz against 6,718 Hz for
  the real corpora); the nuisance probe of H4 measures what it is worth to a detector.
- Scope (decided 2026-12-15, delegated by the owner): RQ1 with RQ2 inside it, RQ3, RQ4, RQ9 and RQ10. RQ5–RQ8 are not
  tested. Systems S2, S3, S4, S7, S10, S11 and S12 are dropped: S7 and XLS-R 2B do not fit the 4 GB GPU and the time left, S2,
  S3 and S4 were never built, and S10 and S12 are third-party detectors outside the crossed protocol. Kept: S0, S1, S5, S6,
  S8, S9.
- Real corpora in the crossed grid: FMA and MTG-Jamendo. GTZAN and SleepyJesse (decision D4) are not in the paper-2 store;
  Song Describer, MusicNet, the AIME real class and the Echoes references have 296 or fewer training windows each and serve
  as unseen real test sets. The grid is 4 fake × 2 real sources: 8 training pairs, 8 test pairs, 64 cells per system and
  regime.
- Regime R2 (uniform lossy re-encode) is not run; R0 and R1+lp7 are.
- No hyper-parameter tuning for any family (an equal budget of zero trials); the fixed settings are in section 9.4. The paper-1
  LightGBM hyper-parameters are not recorded in `manuscript/paper1_facts.csv`, so S1 uses the settings of `pilot/p0_crossed.py`.
- `research_2026-12-07/param_table.csv` holds literature parameters, not the E12 conditions; the conditions are those of
  `pilot/p2_transform.py` (section 9.6). DAC runs with all codebooks and with 2, not 9.
- H1 is tested on mean AUROC drops per shift type instead of the mixed model of `STUDY_DESIGN.md` section 6; the mixed model
  is a secondary analysis.

## 9. Analysis settings fixed at the freeze

### 9.1 Data

- Analysis sample only (`canon/splits.csv`, `in_sample` true: 34,447 windows). Models are fitted on training partitions,
  thresholds and calibration policies use calibration partitions, and every reported cell uses test partitions.
- Fake sources: SONICS, FakeMusicCaps, Echoes and the AIME AI class. Real corpora of the grid: FMA and MTG-Jamendo. Unseen test
  sets: MUSIC8K (generators); Song Describer, MusicNet, the AIME real class and the Echoes references (human).
- Windows that overlap the paper-1 pool stay in; results without them are a sensitivity analysis.

### 9.2 Systems and inputs

- S0: the 23 numeric descriptors of `features/nuisance_r0.csv` (the file as delivered; the same table in both regimes).
- S1: the 47 AURIS-47 feature columns of `features/auris47_<regime>.csv` (without id, window_s, vocal_error, error).
- S5 wav2vec2-base, S6 XLS-R-300M, S8 MERT-95M: mean-pooled hidden states of one layer (`features/<model>_<regime>.npy`). The
  layer is chosen per model before any test score: highest mean in-domain AUROC over the eight training pairs in 5-fold
  lineage-grouped cross-validation on training partitions under R1+lp7, ties to the later layer; it is used in every cell
  and regime. S9 CLAP (music): the 512-dimensional audio embedding.
- Non-finite inputs are imputed with the training median and counted per system.

### 9.3 Cells

- Training pair (F, R): training windows of fake source F against training windows of real corpus R. Test pair (F', R'): test
  windows of F' against test windows of R'. Shift types: in-domain (F' = F, R' = R), generator shift (F' ≠ F, R' = R), real
  shift (F' = F, R' ≠ R), joint shift (both differ).
- Each cell draws n = min(500, smaller class) windows per class 20 times with fixed seeds; the cell value is the mean over
  draws and the draw SD is reported.

### 9.4 Heads (fixed, no tuning)

- S5, S6, S8, S9: StandardScaler and L2 logistic regression (C = 1, lbfgs, max_iter 5,000), class_weight balanced.
- S0, S1: LightGBM (n_estimators 300, learning_rate 0.05, num_leaves 31, subsample 0.8, subsample_freq 1, colsample_bytree
  0.8), class_weight balanced, 10 seeds, score = mean over seeds. S0 is also reported with the logistic head.

### 9.5 Metrics and intervals

- AUROC, TPR at 1 % and 5 % FPR, EER, and FPR and TPR at a fixed threshold. AUROC below 0.5 is flagged as rank inversion.
- Intervals and p-values: 2,000 bootstrap replicates that resample lineage groups within each test source and label, with the
  same replicate indices for every system and condition (paired).

### 9.6 E12 processed-real audit

- Probes: one window per lineage group, drawn with seed 0. Human test probes: FMA and MTG-Jamendo up to 300 each, all groups of
  Song Describer, MusicNet, the AIME real class and the Echoes references. Fake test probes: up to 100 per fake source and
  MUSIC8K. Human training probes for E13: up to 300 each from the training partitions of FMA and MTG-Jamendo.
- Conditions (`pilot/p2_transform.py`, batches p2 and p2b): clean; tools master, lufs_m14, reverb, pitch_up1, pitch_up2,
  pitch_dn2, stretch_0.9, stretch_1.1, lp8k, lp16k, lofi, bw12k; codecs mp3_32, mp3_64, mp3_128, aac_128, opus_64,
  encodec_1.5, encodec_3, encodec_6, encodec_24, dac44, dac44_q2. A condition is applied to the stored 30 s window at 44.1 kHz;
  the 10 s centre window is then cut and the regime steps of section 7 follow, as for clean audio.
- Detector per system: trained on the training windows of all eight training pairs pooled (four fake sources against FMA and
  MTG-Jamendo), threshold at 5 % FPR on the clean calibration reals of FMA and MTG-Jamendo. Reported per condition: FPR of
  human probes, flip rate, paired logit shift, TPR of fake probes, worst-corpus FPR.
- SSL systems under R1+lp7 (headline) and, for human probes, R0 (sensitivity). AURIS-47 (exploratory, cost): human test probes
  of FMA and MTG-Jamendo, up to 100 each, R1+lp7 only.

### 9.7 E13 remedy

- Hard negatives: the pooled training set plus the processed human training probes of every condition except the held-out
  one, labelled human; threshold re-set at 5 % FPR on the clean calibration reals. Leave-one-condition-out over the twelve tool
  conditions (H10a); leave-one-family-out over the lossy delivery codecs and the neural codecs (H10b). SSL systems only.

### 9.8 Opening the test partitions

- Every script that scores test rows checks that the tag `paper2-prereg-v1` exists in the private repository and appends the
  time and script name to `D:/paper2_data/logs/test_opening.log`.
