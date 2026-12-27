## 1. Research questions and falsifiable hypotheses

Frozen before any new data are touched (see section 9, pre-registration).

| RQ | Question | Hypothesis (can be wrong) | What would refute it |
|---|---|---|---|
| RQ1 | How much of a cross-dataset AUROC drop is generator shift, real-corpus shift, or their interaction? | H1: for handcrafted features the real-corpus term is at least as large as the generator term; for frozen SSL embeddings the generator term dominates | Mixed-model variance shares where real-corpus share (handcrafted) is clearly below the generator share, or SSL shows the reverse pattern |
| RQ2 | Do handcrafted and SSL systems degrade differently, and does the ranking depend on the shift type, the metric and the window? | H2: SSL leads in-domain; under at least one shift type the gap shrinks to within one clustered CI or reverses; no system is best in every cell | One system ahead in all shift types with non-overlapping CIs |
| RQ3 | Does the threshold carry over, and which policy repairs it? | H3: a source-fixed threshold gives TPR < 0.5 on at least one held-out generator for every system; a real-anchored target-quantile threshold fixes FPR but not TPR | Source-fixed thresholds hold TPR ≥ 0.5 everywhere, or recalibration with ≤ 100 labels restores TPR for all |
| RQ4 | How much apparent detection is explained by nuisance variables? | H4: a nuisance-only model reaches AUROC ≥ 0.70 on at least one benchmark pairing; AURIS accuracy falls after loudness/bandwidth equalisation | Nuisance-only ≈ 0.5 everywhere and AURIS unchanged by equalisation |
| RQ5 | Do detectors trained on older versions catch newer ones? | H5: TPR at fixed FPR falls monotonically along each family's release order | Flat or rising TPR along the ladder |
| RQ6 (secondary) | Do human tracks of some genres bear more false positives at a fixed overall FPR? | H6: electronic/ambient/lo-fi reals have the highest FPR | Per-genre FPR within overlapping CIs |
| RQ7 (secondary) | Which layers of wav2vec2/MERT carry transferable evidence? | H7: lower and middle layers transfer better than the last layer (as reported for speech and song spoofing) | Last layer best across shifts |
| RQ8 (secondary) | What precision does a measured detector give at deployment prevalence? | descriptive | — |
| RQ9 | Do production tools and codecs that human artists use push human music over a fixed detector threshold? | H9: the FPR of human music rises as the neural-codec rate falls, while delivery codecs at platform rates (MP3 ≥ 64, AAC 128, Opus 64) stay within 0.01 of the clean FPR (P2 pilot: EnCodec 24 → 1.5 kbps gives 0.104 → 0.273 for XLS-R; DAC 2 codebooks 0.508 for MERT; pitch −2 st 0.475 for MERT, mostly on band-limited reals) | No monotone rise along the codec ladder on full-band reals, or delivery codecs as harmful as neural codecs |
| RQ10 | Does training with processed human audio, or a threshold with a finite-sample guarantee, repair RQ9, and at what TPR cost? | H10: hard negatives lower the FPR on held-out tools but not on a held-out codec family; conformal and per-channel (Mondrian) thresholds hold the nominal FPR on clean audio only | A remedy that holds the nominal FPR on every held-out family, or a guarantee that survives processing |

Scope advice (revised 2026-12-08 after P2): the paper is RQ1, RQ3–RQ4 and RQ9–RQ10, matching the three contributions in
`manuscript/main.tex`. RQ2 is reported inside RQ1. RQ5 (version ladder) and RQ6–RQ8 go to the supplement or a follow-up. The
processed-real audit stays a false-positive study of human music under a fixed list of tools; it is not grown into a general
robustness benchmark (R-risk 12 still applies to that).

## 2. Design factors

- **Fake source** F ∈ {SONICS, FakeMusicCaps, Echoes, AIME} with generator labels inside each (SONICS 5, FMC 5, Echoes 12, AIME 12).
- **Real corpus** R ∈ {FMA, MTG-Jamendo, GTZAN, SleepyJesse} (the last two are the paper-1 legacy reals; Echoes' 300 FMA references
  and AIME's 500 Jamendo clips are folded into FMA and Jamendo with their lineage IDs).
- **Training pair** (F_i, R_j): 16 pairs. **Test pair** (F_k, R_l): 16 pairs. 256 cells per system.
- Cell types: in-domain (i=k, j=l), generator shift (i≠k, j=l), real shift (i=k, j≠l), joint shift (i≠k, j≠l).
- **Splits.** Each source is cut once by lineage into train 60 % / calibration 15 % / sealed test 25 % with a published salt
  (as in ArtifactBench v2, which uses 20/10/70). Every reported cell uses the sealed-test partition of both sources; calibration
  partitions feed only threshold and recalibration policies; the test partitions are opened once.
- **Balance.** Each cell draws n_pos = n_neg (cap 500) 20 times; we report the mean and the draw SD next to the lineage-bootstrap CI.
  With 500 per class and AUROC ≈ 0.8 the Hanley–McNeil standard error is ≈ 0.014, enough to resolve ΔAUROC ≈ 0.05 in paired comparisons.
- **Systems per cell.** 12 systems (section 4) → ≈ 3,000 cells. Frozen embeddings plus a linear or GBM head make this cheap;
  fine-tuned models run on the 16 diagonal-plus-neighbour training pairs only.

## 3. Data roles, provenance and canonical preprocessing

1. **Provenance table** (E0 below): per source, licence, collection date, generator/version, original format (codec, bitrate, sample
   rate, channels), duration, lineage key (SONICS: lyrics+style pair; Echoes: reference track; AIME: prompt tag set; FMC: MusicCaps
   caption; FMA/Jamendo: track and artist), release date of the generator version (**verify each date from a primary source**).
2. **Overlap audit against the first paper's pool.** The pool (5,197 files at 16 kHz, 18 full-length curated tracks at 44.1/48 kHz; the first paper analysed 5,195 of them at 22,050 Hz) already holds Echoes 1,128, AIME 204, Suno
   audio 500, deepfake_audio 392, deepfake_audio_dataset 100, GTZAN 999, FMA 1,000, SleepyJesse 854, archive.org 18. Matching is
   by acoustic fingerprint or embedding nearest-neighbour, not by file hash (the pool was resampled). Frozen paper-1 artefacts are
   scored only on lineages with no overlap.
3. **Canonical audio.** Mono, 44.1 kHz, 16-bit FLAC store (as in Afchar et al.), fixed windows (10 s main; 30 s and full-length
   as secondary), centre crop for the main tables, a second crop position as a sensitivity check. Each extractor resamples from
   the store to its own native rate (wav2vec2/XLS-R 16 kHz, MERT 24 kHz, CLAP 48 kHz); AURIS features run at their native
   22.05 kHz, so the bandwidth effect is measured, not assumed (a bandwidth ladder at 8/11.025/16/22.05 kHz). Changed from a 16 kHz
   store on 2026-12-07: a 16 kHz store would hide everything above 8 kHz from MERT, CLAP and the codec conditions.
4. **Equalisation regimes.** R0 raw-after-resample; R1 loudness-normalised to −14 LUFS integrated (as in MuseBench) with a −1 dBFS
   limiter, and leading/trailing silence trimmed; R2
   R1 plus a uniform lossy re-encode of every file (same codec, bitrate) so container history cannot separate classes.
   The headline numbers use R1; R0 and R2 are reported as sensitivity.
5. **Legal handling.** No audio enters the repo. Only manifests (path-free IDs, SHA-256, lineage, split, licence) and scores are
   committed. Suno/Udio terms are not overridden by the dataset licences; files stay local.

## 4. Systems

| ID | System | Regime | Notes |
|---|---|---|---|
| S0 | Nuisance-only (duration, native rate, bitrate/codec, LUFS, peak, clipping fraction, leading/trailing silence, estimated low-pass cutoff, noise floor) → LR and GBM | retrain | Shortcut baseline; defines the floor |
| S1 | AURIS-47 + LightGBM | frozen (paper 1) and retrain | Paper-1 hyper-parameters; features frozen |
| S2 | AURIS-47 + stacking ensemble (11 models) | frozen and retrain | Paper-1 best ensemble |
| S3 | AURIS-invariant: feature subset chosen **only on the paper-1 pool** by invariance to loudness (±6 dB), resampling and MP3-128 | retrain | Defined before new data are touched; no re-selection on test pairs |
| S4 | Fourier fakeprint + linear head (Afchar et al. ISMIR 2025), if the public code runs | retrain | Interpretable non-SSL comparator; licence/availability to **verify** |
| S5 | wav2vec2-base frozen, mean and mean+std pooling, per-layer probes + logistic regression | retrain | Echoes-style protocol at base scale |
| S6 | XLS-R-300M frozen + logistic regression (C = 10⁶ as in Echoes) | retrain | XLS-R 2B (8.65 GB fp32) does not fit; if wanted, run on a rented GPU for the frozen-embedding step only (decision D3) |
| S7 | wav2vec2-base fine-tuned (paper-1 recipe: 10 epochs, dropout 0.3, weight decay 0.01, batch 2 × 4 accumulation, 30 s) | retrain, 5 seeds | Only on the 16 training pairs |
| S8 | MERT-v1-95M frozen + logistic regression / small MLP | retrain | Music-specific SSL |
| S9 | CLAP (laion music checkpoint) + SVM | retrain | Cros Vila protocol |
| S10 | SpecTTTra α/β/γ, 5 s and 120 s, as released | zero-shot | Native window and rate to **verify**; reported as "as released", never as retrained |
| S11 | Score-level and feature-level fusion of S1 with S5/S8 | retrain | Tests whether stacking helps or hurts under shift |
| S12 (optional) | Public third-party detectors (CLAM, Deezer fakeprint LR, ArtifactNet ONNX) | zero-shot | Only if weights, licence and size are confirmed; ArtifactNet is vendor-linked, so label it |

Tuning budget is equal per family (same number of trials, same nested grouped CV), recorded in the paper. Seeds: 5 for neural
heads and fine-tuning, 10 for GBMs.

## 5. Experiment blocks

| Block | Purpose | Output | Kill / stop rule |
|---|---|---|---|
| E-1 pilot | 200 clips per source: throughput of each extractor on the 4 GB GPU, feature-extraction cost, reproduce an in-domain sanity number (e.g. SONICS and FMC with S5/S6 land near Echoes' in-domain regime) | timings, sanity table | If extraction for all planned clips exceeds the time budget, drop S6/S8 to a subset or cut clip counts (gate G1) |
| E0 audit | Provenance, lineage keys, overlap with the paper-1 pool, duplicates inside and across corpora, format census | `audit/*.csv`, manifest hashes | Any unresolved overlap is excluded from "unseen" claims |
| E1 in-domain | All systems on the 16 diagonal cells | Table of AUROC, EER, TPR@1 % FPR with clustered CIs | — |
| E2 crossed matrix | 256 cells × systems | Heatmaps, shift-type bars, variance decomposition (mixed model: random effects for training pair and test pair; fixed effects for shift type) | H1/H2 evaluated here |
| E3 null tasks | Real-vs-real (R_j vs R_l) and fake-vs-fake (F_i vs F_k) with the same features | AUROC of corpus/source identification per system | If a system separates two human corpora with AUROC ≥ 0.9, its "detection" is partly corpus identification |
| E4 shortcut ladder | S0 → S1/S3 → S5–S9 under R0/R1/R2 | Ladder figure; Δ per equalisation step | H4 evaluated here |
| E5 codec round-trip control | Pass real clips through EnCodec 24 kHz (3, 6, 24 kbps) and DAC 44 kHz; score real vs reconstruction | Whether each system detects decoders or pipelines; content- and era-matched positives | If systems that score ≥ 0.95 on SONICS fail here, report as pipeline detection |
| E6 paired Echoes analysis | Echoes audio-to-audio fakes vs their FMA references | Paired score differences, sign test, per-provider results | — |
| E7 threshold policies | P1 source Youden, P2 source fixed FPR 5 %/1 %, P3 target real-quantile 95 %/99 % (and its conformal form, E14), P4 few-shot recalibration with k ∈ {10, 25, 50, 100} labelled target clips (200 repeats), P5 prior-shift correction | Realised vs nominal FPR/TPR, ECE, Brier, slope/intercept per held-out generator | H3 evaluated here |
| E8 version ladder | Train on versions ≤ t, test on later ones inside Suno and Udio families (and open families where dates are verified) | TPR@1 % FPR vs release order | If dates cannot be verified, run as "ordered by version label" and say so |
| E9 layer-wise | Per-layer probes of S5/S6/S8 under generator shift | Layer curves with CIs | — |
| E10 genre parity | Per-genre FPR of reals at fixed overall FPR | Parity table with Wilson/bootstrap CIs | Genres with fewer than 50 clips are withheld |
| E11 deployment | PPV and NPV at prevalence 1/10/28/44/50 % from measured TPR and FPR with CIs | PPV curves | Prevalence anchors from Deezer's newsroom (primary, checked 2026-12-12): 28 % of daily deliveries on 2025-09-11 (with about 10 % in January and 18 % in April 2025 in the same notice's FAQ), 44 % on 2026-04-20, more than 50 % on peak days (June 2026) on 2026-07-21. 1 % is an assumed low-prevalence setting, not a Deezer figure. These are shares of uploads, not of streams |
| E12 processed-real audit (main) | Human probes and fake probes, one per lineage, through 24 conditions in two families: production tools (mastering chain, −14 LUFS + limiter, reverb, pitch ±1/±2 st, stretch 0.9/1.1, low-pass 8/12/16 kHz, lo-fi) and codecs (MP3 32/64/128, AAC 128, Opus 64, EnCodec 1.5/3/6/24, DAC 2/9 codebooks); settings from `research_2026-12-07/param_table.csv` | FPR and flip rate of reals at the clean threshold, paired logit shift, TPR of fakes, worst-corpus FPR | H9 evaluated here; pilot in `pilot/P2_RESULTS.md` |
| E13 remedy | Leave-one-condition-out and leave-one-family-out training: base, hard negatives (processed reals), both classes processed | Held-out FPR/TPR and clean-audio cost | H10 (training half) evaluated here |
| E14 thresholds with a guarantee | Split-conformal order statistic k = ⌈(n+1)(1−α)⌉; Mondrian per delivery channel and per bandwidth group; calibration size n per group reported (n ≥ 1/α − 1) | Marginal and worst-group FPR, TPR, groups without a finite threshold | H10 (threshold half) evaluated here |

## 6. Metrics and statistics

- Primary: AUROC and TPR at 1 % FPR. Also: EER, PR-AUC, balanced accuracy, MCC, Brier, ECE (10 bins), calibration slope and
  intercept. AUROC < 0.5 is reported as is and flagged as rank inversion (ArtifactBench reports 0.28–0.30).
- Intervals: 2,000 lineage-clustered bootstrap replicates, label-stratified; paired bootstrap for system differences.
  Holm correction over the pre-registered primary comparisons; everything else is labelled exploratory.
- Shift decomposition: linear mixed model on AUROC (or logit-AUROC) with shift-type fixed effects and random intercepts for
  training pair and test pair; report variance shares and the generator × real interaction with CI. Cross-check with a simple
  two-way ANOVA table.
- Seed variance reported for every learned model; no seed selection.
- No test-set threshold tuning; thresholds come from training or calibration partitions only (P3 uses target-domain *real*
  calibration clips, which is legitimate because it needs no target-domain fakes).

## 7. Integrity controls (what a reviewer will check first)

1. Test partitions sealed; opening logged with a timestamp and a git tag.
2. Lineage, not file, is the split unit; chromaprint or embedding de-duplication across corpora.
3. Feature selection (S3) and hyper-parameters fixed on training partitions or the paper-1 pool before any cross cell is computed.
4. Scalers and PCA fitted on training partitions only; no fitting on pooled data.
5. Coverage reported: decode failures and non-finite outputs are listed per system, not dropped silently.
6. Revisions pinned: dataset commits, model repo revisions, package versions, seeds, `pip freeze`, device string.
7. Every number in the manuscript is generated from a stored CSV by a script; no hand-typed results.

