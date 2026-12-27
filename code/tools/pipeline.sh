#!/usr/bin/env bash
# Every step of the study in the order it runs. The folders are set in paths.py. Needs the downloaded datasets (README).
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1
R=$(python -c "from paths import RESULTS; print(RESULTS.as_posix())")
CLIPS=$(python -c "from paths import RESULTS; print((RESULTS / 'clips').as_posix())")
ENCODERS="wav2vec2-base xls-r-300m mert-95m clap-music"

embed() {  # <regime> <list> <name prefix> <name suffix>
  for m in $ENCODERS; do python extract_embed.py "$m" --regime "$1" --list "$2" --name "$3_${m}_$4"; done
}

# Corpus: canonical store, manifest, duplicates, splits
python inventory.py
python fetch_r4.py
python build_canon.py --workers 10
python verify_store.py
python build_manifest.py
python e0_census.py
python check_lowpass.py
python dedup_audit.py --workers 10
python calibrate_link.py --workers 10
python overlap_audit.py --workers 10
python make_splits.py
python check_lowpass.py --partitions train,calibration

# Features of the analysis sample
python extract_nuisance.py
python extract_nuisance.py --regime r1+lp7
for regime in r1+lp7 r0; do
  python extract_auris.py --regime "$regime"
  for m in $ENCODERS; do python extract_embed.py "$m" --regime "$regime"; done
done

# Training on the crossed grid, registered tests H1, H3, H4
python an_layers.py
python an_grid.py
python an_metrics.py
python an_metrics.py --exclude overlap
python an_metrics.py --exclude lowpass

# Processing audit and hard negatives, registered tests H9, H10
python an_e12_audio.py cpu
python an_e12_audio.py gpu
python extract_auris.py --regime r1+lp7 --list "$R/e12_list_auris.csv" --name e12_auris47_r1_lp7
embed r1+lp7 "$R/e12_list_r1.csv" e12 r1_lp7
embed r0 "$R/e12_list_r0.csv" e12 r0
python an_e12.py

# Low-pass controls and the published SpecTTTra models
python an_e12_bandwidth.py
python an_e12_matched.py audio
python an_e12_matched.py lists
embed r1+lp7 "$R/e12m_list_r1.csv" e12m r1_lp7
embed r0 "$R/e12m_list_r0.csv" e12m r0
for regime in r1+lp7 r0; do
  python extract_spectttra.py --regime "$regime"
  python extract_spectttra.py --regime "$regime" --list "$R/eval_list.csv" --name "eval_spectttra_${regime/+/_}"
  python extract_spectttra.py --regime "$regime" --list "$R/e12m_list_r1.csv" --name "e12m_spectttra_${regime/+/_}"
done
python an_e12_bandwidth.py $(python an_e12_matched.py conds)
python an_e12_matched.py score
python an_e12_spectttra.py

# Human corpora outside training: RWC, IRMAS, MUSDB18-HQ
python extra_ingest.py rwc irmas musdb
python an_extra_corpora.py list
python audit_extra_overlap.py
embed r1+lp7 "$R/extra_list.csv" extra r1_lp7
python extract_spectttra.py --regime r1+lp7 --list "$R/extra_list.csv" --name extra_spectttra_r1_lp7
python extract_auris.py --regime r1+lp7 --list "$R/extra_list.csv" --name extra_auris47_r1_lp7
python an_extra_corpora.py analyse

# White-box attack
python attack_pgd.py
for set in {S5,S6,S8,noise}_snr{30,40}; do
  embed r1+lp7 "$R/adv_$set.csv" advemb "$set"
  python extract_spectttra.py --regime r1+lp7 --list "$R/adv_$set.csv" --name "advstt_$set"
  python extract_auris.py --regime r1+lp7 --list "$R/adv_$set.csv" --name "advauris_$set"
done
python an_attack.py

# Registered secondary analyses and exploratory analyses
python an_extra.py
python an_prereg_extra.py s0
for s in S5 S6 S8 S9; do python an_prereg_extra.py hn "$s"; done
python an_prereg_extra.py tests
for a in mixed_boot h1_logit null_scores samegen echoes_pairs review s0_format s0_r1 s0_importance e12_auris e12_mech \
         e13_family e13_matched e13_tpr e14; do
  python "an_$a.py"
done

# Tables, figures, per-clip scores
python an_tables.py
python an_figures.py
for s in S1 S5 S6 S8 S9 SpecTTTra; do python release_scores.py "$CLIPS" "$s"; done
