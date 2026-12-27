# Generator or Corpus? A Crossed Evaluation of AI-Generated Music Detectors

Data and code of the paper: manifests, per-clip scores, result tables, scripts and the pre-registration. No audio is included.
The study trains detectors of AI-generated music on every pair of a fake source and a human corpus and tests each one on every
other pair, so that a change of generator and a change of recordings can be measured apart.

| Folder | Content |
|---|---|
| `manifests/` | file identifiers, hashes, lineage groups, partitions, licenses, position of each file in its source archive |
| `scores/` | score of every scored window under every detector |
| `results/` | the tables (CSV) behind every number of the paper |
| `audit/` | format census, duplicate and lineage links, bandwidth check of the R1 filter, store verification |
| `code/` | scripts for the canonical store, splits, features, training, evaluation, tables and figures; `code/tools/pipeline.sh` lists every step in order |
| `preregistration/` | the registration frozen on 2026-12-15, before any test window was scored |

The package takes 141 MB: CSV and JSON files, Python and shell scripts.

## Checking the results

This needs no audio, no GPU and no pretrained model.

```bash
pip install numpy pandas
python check_package.py
sha256sum -c SHA256SUMS
```

`check_package.py` recomputes the cell AUROCs and the main rates from `scores/` and compares them with `results/` (under a
minute). It prints one `ok` line per table and stops with an error if a value differs.

The LaTeX tables, the numbers quoted in the text and the figures can be rebuilt from this package alone (`requirements.txt` lists
the library versions). They are written to `code/manuscript/`.

```bash
export STUDY_RESULTS="$PWD/results" STUDY_AUDIT="$PWD/audit"
python code/tools/an_tables.py
python code/tools/an_figures.py
```

## Names

Files and scripts use the names of the registration. The paper renumbers the systems and shortens the regime name.

| Files | Paper | Detector |
|---|---|---|
| S0 | S0 | nuisance baseline, 23 descriptors |
| S1 | S1 | AURIS-47, 47 handcrafted features |
| S5 | S2 | wav2vec 2.0 base |
| S6 | S3 | XLS-R 300M |
| S8 | S4 | MERT-v1-95M |
| S9 | S5 | CLAP, `larger_clap_music` |
| SpecTTTra-alpha, -beta, -gamma | SpecTTTra | published 5-s models |
| `r0` | R0 | window as stored |
| `r1_lp7` | R1 | equalized window |

## Manifests

- `manifest.csv`: 126,024 files. `lineage` is the group that never crosses a partition, `src_sha256` the hash of the file as
  published, `pcm_sha256` the hash of the stored 30-s excerpt, `licence` the license of the file.
- `splits.csv`: partition of every file. `in_sample` marks the 34,447 analyzed windows, `paper1_overlap` the lineage groups
  shared with our earlier study.
- `source_files.csv`: archive and member name of every file at its publisher, and where the 30-s excerpt starts.
- `left_out.csv`: files that gave no usable audio or have an ambiguous reference track.
- `extra_corpora.csv`: files of RWC, IRMAS and MUSDB18-HQ; `scored` marks the one excerpt used per group.

## Scores

Scores are logits; a higher score means generated.

- `scores_<system>_<regime>.csv`: one column per training pair (`<generated source>|<human corpus>`) and one for the pooled
  detector, for all scored windows. The rows follow `results/eval_meta.csv`.
- `clips_<system>.csv`: pooled detectors on the clean probes, on each processing condition, on the extra corpora and on the
  attack sets. `attack_S5_snr40` is the attack on wav2vec 2.0 at 40 dB; `attack_noise_*` is the noise control.
  For SpecTTTra, `clean` holds all scored windows.

A threshold is the 95th percentile of the human calibration windows of the training corpus (FMA and MTG-Jamendo together for the
pooled detectors). Detectors retrained for the remedies, the codec mechanism and the version ladder are given as result tables.

## Tables and figures

| Paper | File |
|---|---|
| Fig. 1, Table IV | `results/cells.csv` |
| Fig. 2, Table V | `results/e12_conditions.csv`, `results/e13_remedy.csv` (gain) |
| Table II | `audit/e0_census.csv`, `audit/splits_summary.csv` |
| Table III | `results/tests_grid.csv`, `results/tests_e12.csv` |
| Table VI | `results/mixed_model_boot.csv` |
| Table VII | `results/samegen_summary.csv` |
| Table VIII | `results/review_gens.csv` |
| Table IX | `results/review_ladder.csv` |
| Table X | `results/review_unseen.csv`, `results/extra_corpora.csv`, `results/spectttra_eval.csv` |
| Table XI | `results/e12_bandwidth.csv` |
| Table XII | `results/e12_matched_lowpass.csv` |
| Table XIII | `results/e12_auris47_explore.csv`, `results/e13_remedy.csv` |
| Table XIV | `results/e12_mech.csv` |
| Table XV | `results/e14_conditions.csv` |
| Table XVI | `results/attack.csv` |

Four files of `results/` describe the scored clips: `eval_meta.csv` (calibration and test windows of the grid), `e12_probes.csv`
(probes of the processing audit: 808 human and 441 generated test probes, 600 human training probes), `extra_list.csv` (scored
excerpts of RWC, IRMAS and MUSDB18-HQ) and `sonics_official_split.csv` (the split that SONICS itself gives to its files).

Table I holds no measurements. Files ending in `_no_overlap` leave out the lineage groups shared with our earlier
study, files ending in `_no_lowpass` the windows of the bandwidth check.

## Running the study again

Each dataset is downloaded from its publisher under its own license and stays in its archive. The archives go to `raw/` and
`raw_extra/` under these names:

| Source | Address | File |
|---|---|---|
| SONICS | huggingface.co/datasets/awsaf49/sonics | `raw/sonics/fake_songs/part_*.zip`, `raw/sonics/fake_songs.csv` |
| FakeMusicCaps | zenodo.org/records/15063698 | `raw/fakemusiccaps/FakeMusicCaps.zip` |
| Echoes | huggingface.co/datasets/Octavian97/Echoes | `raw/echoes/Echoes.zip` |
| AIME | huggingface.co/datasets/disco-eth/AIME | `raw/aime/audio/`, `raw/aime/metadata.csv` |
| MUSIC8K | huggingface.co/datasets/homura23/MUSIC8K | `raw/music8k/` |
| FMA (medium and metadata) | os.unil.cloud.switch.ch/fma | `raw/fma/fma_medium.zip`, `raw/fma/fma_metadata.zip` |
| MTG-Jamendo (`raw_30s/audio-low`) | cdn.freesound.org/mtg-jamendo | `raw/jamendo/raw_30s_audio-low-*.tar`, `raw/jamendo/meta/raw_30s.tsv` |
| Song Describer | zenodo.org/records/10072001 | `raw/song_describer/audio.zip`, `audio_metadata.tsv`, `audio_licenses.txt` |
| MusicNet | zenodo.org/records/5120004 | `raw/musicnet/musicnet.tar.gz`, `musicnet_metadata.csv` |
| RWC | zenodo.org/records/18656623 | `raw_extra/rwc/*.zip` |
| IRMAS (testing data) | zenodo.org/records/1290750 | `raw_extra/irmas/*.zip` |
| MUSDB18-HQ | zenodo.org/records/3338373 | `raw_extra/musdb/*.zip` |

`fetch_r4.py` reads 67 reference tracks of Echoes from the full FMA archive over HTTP. The pretrained models go to `models/`:
`facebook/wav2vec2-base`, `facebook/wav2vec2-xls-r-300m`, `m-a-p/MERT-v1-95M`, `laion/larger_clap_music`,
`facebook/encodec_24khz`, `descript/dac_44khz` and `awsaf49/sonics-spectttra-{alpha,beta,gamma}-5s` from Hugging Face.

`code/tools/pipeline.sh` runs everything from the archives to the tables. The first lines of each script say what it computes, what
it writes and how it is called. `src_sha256` and `pcm_sha256` of the manifest tell whether a rebuilt file is the same.

- `code/tools/paths.py` sets the folders. The environment variables `STUDY_DATA` (downloads, models, results) and `STUDY_STORE`
  (canonical audio and features) move them.
- `an_common.open_test` scores test windows only inside a git repository that has the tag `paper2-prereg-v1`. In the study the tag
  marked the commit of the registration.
- `extract_spectttra.py` needs the SONICS code (github.com/awsaf49/sonics) in `code/sonics` of the data folder. It replaces the
  decibel floor of that code, which depends on the loudest clip of a batch, with a floor per 5-s half. With the original floor,
  scores change with the batch size and order.
- `overlap_audit.py` compares with the audio pool of our earlier study, which is not included. Its result is the column
  `paper1_overlap` in `splits.csv`.
- `sonics_official_split.csv` is the `split` column of the SONICS file `fake_songs.csv`, matched to the clip identifiers.

The scripts were tidied after the runs: control code for long jobs was removed and comments were shortened. Both versions gave
the same output on small test inputs (the encoders replaced by small random networks), `auris47.py` gave the same 47 values as
the extractor of the earlier study on 76 signals, and the tidied `an_metrics.py` gives
`cells.csv`, `h3_generators.csv` and `tests_grid.csv` again from the stored scores.

We used Python 3.14 on Windows 11 with an RTX 3050 Laptop GPU (4 GB), the versions in `requirements.txt`, ffmpeg and
Chromaprint 1.6.

## Pre-registration

`PREREGISTRATION.md` is byte for byte the file frozen in commit `5248be7459e060139604a7aeec8d61f1763d4545` on 2026-12-15
(SHA-256 `86571d81b2d0db5cf748763edfcc95e73743f0fc27244a5ff2607106da5ad14a`). The commit is in a private repository, and the text
was not deposited in a public registry before the study, although the file announces an OSF deposit. Sections 1 to 7 of
`STUDY_DESIGN.md` belong to the registration and are given here unchanged. The rest of that file holds planning notes and is left
out; the whole file has the SHA-256 `981ae8ea0e97b843b3214ad50af536b76dc52876bb9d1ae5099bc7ab4f780283`. Deviations are listed in
Section III of the supplement.

## Contact

Please open an issue in this repository.

## License

Tables and text CC BY 4.0, scripts MIT; see `LICENSE.md`. The recordings keep the licenses of their publishers and artists.
