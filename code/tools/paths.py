"""Folders of the study, shared by all scripts. The environment variables move them to another place."""
import os
from pathlib import Path

DATA = Path(os.environ.get("STUDY_DATA", "D:/paper2_data"))  # downloads, models, audit files, results
STORE = Path(os.environ.get("STUDY_STORE", "C:/paper2_data"))  # canonical audio and features (a fast disk helps)

RAW = DATA / "raw"
RAW_EXTRA = DATA / "raw_extra"
MODELS = DATA / "models"
AUDIT = Path(os.environ.get("STUDY_AUDIT", DATA / "audit"))
RESULTS = Path(os.environ.get("STUDY_RESULTS", DATA / "results" / "main"))
CANON = STORE / "canon"
FEATURES = STORE / "features"
EARLIER = Path(os.environ.get("STUDY_EARLIER", DATA / "earlier_study"))  # audio pool of our earlier study, not included
