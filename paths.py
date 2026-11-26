"""All data / cache locations. Set the environment variables (or edit the defaults) before running anything.
  CTRATE_ROOT   CT-RATE release root (contains train_fixed/, valid_fixed/, multi_abnormality_labels/, metadata/)
  CTJEPA_CACHE  working directory for preprocessed volumes, residual maps, feature banks, benchmark volumes (large)
  CTJEPA_DATA   other datasets (NLST preprocessing, tokenizer data for the benchmark nulls)"""
import os
CTRATE_ROOT = os.environ.get('CTRATE_ROOT', os.path.expanduser('~/data/CT-RATE/dataset'))
CACHE = os.environ.get('CTJEPA_CACHE', os.path.expanduser('~/ctjepa_cache'))
DATA = os.environ.get('CTJEPA_DATA', os.path.expanduser('~/ctjepa_data'))
