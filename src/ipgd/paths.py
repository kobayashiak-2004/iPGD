from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT / 'artifacts' / 'models'
OPENML_DATA_HOME = ROOT / 'data' / 'openml_cache'
RESULTS_DIR = ROOT / 'results' / 'generated'
