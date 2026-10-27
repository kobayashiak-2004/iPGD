from pathlib import Path
from datetime import datetime

def create_unique_results_dir(base_dir):
    """Create a new timestamped results directory without overwriting a run."""
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    for suffix in range(1000):
        name = f"run_{timestamp}" if suffix == 0 else f"run_{timestamp}_{suffix}"
        candidate = base_dir / name
        try:
            candidate.mkdir(exist_ok=False)
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError(f"Could not reserve a unique results directory in {base_dir}.")
