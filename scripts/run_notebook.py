"""Execute notebooks/walkthrough.ipynb in place with this environment's Python kernel."""
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "walkthrough.ipynb"
nb = nbformat.read(nb_path, as_version=4)
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(nb_path.parent)}})
nbformat.write(nb, nb_path)
print("executed", nb_path.name)
