"""Read functions straight out of the notebooks, so that the tests check the code people really run."""
from __future__ import annotations

import ast
from math import gcd
from pathlib import Path

import librosa
import nbformat
import numpy as np
import pandas as pd
import torch
from IPython.core.inputtransformer2 import TransformerManager
from scipy.signal import resample_poly
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("01_data_and_spectrograms", "02_train_models", "03_honest_test_and_demo")
SETTINGS = {"LANGUAGES", "SAMPLE_RATE", "CLIP_SECONDS", "CLIP_LEN", "SEED", "CLIPS_PER_RECORDING"}


def read(name: str) -> nbformat.NotebookNode:
    return nbformat.read(ROOT / f"{name}.ipynb", as_version=4)


def code_cells(name: str) -> list[nbformat.NotebookNode]:
    return [cell for cell in read(name).cells if cell.cell_type == "code"]


def parse(cell: nbformat.NotebookNode) -> ast.Module:
    """Parse a cell the way Jupyter does, so lines such as %pip are allowed."""
    return ast.parse(TransformerManager().transform_cell(cell.source))


def printed(name: str) -> str:
    """Everything the notebook printed when it was last run."""
    return "\n".join(
        output.text for cell in code_cells(name) for output in cell.outputs if output.output_type == "stream"
    )


def _names(node: ast.stmt) -> set[str]:
    targets = []
    for target in node.targets:
        targets += target.elts if isinstance(target, ast.Tuple) else [target]
    return {target.id for target in targets if isinstance(target, ast.Name)}


def load(name: str) -> dict:
    """Run only the settings, functions and classes of a notebook. No downloads, no training."""
    scope = {
        "librosa": librosa, "np": np, "pd": pd, "torch": torch, "nn": torch.nn,
        "resample_poly": resample_poly, "RandomForestClassifier": RandomForestClassifier,
        "gcd": gcd,
    }
    for cell in code_cells(name):
        for node in parse(cell).body:
            wanted = isinstance(node, (ast.FunctionDef, ast.ClassDef)) or (
                isinstance(node, ast.Assign) and _names(node) & SETTINGS
            )
            if wanted:
                exec(compile(ast.Module([node], []), name, "exec"), scope)
    return scope
