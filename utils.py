"""Shared helpers for file operations and reproducibility."""
import os
from typing import Iterable


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def write_lines(path: str, lines: Iterable[str]):
    with open(path, 'w', encoding='utf8') as f:
        for line in lines:
            f.write(line.rstrip('\n') + '\n')
