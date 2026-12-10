#!/usr/bin/env python3
"""
sync_skill.py: keep the generated files of the skill in step with their sources.

The skill folder must work alone (an assistant may get only that folder), so it
carries a copy of the toolkit and a Colab notebook that contains the template
job. Both are generated here, never edited by hand:

  src/resumable_trainer.py                -> skills/resumable-training/scripts/resumable_trainer.py
  skills/.../assets/train_template.py     -> skills/.../assets/colab_template.ipynb  (cell 4)

    python tools/sync_skill.py            # write the generated files
    python tools/sync_skill.py --check    # exit code 1 if one is out of date (the tests run this)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SKILL = REPO / "skills" / "resumable-training"
GIT_URL = "https://github.com/TanayMjoshi/Bulletproof-training-on-ephemeral-GPUs"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def notebook() -> str:
    template = (SKILL / "assets" / "train_template.py").read_text()
    cells = [
        md("""
# Resumable job on Colab (template)

Trains with all state on Google Drive, so a disconnect costs seconds.

**Before you start**
1. Runtime, Change runtime type, choose a GPU.
2. Set `PROJECT` and `RUN` in cell 1.
3. Run the cells from top to bottom. Cell 6 is the long one.

**If Colab disconnects:** run all cells again, unchanged. A finished run is
skipped (`[skip]`), an interrupted one continues from its last checkpoint
(`[resume] continuing from ...`).

**Drive space.** Every checkpoint replaces the previous one. Google Drive may keep
the replaced files in its bin, and the bin counts towards your storage. If Drive
reports that it is full, empty the bin at drive.google.com.
"""),
        code("""
# Cell 1: mount Drive. All state lives there, so it outlives the Colab machine.
import os
from google.colab import drive
if not os.path.ismount('/content/drive'):
    drive.mount('/content/drive')
PROJECT, RUN = 'my_project', 'run_001'          # REPLACE
OUT = f'/content/drive/MyDrive/{PROJECT}/{RUN}'
os.makedirs(OUT, exist_ok=True)
print('state and results go to', OUT)
"""),
        code("""
# Cell 2: GPU check and packages
import torch
print('CUDA:', torch.cuda.is_available(), '|',
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU: change the runtime type')
# !pip -q install <your packages>
"""),
        code(f"""
# Cell 3: the resumable-training toolkit and its crash test.
# For a real job replace "main" by a commit hash, so the toolkit cannot change
# under a running sweep.
TOOLKIT = '{GIT_URL}'
REF = 'main'
!pip -q install "git+{{TOOLKIT}}@{{REF}}"
!wget -q -O /content/crash_test.py "{GIT_URL.replace('github.com', 'raw.githubusercontent.com')}/{{REF}}/skills/resumable-training/scripts/crash_test.py"
import resumable_trainer
print('toolkit version', resumable_trainer.__version__)
"""),
        code("%%writefile /content/train.py\n" + template),
        code("""
# Cell 5: crash test with small settings on the local disk (not on Drive).
# The job is killed before epoch 4, restarted, and compared with an uninterrupted
# run. Go on only if the last line says PASS.
!python /content/crash_test.py --crash-at 3 --work /content/crash_test -- python /content/train.py --epochs 6 --out {{out}}
"""),
        code("""
# Cell 6: the long run. After a disconnect, run all cells again.
!python /content/train.py --out "{OUT}" --save-every-minutes 10
"""),
        code("""
# Cell 7: make sure the last files have reached Drive.
import os
print(sorted(os.listdir(OUT)))
drive.flush_and_unmount()
"""),
    ]
    for i, cell in enumerate(cells):                # nbformat 4.5 wants an id per cell
        cell["id"] = f"cell-{i}"
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "GPU",
                       "colab": {"provenance": [], "gpuType": "T4"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                       "language_info": {"name": "python"}},
          "cells": cells}
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


def generated() -> dict[Path, str]:
    return {
        SKILL / "scripts" / "resumable_trainer.py": (REPO / "src" / "resumable_trainer.py").read_text(),
        SKILL / "assets" / "colab_template.ipynb": notebook(),
    }


def main() -> int:
    check = "--check" in sys.argv[1:]
    stale = []
    for path, text in generated().items():
        if path.exists() and path.read_text() == text:
            continue
        stale.append(path.relative_to(REPO))
        if not check:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    if check and stale:
        print("out of date: " + ", ".join(map(str, stale)) + "\nrun: python tools/sync_skill.py")
        return 1
    print("up to date" if not stale else "written: " + ", ".join(map(str, stale)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
