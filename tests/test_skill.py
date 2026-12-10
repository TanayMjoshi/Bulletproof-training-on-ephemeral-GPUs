"""The skill folder, the plugin manifest and the marketplace manifest.

The format rules checked here are those of the Agent Skills specification
(agentskills.io/specification) and of the Claude Code plugin reference, as
read on 10 Dec 2026. The official tools say the same:
    skills-ref validate skills/resumable-training
    claude plugin validate . --strict
"""
import json
import re
import subprocess
import sys
import textwrap

import pytest

yaml = pytest.importorskip("yaml")

import resumable_trainer

SKILL_NAME = "resumable-training"
SPEC_KEYS = {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}


@pytest.fixture
def skill(repo):
    return repo / "skills" / SKILL_NAME


def front_matter(skill):
    text = (skill / "SKILL.md").read_text()
    assert text.startswith("---\n")
    head, body = text[4:].split("\n---\n", 1)
    return yaml.safe_load(head), body


# ------------------------------------------------------------------ format
def test_skill_md_follows_the_agent_skills_specification(skill):
    meta, body = front_matter(skill)
    assert set(meta) <= SPEC_KEYS, "only keys of the open specification, so every tool accepts it"
    name = meta["name"]
    assert name == skill.name == SKILL_NAME
    assert 1 <= len(name) <= 64
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name)
    assert 1 <= len(meta["description"]) <= 1024
    assert len(meta.get("compatibility", "x")) <= 500
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in meta["metadata"].items())
    assert len(body.splitlines()) < 500


def test_every_file_named_in_skill_md_exists(skill):
    _, body = front_matter(skill)
    named = set(re.findall(r"`((?:scripts|assets|references)/[\w./-]+)`", body))
    assert named, "SKILL.md should point at its bundled files"
    for rel in named:
        assert (skill / rel).is_file(), rel


def test_generated_files_are_up_to_date(repo):
    r = subprocess.run([sys.executable, str(repo / "tools" / "sync_skill.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


def test_notebook_template_is_a_notebook_with_the_template_job(skill):
    nb = json.loads((skill / "assets" / "colab_template.ipynb").read_text())
    assert nb["nbformat"] == 4
    assert all(c["cell_type"] in ("markdown", "code") for c in nb["cells"])
    sources = ["".join(c["source"]) for c in nb["cells"]]
    template = (skill / "assets" / "train_template.py").read_text()
    assert any(s == "%%writefile /content/train.py\n" + template.rstrip("\n") for s in sources)
    assert any("crash_test.py" in s and "{{out}}" in s for s in sources)


def test_manifests_and_versions_agree(repo, skill):
    plugin = json.loads((repo / ".claude-plugin" / "plugin.json").read_text())
    market = json.loads((repo / ".claude-plugin" / "marketplace.json").read_text())
    meta, _ = front_matter(skill)

    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", plugin["name"])
    assert {"name", "owner", "plugins"} <= set(market) and market["owner"]["name"]
    entry, = market["plugins"]
    assert entry["name"] == plugin["name"]
    assert entry["source"] == "./"               # the plugin is this repository
    assert (repo / "skills" / SKILL_NAME / "SKILL.md").is_file()   # where a plugin keeps skills

    assert plugin["version"] == meta["metadata"]["version"] == resumable_trainer.__version__


def test_plugin_icon_is_a_square_png_of_the_size_the_directory_asks_for(repo):
    # square PNG, 512 to 2048 pixels per side, under 2 MB (claude plugin validate, Dec 2026)
    data = (repo / ".claude-plugin" / "icon.png").read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR"
    width, height = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    assert width == height and 512 <= width <= 2048
    assert len(data) < 2 * 1024 * 1024


# ------------------------------------------------------------------ the crash test itself
GOOD_JOB = """
    import os, random, sys
    from resumable_trainer import CheckpointedTrainer
    CRASH_AT = int(os.environ.get("CRASH_AT", "0"))
    random.seed(0)
    def one_epoch(epoch, state):
        if CRASH_AT and epoch == CRASH_AT:
            os._exit(1)
        state["total"] += random.random()
        return {"total": state["total"]}
    CheckpointedTrainer(sys.argv[1], max_epochs=6).fit({"total": 0.0}, one_epoch)
"""
# the same job, but the running total lives outside the checkpointed state
BROKEN_JOB = GOOD_JOB.replace('state["total"] += random.random()',
                              'TOTAL[0] += random.random(); state["total"] = TOTAL[0]'
                              ).replace("random.seed(0)", "random.seed(0); TOTAL = [0.0]")


def crash_test(skill, tmp_path, *cmd, crash_at=3):
    return subprocess.run(
        [sys.executable, str(skill / "scripts" / "crash_test.py"), "--crash-at", str(crash_at),
         "--work", str(tmp_path / "work"), "--", sys.executable, *cmd],
        capture_output=True, text=True, timeout=600)


def test_crash_test_passes_a_resumable_job(skill, tmp_path):
    job = tmp_path / "job.py"
    job.write_text(textwrap.dedent(GOOD_JOB))
    r = crash_test(skill, tmp_path, str(job), "{out}")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "PASS" in r.stdout


def test_crash_test_catches_state_that_is_not_checkpointed(skill, tmp_path):
    job = tmp_path / "job.py"
    job.write_text(textwrap.dedent(BROKEN_JOB))
    r = crash_test(skill, tmp_path, str(job), "{out}")
    assert r.returncode == 1
    assert "results.json differs" in r.stdout


def test_crash_test_catches_a_job_that_ignores_crash_at(skill, tmp_path):
    job = tmp_path / "job.py"
    job.write_text(textwrap.dedent(GOOD_JOB).replace("if CRASH_AT and", "if False and"))
    r = crash_test(skill, tmp_path, str(job), "{out}")
    assert r.returncode == 1
    assert "finished normally" in r.stdout


@pytest.mark.parametrize("extra", [[], ["--epochs", "40", "--patience", "2"]],
                         ids=["full length", "early stopping"])
def test_pytorch_template_passes_its_own_crash_test(skill, tmp_path, extra):
    pytest.importorskip("torch")
    r = crash_test(skill, tmp_path, str(skill / "assets" / "train_template.py"),
                   "--out", "{out}", *extra)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "2 file(s) identical" in r.stdout     # results.json and best_model.pt
