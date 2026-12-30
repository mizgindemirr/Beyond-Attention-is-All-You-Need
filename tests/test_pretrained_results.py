"""Completeness of the stored results of the pretrained experiments. Needs no model."""

import csv
from pathlib import Path

import numpy as np
import pytest

from attention.analysis.pretrained import MODELS

RESULTS = Path(__file__).parent.parent / "experiments" / "results"
LAYERS = {"gpt2": 12, "smollm2-135m": 30, "qwen2.5-0.5b": 24}
HEADS = {"gpt2": 12, "smollm2-135m": 9, "qwen2.5-0.5b": 14}


def read(name):
    with open(RESULTS / f"{name}.csv", newline="") as file:
        return list(csv.DictReader(file))


def test_recorded_revisions_are_those_of_the_code():
    rows = {row["model"]: row for row in read("pretrained_models")}
    assert set(rows) == set(MODELS)
    for name, card in MODELS.items():
        assert (rows[name]["revision"], rows[name]["license"]) == (card.revision, card.license)
        assert int(rows[name]["layers"]) == LAYERS[name]


@pytest.mark.parametrize(
    "file", ["pretrained_reconstruction", "pretrained_gradient_validation", "pretrained_decoding"]
)
@pytest.mark.parametrize("name", MODELS)
def test_every_layer_was_validated(file, name):
    rows = [row for row in read(file) if row["model"] == name]
    assert {int(row["layer"]) for row in rows} == set(range(LAYERS[name]))
    measure = "normalized" if file == "pretrained_gradient_validation" else "relative_l2"
    errors = [float(row[measure]) for row in rows if row.get("variant") != "wrong_position"]
    assert max(errors) < 2e-5  # the largest error of the reports, with scores up to 1728
    assert np.median(errors) < 2e-6


@pytest.mark.parametrize("name", MODELS)
def test_every_head_was_removed(name):
    rows = [row for row in read("head_ablation_single") if row["model"] == name]
    assert [(int(r["layer"]), int(r["head"])) for r in rows] == list(
        np.ndindex(LAYERS[name], HEADS[name])
    )
    groups = [row for row in read("head_ablation_groups") if row["model"] == name]
    assert len(groups) == LAYERS[name] * 9  # four strategies and five random draws
    assert {len(set(row["removed"].split())) for row in groups} == {HEADS[name] // 3}


def test_generation_was_identical():
    rows = read("pretrained_generation")
    assert len(rows) == 3 * 3 * 2
    assert all(row["equal_tokens"] == row["new_tokens"] for row in rows)
