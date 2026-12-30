"""Construction of the controlled inputs, with a stand-in for the tokenizers."""

import numpy as np
import pytest

from experiments.prompts import (
    CATEGORIES,
    PHRASE_LENGTH,
    RETRIEVAL,
    SAMPLES,
    build_tokens,
    expected_answer,
    sample_rng,
)


def tokenizer(text, *, add_special_tokens):
    """Every character is a token."""
    assert not add_special_tokens
    return {"input_ids": [ord(c) for c in text]}


@pytest.mark.parametrize("category", CATEGORIES)
def test_samples_are_reproducible_and_independent_of_the_selection(category):
    tokens = build_tokens(tokenizer, category, 256)
    assert tokens.shape == (SAMPLES, 256) and tokens.dtype == np.int64
    np.testing.assert_array_equal(build_tokens(tokenizer, category, 256, [3])[0], tokens[3])
    if category != "repeated_token":  # all words start with the same character
        assert len({row.tobytes() for row in tokens}) == SAMPLES


def test_controlled_structures():
    assert (np.diff(build_tokens(tokenizer, "repeated_token", 64)) == 0).all()
    phrase = build_tokens(tokenizer, "repeated_phrase", 64)
    np.testing.assert_array_equal(phrase[:, PHRASE_LENGTH:], phrase[:, :-PHRASE_LENGTH])
    assert all(len(set(row)) == PHRASE_LENGTH for row in phrase.tolist())


@pytest.mark.parametrize("category", RETRIEVAL)
def test_the_answer_occurs_in_the_prompt_of_every_sample(category):
    for sample in range(SAMPLES):
        text = "".join(map(chr, build_tokens(tokenizer, category, 300, [sample])[0]))
        answer = expected_answer(category, sample, sample_rng(category, sample))
        assert answer.strip() in text
        assert not text.endswith(answer)


def test_a_text_that_is_too_short_is_rejected():
    with pytest.raises(ValueError, match="cannot be cut"):
        build_tokens(tokenizer, "natural_language", 100_000, [0])
