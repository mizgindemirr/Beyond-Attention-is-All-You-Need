"""Texts for the experiments with pretrained models.

All texts were written for this repository or are generated from a seed; none is taken from a
corpus. Whether a similar text occurs in the training data of a model is unknown. Every sample has
exactly ``length`` tokens *of the tokenizer in use*, so that statistics that depend on the length
are comparable between categories. The same text therefore ends at a different word for different
models. No special token is added: the first token is an ordinary one.

=================== ==========================================================================
category            content
=================== ==========================================================================
natural_language    expository prose, a different passage per sample
source_code         Python functions, a different set per sample
structured_text     generated JSON records and CSV rows
repeated_token      one ordinary token, repeated
repeated_phrase     a phrase of 16 random tokens, repeated
random_tokens       independent uniform tokens
long_range          a fact, unrelated prose, and a question about the fact at the end
key_value           generated ``key: value`` lines, then one of the keys again
=================== ==========================================================================

Longer texts are cropped at the end, ``key_value`` at the beginning, and ``long_range`` within the
unrelated prose. The information that a retrieval prompt asks for is never cropped.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

PASSAGES = (
    "A lighthouse was never meant to be admired. It was built where the water is dangerous, and "
    "the people who kept it running measured their days in oil, wicks and polished glass. When "
    "the first electric lamps arrived, the keepers were told that their work would become easier, "
    "and it did, until the day the lamps no longer needed anyone at all. Some of the towers were "
    "sold, others were left to the birds. On the northern coast one of them became a small museum, "
    "where visitors climb two hundred steps to look at a lens that has not turned for thirty "
    "years. The guide explains how a single flame could be seen from twenty miles away, and most "
    "people touch the brass frame before they leave, as if to check that it is still warm. Then "
    "they walk back down to the harbour and buy a postcard of the tower at night.",
    "Bread dough rises because yeast converts sugar into carbon dioxide and alcohol. The gas is "
    "trapped by a network of proteins that forms when flour and water are mixed and kneaded. If "
    "the network is weak, the bubbles merge and escape, and the loaf stays flat. If it is too "
    "strong, the dough resists and the crumb becomes dense. Bakers therefore adjust the amount of "
    "water, the time and the temperature, often without measuring any of them exactly. A cold "
    "kitchen slows the yeast but not all of the enzymes in the flour, which is why a dough that "
    "rests overnight in a refrigerator tastes different from one that is baked after two hours. "
    "The crust forms last, when the surface has lost enough water to become hotter than boiling "
    "water, and its colour depends on the sugars that the yeast has left behind.",
    "The city council met on Tuesday to discuss the future of the old railway bridge. Engineers "
    "had inspected it in the spring and found that two of its supports were damaged, although the "
    "bridge could still carry pedestrians safely. Repairing the structure would cost less than "
    "replacing it, but the work would take three years and close the road below for several "
    "months. Shop owners in the district asked for a decision before the winter, because they "
    "cannot plan without knowing how customers will reach them. A group of residents proposed to "
    "turn the bridge into a garden and collected four thousand signatures. The council postponed "
    "the vote and ordered a second report, which should compare the costs of all three options. "
    "Until then, the bridge remains open during the day and is locked after sunset.",
    "Glaciers move even when they appear to stand still. Under the weight of many metres of snow, "
    "the lower layers turn into ice, and the ice deforms slowly, like a very stiff liquid. Near "
    "the valley floor, melting water can act as a lubricant, so that the whole mass slides over "
    "the rock. Researchers follow this motion with stakes, with satellites and with small sensors "
    "that are left in deep holes. The measurements show that the speed changes with the season "
    "and sometimes from one day to the next. What the glacier carries is as interesting as how it "
    "moves: dust, pollen and bubbles of old air are preserved in the ice in the order in which "
    "they fell. A core drilled from the surface to the bottom can therefore be read almost like a "
    "book, provided that nobody mixes up the boxes in which the pieces are stored.",
    "My grandmother kept a notebook for everything that could be repaired. Each page had a date, "
    "the name of an object and a short description of what was wrong with it. Kettle, handle "
    "loose. Radio, no sound on the left. Blue chair, leg cracked again. When something had been "
    "fixed she drew a line through the entry, and when it could not be fixed she wrote the reason "
    "next to it, usually in one word. After her death we found eleven of these notebooks in a "
    "drawer, and it turned out that they were the most complete history of the family that anyone "
    "had written. We learned when the house was painted, which winter the pipes froze and how "
    "often my father had broken the same window. The last entry was about a clock in the kitchen. "
    "There was no line through it, so my brother took the clock home and repaired it.",
    "A good map leaves out almost everything. The person who draws it has to decide which roads "
    "matter, which rivers need a name and how much of the coast can be straightened before sailors "
    "begin to complain. These decisions depend on the purpose. A hiker wants to know how steep the "
    "path is, a driver wants to know where to turn, and a tax office is interested in borders that "
    "nobody can see on the ground. Because the earth is round and paper is flat, every map also "
    "distorts something: areas, angles or distances, and usually more than one of them. The "
    "familiar world map of many classrooms preserves angles, which was useful for navigation, but "
    "it makes countries near the poles look far larger than they are. Nothing about this is a "
    "mistake. It only becomes one when the reader forgets what the map was made for.",
    "Before the concert the musicians tune their instruments to a single note, which is given by "
    "the oboe. The oboe is not more accurate than the others, but its tone is steady and easy to "
    "hear through the noise of the hall. For a few seconds everybody plays the same pitch, then "
    "the sound dissolves into fragments of difficult passages, and finally there is silence. The "
    "conductor enters, the audience applauds, and a hundred people who have never spoken to each "
    "other agree to be quiet at the same time. A recording can preserve the notes, but not this "
    "agreement. Perhaps this is why halls are still full, although every piece on the programme "
    "can be heard at home, played by better orchestras, without coughing and for almost nothing. "
    "During the interval the oboe player adjusts the reed and tries the first note again.",
    "Ants find short paths without any plan. Each ant leaves a trace of scent on the ground and "
    "prefers directions in which the scent is strong. At first the colony explores at random, and "
    "several routes to the food are used equally often. On the shortest route, however, the ants "
    "return sooner, so the trace is renewed more frequently and evaporates less between two "
    "visits. More ants follow it, which makes it stronger still, and after a while nearly the "
    "whole traffic uses the same path. The method has a weakness: when the path is blocked, the "
    "old scent continues to attract ants for some time, although a better route may exist. "
    "Computer scientists have copied the idea in order to plan deliveries and to route messages "
    "through networks. They had to add the evaporation deliberately, because without it the "
    "simulated colonies never changed their minds.",
)

FUNCTIONS = (
    """def moving_average(values, window):
    if window < 1:
        raise ValueError("window must be positive")
    total = 0.0
    result = []
    for index, value in enumerate(values):
        total += value
        if index >= window:
            total -= values[index - window]
        if index >= window - 1:
            result.append(total / window)
    return result
""",
    """def merge_sorted(left, right):
    merged = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged
""",
    """class Stack:
    def __init__(self):
        self._items = []

    def push(self, item):
        self._items.append(item)

    def pop(self):
        if not self._items:
            raise IndexError("pop from an empty stack")
        return self._items.pop()

    def __len__(self):
        return len(self._items)
""",
    """def count_words(path):
    counts = {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            for word in line.lower().split():
                word = word.strip(".,;:!?")
                if word:
                    counts[word] = counts.get(word, 0) + 1
    return sorted(counts.items(), key=lambda item: -item[1])
""",
    """def shortest_path(graph, start, goal):
    queue = [(start, [start])]
    visited = {start}
    while queue:
        node, path = queue.pop(0)
        if node == goal:
            return path
        for neighbour in graph[node]:
            if neighbour not in visited:
                visited.add(neighbour)
                queue.append((neighbour, path + [neighbour]))
    return None
""",
    """def parse_time(text):
    hours, minutes = text.split(":")
    hours, minutes = int(hours), int(minutes)
    if not 0 <= hours < 24 or not 0 <= minutes < 60:
        raise ValueError(f"invalid time {text!r}")
    return 60 * hours + minutes


def format_time(total):
    hours, minutes = divmod(total % 1440, 60)
    return f"{hours:02d}:{minutes:02d}"
""",
    """def transpose(matrix):
    rows, columns = len(matrix), len(matrix[0])
    result = []
    for column in range(columns):
        result.append([matrix[row][column] for row in range(rows)])
    return result


def multiply(a, b):
    other = transpose(b)
    return [[sum(x * y for x, y in zip(row, col)) for col in other] for row in a]
""",
    """def is_prime(number):
    if number < 2:
        return False
    divisor = 2
    while divisor * divisor <= number:
        if number % divisor == 0:
            return False
        divisor += 1
    return True


def primes_below(limit):
    return [n for n in range(limit) if is_prime(n)]


if __name__ == "__main__":
    print(primes_below(50))
""",
)

NAMES = ("Anna", "Peter", "Maria", "David", "Laura", "Simon", "Julia", "Martin")
CITIES = ("Paris", "London", "Berlin", "Madrid", "Rome", "Vienna", "Dublin", "Prague")
KEYS = (
    "apple", "river", "table", "horse", "cloud", "piano", "stone", "garden", "window", "bottle",
    "candle", "forest", "engine", "pencil", "mirror", "island", "ladder", "button", "camera",
    "basket", "bridge", "doctor", "guitar", "hammer", "jacket", "kitchen", "lemon", "market",
    "orange", "pocket", "rabbit", "school",
)  # fmt: skip
COLOURS = ("red", "green", "blue", "yellow", "black", "white", "pink", "purple", "brown", "grey")

SAMPLES = len(PASSAGES)


def natural_language(sample: int, rng: np.random.Generator) -> str:
    """All passages, beginning with that of the sample, so that long sequences are possible."""
    return "\n\n".join(PASSAGES[(sample + i) % SAMPLES] for i in range(SAMPLES))


def source_code(sample: int, rng: np.random.Generator) -> str:
    return "\n\n".join(FUNCTIONS[(sample + i) % len(FUNCTIONS)] for i in range(len(FUNCTIONS)))


def structured_text(sample: int, rng: np.random.Generator) -> str:
    rows = [
        (i, rng.choice(NAMES), rng.choice(CITIES), int(rng.integers(18, 80))) for i in range(40)
    ]
    if sample % 2:
        return "id,name,city,age\n" + "".join(f"{i},{n},{c},{a}\n" for i, n, c, a in rows)
    return "[\n" + "".join(
        f'  {{"id": {i}, "name": "{n}", "city": "{c}", "age": {a}}},\n' for i, n, c, a in rows
    )


def long_range(sample: int) -> tuple[str, str, str]:
    """Return the fact, the unrelated prose and the question."""
    name, city = NAMES[sample % len(NAMES)], CITIES[(3 * sample + 1) % len(CITIES)]
    return (
        f"{name} was born in the city of {city}.",
        " " + PASSAGES[sample % SAMPLES],
        f"\n\nQuestion: In which city was {name} born?\nAnswer: {name} was born in the city of",
    )


def key_value(sample: int, rng: np.random.Generator) -> str:
    keys = rng.permutation(KEYS)
    colours = rng.choice(COLOURS, size=len(keys))
    lines = "".join(f"{k}: {c}\n" for k, c in zip(keys, colours))
    return lines + f"{keys[len(keys) // 2 + sample % 5]}:"


def expected_answer(category: str, sample: int, rng: np.random.Generator) -> str:
    """Return the continuation that the text of a retrieval prompt determines."""
    if category == "long_range":
        return " " + CITIES[(3 * sample + 1) % len(CITIES)]
    text = key_value(sample, rng)
    query = text.splitlines()[-1]
    return next(line for line in text.splitlines() if line.startswith(query))[len(query) :]


TEXTS: dict[str, Callable[[int, np.random.Generator], str]] = {
    "natural_language": natural_language,
    "source_code": source_code,
    "structured_text": structured_text,
    "key_value": key_value,
}
CATEGORIES = (
    "natural_language",
    "source_code",
    "structured_text",
    "repeated_token",
    "repeated_phrase",
    "random_tokens",
    "long_range",
    "key_value",
)
RETRIEVAL = ("long_range", "key_value")
PHRASE_LENGTH = 16


def sample_rng(category: str, sample: int) -> np.random.Generator:
    """Random stream of one sample, independent of the model and of all other samples."""
    return np.random.default_rng([2026, CATEGORIES.index(category), sample])


def build_tokens(
    tokenizer: Any, category: str, length: int, samples: Sequence[int] = range(SAMPLES)
) -> np.ndarray:
    """Return the token ids ``(len(samples), length)`` of a category."""
    return np.stack([_tokens(tokenizer, category, length, sample) for sample in samples])


def _tokens(tokenizer: Any, category: str, length: int, sample: int) -> np.ndarray:
    rng = sample_rng(category, sample)

    def encode(text: str) -> list[int]:
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    if category == "long_range":
        fact, prose, question = map(encode, long_range(sample))
        ids = fact + prose[: length - len(fact) - len(question)] + question
    elif category in TEXTS:
        ids = encode(TEXTS[category](sample, rng))
        ids = ids[-length:] if category == "key_value" else ids[:length]
    if category in TEXTS or category == "long_range":
        if len(ids) != length:
            raise ValueError(f"{category} sample {sample} cannot be cut to {length} tokens")
        return np.array(ids, dtype=np.int64)
    if category == "repeated_token":
        return np.full(length, encode(" " + KEYS[sample])[0], dtype=np.int64)
    # Ids below 1000 include special tokens and single bytes.
    vocabulary = np.arange(1000, 40_000, dtype=np.int64)
    if category == "random_tokens":
        return rng.choice(vocabulary, size=length)
    phrase = rng.choice(vocabulary, size=PHRASE_LENGTH, replace=False)
    return np.resize(phrase, length)
