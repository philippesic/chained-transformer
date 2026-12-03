from __future__ import annotations

from tools.overlap import index, ngrams


def test_ngrams_ignore_case_and_punctuation() -> None:
    assert list(ngrams("Return the SUM, of a list.", 3)) == [
        ("return", "the", "sum"),
        ("the", "sum", "of"),
        ("sum", "of", "a"),
        ("of", "a", "list"),
    ]


def test_index_maps_each_ngram_to_the_problems_holding_it() -> None:
    table = index({"a": "one two three four", "b": "two three four five"}, 3)
    assert table[("two", "three", "four")] == {"a", "b"}
    assert table[("one", "two", "three")] == {"a"}
