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


def test_index_drops_ngrams_shared_by_many_problems() -> None:
    texts = {str(i): f"shared template words here problem {i}" for i in range(10)}
    table = index(texts, 3, max_share=0.1)
    assert ("shared", "template", "words") not in table
    assert ("here", "problem", "3") in table
