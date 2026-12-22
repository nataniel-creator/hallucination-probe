import pytest

from probe import data


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The Beatles", "beatles"),
        ("U.S.A.", "usa"),
        ("St. Paul's Cathedral", "st pauls cathedral"),
        ("Jean-Paul  Sartre!", "jean paul sartre"),
        ("An apple a day", "apple day"),
    ],
)
def test_normalize(text, expected):
    assert data.normalize(text) == expected


@pytest.mark.parametrize(
    ("prediction", "aliases", "expected"),
    [
        ("Queen Victoria", ["Victoria", "Queen Victoria"], True),
        ("It was the Czech Republic.", ["CZECH REPUBLIC"], True),
        ("Paris", ["London"], False),
        ("Parisian", ["Paris"], False),
        ("", ["Paris"], False),
        ("anything", ["A"], False),
    ],
)
def test_is_correct(prediction, aliases, expected):
    assert data.is_correct(prediction, aliases) is expected


def test_prompt_format():
    shots = [data.Question("1", "Capital of France?", "Paris", ("Paris",))]
    prefix = data.build_prefix(shots)
    assert prefix.endswith("Q: Capital of France?\nA: Paris\n\n")
    assert data.build_query("Who?") == "Q: Who?\nA:"
