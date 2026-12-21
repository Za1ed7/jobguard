import pandas as pd
import pytest
from jobguard.data import normalize_label, clean_text, combine_row

@pytest.mark.parametrize(("value", "expected"), [
    (0, 0), (1, 1), (False, 0), (True, 1), ("legitimate", 0), ("scam", 1),
])
def test_normalize_label(value, expected):
    assert normalize_label(value) == expected


def test_clean_text_removes_url_and_normalizes_whitespace():
    assert "URL" in clean_text("Visit https://example.com  now!")


def test_combine_row_uses_available_fields():
    row = pd.Series({"title": "Data Analyst", "description": "Analyze reports", "empty": None})
    combined = combine_row(row, ["title", "description", "missing"])
    assert "title: Data Analyst" in combined
    assert "description: Analyze reports" in combined


def test_invalid_label_fails():
    with pytest.raises(ValueError):
        normalize_label("unknown")
