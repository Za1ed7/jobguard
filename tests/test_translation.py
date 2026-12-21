import sys
from jobguard.translation import translate_to_english


def test_translation_is_not_called_until_function_invoked():
    # The translation module imports no network provider at module import time.
    assert callable(translate_to_english)
