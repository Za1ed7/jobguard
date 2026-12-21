from jobguard.language import detect_language


def test_detect_english():
    assert detect_language("Customer service associate") == "en"


def test_detect_russian():
    assert detect_language("Работа на дому и заработок") == "ru"


def test_detect_unknown():
    assert detect_language("123 !!!") == "unknown"
