from asr_eval.normalize import normalize_text


def test_normalize_lowercases_strips_and_removes_punctuation() -> None:
    assert normalize_text("  Jeg vil gerne tjekke min saldo!  ") == (
        "jeg vil gerne tjekke min saldo"
    )


def test_normalize_collapses_repeated_whitespace() -> None:
    assert normalize_text("hello\n\n   world\tagain") == "hello world again"


def test_normalize_preserves_danish_characters_and_accents() -> None:
    assert normalize_text("Ærø Århus café déjà vu!") == "ærø århus café déjà vu"


def test_normalize_empty_and_whitespace() -> None:
    assert normalize_text("") == ""
    assert normalize_text("   \n\t  ") == ""
