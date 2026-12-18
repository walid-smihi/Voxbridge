import pytest

from voxbridge import translate


def test_split_sentences():
    text = "It costs 3.5 dollars. Is it enough? Yes"
    assert translate.split_sentences(text) == ["It costs 3.5 dollars.", "Is it enough?", "Yes"]


def test_missing_package_is_reported_instead_of_returning_english():
    with pytest.raises(translate.TranslationError):
        translate.Translator()


def test_bpe_tokenizer(tmp_path):
    codes = tmp_path / "bpe.model"
    codes.write_text("#version: 0.2\nh e\nhe l\nl o</w>\nhel lo</w>\n", encoding="utf-8")
    tokenizer = translate._Bpe(codes)
    assert tokenizer.encode("hello, held") == ["hello", ",", "hel@@", "d"]
    assert tokenizer.decode(["Bon@@", "jour", ",", "l&apos;", "ami", "."]) == "Bonjour, l'ami."
