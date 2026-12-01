import pytest

from ksent.data import load_nsmc, normalize, train_val_split


def test_normalize_keeps_korean_and_emoticons():
    assert normalize("  너무   좋아요 ㅋㅋㅋ  ") == "너무 좋아요 ㅋㅋㅋ"


def test_normalize_rejects_non_string():
    with pytest.raises(TypeError):
        normalize(None)


def test_load_drops_missing_and_duplicates(tiny_nsmc):
    df = load_nsmc(tiny_nsmc)
    assert len(df) == 80
    assert set(df.columns) == {"text", "label"}
    assert set(df.label) == {0, 1}


def test_missing_file_has_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data"):
        load_nsmc(tmp_path / "nope.txt")


def test_split_is_stratified(tiny_nsmc):
    tr, va = train_val_split(load_nsmc(tiny_nsmc), val_size=0.25)
    assert len(tr) + len(va) == 80
    assert va.label.mean() == pytest.approx(0.5)
