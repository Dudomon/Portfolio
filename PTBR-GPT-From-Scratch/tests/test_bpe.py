import pytest

from ptgpt.tokenizer.bpe import ByteBPE, pretokenize

CORPUS = [
    "a casa é grande e a casa é azul",
    "as casas grandes ficam na cidade",
    "o cão e a cadela correram até a casa",
] * 20


def test_pretokenize_splits_words_numbers_and_punctuation():
    assert pretokenize("Olá, mundo 2024!") == ["Olá", ",", " mundo", " 2024", "!"]


def test_roundtrip_any_unicode_text():
    bpe = ByteBPE.train(CORPUS, vocab_size=300)
    for text in ["ação, coração e informação", "emoji 🚚 e 日本語", "", "  espaços  ", "\n\nlinhas\n"]:
        assert bpe.decode(bpe.encode(text)) == text


def test_training_learns_frequent_merges_and_compresses():
    bpe = ByteBPE.train(CORPUS, vocab_size=320)
    text = "a casa é grande"
    assert len(bpe.encode(text)) < len(text.encode("utf-8"))
    assert b" casa" in bpe.vocab.values()


def test_training_is_deterministic():
    a = ByteBPE.train(CORPUS, vocab_size=300)
    b = ByteBPE.train(CORPUS, vocab_size=300)
    assert a.merges == b.merges


def test_vocab_size_and_special_tokens():
    bpe = ByteBPE.train(CORPUS, vocab_size=290, special_tokens=["<|endoftext|>"])
    assert bpe.vocab_size == 290
    eot = bpe.special_ids["<|endoftext|>"]
    ids = bpe.encode("a casa<|endoftext|>o cão")
    assert eot in ids
    assert bpe.decode(ids) == "a casa<|endoftext|>o cão"


def test_save_and_load(tmp_path):
    bpe = ByteBPE.train(CORPUS, vocab_size=300, special_tokens=["<|endoftext|>"])
    path = tmp_path / "bpe.json"
    bpe.save(path)
    loaded = ByteBPE.load(path)
    text = "as casas azuis<|endoftext|>"
    assert loaded.encode(text) == bpe.encode(text)


def test_rejects_too_small_vocab():
    with pytest.raises(ValueError):
        ByteBPE.train(CORPUS, vocab_size=200)
