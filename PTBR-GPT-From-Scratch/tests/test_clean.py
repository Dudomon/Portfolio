from ptgpt.data.clean import (
    MIN_CHARS,
    clean_article,
    content_hash,
    cut_trailing_sections,
    normalize,
    split_bucket,
    strip_trailing_fragments,
)


def test_normalize_composes_unicode_and_collapses_whitespace():
    decomposed = "Sa\u0303o Paulo\t\tfica\n\n\n\nno Brasil  "
    assert normalize(decomposed) == "São Paulo fica\n\nno Brasil"


def test_cut_trailing_sections_drops_references():
    text = "Primeiro parágrafo.\n\nSegundo.\n\nReferências\n\n[1] Fonte qualquer"
    assert cut_trailing_sections(text) == "Primeiro parágrafo.\n\nSegundo."


def test_cut_trailing_sections_keeps_word_inside_sentence():
    text = "As Referências culturais do autor são vastas."
    assert cut_trailing_sections(text) == text


def test_clean_article_rules():
    body = "Texto longo. " * 30
    assert clean_article("Lisboa", body)[1] == "kept"
    assert clean_article("Mercúrio (desambiguação)", body) == (None, "disambiguation")
    assert clean_article("Curto", "x" * (MIN_CHARS - 1)) == (None, "too_short")


def test_content_hash_ignores_case_and_spacing():
    assert content_hash("Olá   Mundo") == content_hash("olá mundo")
    assert content_hash("Olá Mundo") != content_hash("Olá Mundos")


def test_split_bucket_is_stable_and_in_range():
    assert split_bucket("Brasil") == split_bucket("Brasil")
    buckets = {split_bucket(f"Artigo {i}") for i in range(2000)}
    assert min(buckets) >= 0 and max(buckets) < 1000
    assert len(buckets) > 800  # spread across buckets


def test_strip_trailing_fragments_removes_categories_and_empty_headings():
    text = ("Itrabo é um município da Espanha.\n\nDemografia\n\n"
            "Municípios por nome da Andaluzia\nLocalidades da Espanha")
    assert strip_trailing_fragments(text) == "Itrabo é um município da Espanha."


def test_strip_trailing_fragments_keeps_final_sentence():
    text = "Primeira frase.\n\nÚltima frase termina com ponto."
    assert strip_trailing_fragments(text) == text
