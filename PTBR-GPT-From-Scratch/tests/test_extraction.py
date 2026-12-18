import json
import random

from ptgpt.finetune.extract import aggregate, field_matches, parse_json, target_text
from ptgpt.finetune.synth_emails import FIELDS, TEST_TEMPLATES, TRAIN_TEMPLATES, generate, make_example


def test_generated_examples_contain_their_key_facts():
    rng = random.Random(0)
    for template in TRAIN_TEMPLATES + TEST_TEMPLATES:
        ex = make_example(rng, template, 2026)
        t = ex["target"]
        assert set(t) == set(FIELDS)
        for key in ("reference", "shipper", "pickup_city", "delivery_city", "commodity"):
            assert str(t[key]) in ex["email"], (template.__name__, key)


def test_test_split_uses_held_out_templates(tmp_path):
    generate(tmp_path, n_train=50, n_val=10, n_test=30)
    train = {json.loads(l)["template"] for l in (tmp_path / "train.jsonl").read_text().splitlines()}
    test = {json.loads(l)["template"] for l in (tmp_path / "test.jsonl").read_text().splitlines()}
    assert train and test and not (train & test)


def test_parse_json_handles_surrounding_text_and_garbage():
    assert parse_json('Here you go:\n```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json("no json here") is None
    assert parse_json('{"a": 1,,}') is None


def test_field_matching_normalizes_types_and_case():
    target = make_example(random.Random(1), TRAIN_TEMPLATES[0], 2026)["target"]
    pred = json.loads(target_text(target))
    pred["shipper"] = pred["shipper"].upper()
    pred["weight_lbs"] = f"{target['weight_lbs']:,}"
    assert all(field_matches(pred, target).values())
    pred["pickup_state"] = "ZZ"
    assert field_matches(pred, target)["pickup_state"] is False
    assert not any(field_matches(None, target).values())


def test_aggregate_metrics():
    ok = {k: True for k in FIELDS}
    half = {k: i % 2 == 0 for i, k in enumerate(FIELDS)}
    m = aggregate([ok, half], [True, True])
    assert m["exact_record_pct"] == 50.0
    assert m["valid_json_pct"] == 100.0
    assert m["field_accuracy_pct"] == 75.0
