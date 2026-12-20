"""The response schema must convert to Gemini's Schema type (offline check of a deploy-time failure)."""

from google.genai import _transformers, types

from freight_ops.schemas import LoadTender


class _VertexClient:
    vertexai = True


def test_load_tender_converts_to_gemini_response_schema():
    schema = _transformers.t_schema(_VertexClient(), LoadTender)
    assert isinstance(schema, types.Schema)
    assert set(schema.properties) >= {"reference", "pickup_date", "equipment", "weight_lbs"}
    assert schema.properties["equipment"].enum == ["dry van", "reefer", "flatbed", "step deck", "power only"]


def test_dumped_tender_is_json_serializable(tender):
    import json

    dumped = LoadTender(**tender).model_dump()
    assert dumped["pickup_date"] == "2026-06-03"
    json.dumps(dumped)  # raised TypeError on a live run before dates were serialized
