"""End-to-end through the real ADK runner, with a scripted model instead of Gemini."""

import asyncio

from google.adk.runners import InMemoryRunner
from google.genai import types

from fake_llm import ScriptedLlm, call, text
from freight_ops.agent import build_app

EMAIL = "Date: Mon, 01 Jun 2026\nSubject: Load LD123456\nDallas, TX -> Atlanta, GA, 42k lbs canned goods, dry van"


def run_session(app, messages):
    """Send messages in one session. A message is a str, a Content, or a callable that
    receives the events of the previous turns and returns a Content (used for approvals)."""

    async def go():
        runner = InMemoryRunner(app=app)
        session = await runner.session_service.create_session(app_name=app.name, user_id="u")
        turns = []
        for msg in messages:
            if callable(msg):
                msg = msg(turns)
            if isinstance(msg, str):
                msg = types.Content(role="user", parts=[types.Part(text=msg)])
            turns.append([e async for e in runner.run_async(user_id="u", session_id=session.id, new_message=msg)])
        final = await runner.session_service.get_session(app_name=app.name, user_id="u", session_id=session.id)
        return turns, final

    return asyncio.run(go())


def parts(events):
    return [p for e in events for p in (e.content.parts if e.content else [])]


def responses(events, name):
    return [p.function_response.response for p in parts(events)
            if p.function_response and p.function_response.name == name]


def confirmation_requests(events):
    return [p.function_call for p in parts(events)
            if p.function_call and p.function_call.name == "adk_request_confirmation"]


def answer_confirmation(confirmed: bool):
    def build(turns):
        request = confirmation_requests(turns[-1])[0]
        return types.Content(role="user", parts=[types.Part(function_response=types.FunctionResponse(
            id=request.id, name="adk_request_confirmation", response={"confirmed": confirmed}))])
    return build


def app_with(tender, steps):
    model = ScriptedLlm(steps=list(steps), extraction=tender, seen_requests=[])
    return build_app(model=model, with_analyst=False, plugins=[]), model


def test_in_band_quote_is_sent_without_approval(store, tender):
    app, _ = app_with(tender, [
        call("tender_extractor", request=EMAIL),
        call("price_tender", tender=tender),
        text("Suggested 2650 USD."),
        call("submit_quote", reference="LD123456", rate_usd=2650.0),
        text("Quote sent."),
    ])
    turns, session = run_session(app, [EMAIL, "send it"])

    priced = responses(turns[0], "price_tender")[0]
    assert priced["status"] == "ok"
    assert priced["lane"]["loads"] == 8  # the 200-day-old load is outside the 90-day window
    assert priced["decision"]["needs_human_approval"] is False
    assert not confirmation_requests(turns[1])
    sent = responses(turns[1], "submit_quote")[0]
    assert sent == {"status": "sent", "quote_id": sent["quote_id"], "approved_by": "policy"}
    assert len(store.quotes) == 1
    assert session.state["quote_decisions.LD123456"]["suggested_rate_usd"] == 2620  # median 2625, rounded to 10


def test_out_of_band_quote_waits_for_human_then_sends(store, tender):
    app, _ = app_with(tender, [
        call("tender_extractor", request=EMAIL),
        call("price_tender", tender=tender),
        text("Suggested 2650 USD."),
        call("submit_quote", reference="LD123456", rate_usd=4100.0),
        text("Quote sent after approval."),
    ])
    turns, _ = run_session(app, [EMAIL, "quote 4100", answer_confirmation(True)])

    assert len(confirmation_requests(turns[1])) == 1
    assert responses(turns[2], "submit_quote")[0]["approved_by"] == "human"
    assert len(store.quotes) == 1


def test_rejected_approval_sends_nothing(store, tender):
    app, _ = app_with(tender, [
        call("tender_extractor", request=EMAIL),
        call("price_tender", tender=tender),
        text("Suggested 2650 USD."),
        call("submit_quote", reference="LD123456", rate_usd=4100.0),
        text("Not sent."),
    ])
    turns, _ = run_session(app, [EMAIL, "quote 4100", answer_confirmation(False)])

    assert "rejected" in responses(turns[2], "submit_quote")[0]["error"]
    assert store.quotes == {}


def test_quote_for_unpriced_tender_is_never_sent_silently(store, tender):
    app, _ = app_with(tender, [call("submit_quote", reference="NOPE", rate_usd=1000.0), text("Needs approval.")])
    turns, _ = run_session(app, ["quote NOPE at 1000"])
    assert len(confirmation_requests(turns[0])) == 1
    assert store.quotes == {}


def test_invalid_tender_is_not_priced(store, tender):
    bad = {**tender, "pickup_date": "2026-05-01"}
    app, _ = app_with(bad, [call("tender_extractor", request=EMAIL), call("price_tender", tender=bad), text("Invalid.")])
    turns, session = run_session(app, [EMAIL])
    result = responses(turns[0], "price_tender")[0]
    assert result["status"] == "invalid" and "in the past" in result["problems"][0]
    assert "quote_decisions.LD123456" not in session.state


def test_retried_submit_is_idempotent(store, tender):
    app, _ = app_with(tender, [
        call("tender_extractor", request=EMAIL),
        call("price_tender", tender=tender),
        text("ok"),
        call("submit_quote", reference="LD123456", rate_usd=2650.0),
        call("submit_quote", reference="LD123456", rate_usd=2650.0),
        text("done"),
    ])
    turns, _ = run_session(app, [EMAIL, "send"])
    statuses = [r["status"] for r in responses(turns[1], "submit_quote")]
    assert statuses == ["sent", "already_sent"] and len(store.quotes) == 1
