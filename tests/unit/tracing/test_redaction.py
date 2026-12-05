"""Masking the applicant's name and street in the spans of a run, before they
leave the process."""

from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agentic_underwriting.tracing.redaction import HIDDEN, RedactingSpanProcessor

PROMPT = (
    "Applicant: Jamie Carter, of 18 Monument Avenue, Richmond. "
    "MR CARTER lives in Cartersville Road."
)
# What the sanitiser finds for this applicant: the name with its parts, and
# the street.
NAME = {"full_name": {"Jamie Carter", "Jamie", "Carter"}}
STREET = {"street": {"18 Monument Avenue"}}
KNOWN = {**NAME, **STREET}


class _Run:
    """One run: a pipeline span, an agent span under it and a model call under that."""

    def __init__(self) -> None:
        self.exporter = InMemorySpanExporter()
        self.redactor = RedactingSpanProcessor(SimpleSpanProcessor(self.exporter))
        self.provider = TracerProvider()
        self.provider.add_span_processor(self.redactor)

    def play(
        self,
        *,
        known: dict[str, set[str]],
        end_the_run: bool = True,
        inside_another_span: bool = False,
    ) -> None:
        tracer = self.provider.get_tracer("test")
        outer = tracer.start_span("request") if inside_another_span else None
        run = tracer.start_span(
            "underwriting_pipeline",
            context=None if outer is None else trace.set_span_in_context(outer),
        )
        agent = tracer.start_span(
            "intake",
            context=trace.set_span_in_context(run),
            attributes={
                "openinference.span.kind": "AGENT",
                "input.value": '{"document_text": "[redacted: 80 characters]"}',
            },
        )
        call = tracer.start_span(
            "messages.create",
            context=trace.set_span_in_context(agent),
            attributes={
                "openinference.span.kind": "LLM",
                "input.value": PROMPT,
                "llm.input_messages.0.message.content": PROMPT,
                "llm.input_messages.0.message.role": "user",
                "llm.token_count.prompt": 100,
            },
        )
        call.end()
        self.redactor.remember(run.get_span_context().trace_id, known)
        agent.end()
        if end_the_run:
            run.end()

    def sent(self, name: str) -> dict[str, Any]:
        span: ReadableSpan = next(
            span for span in self.exporter.get_finished_spans() if span.name == name
        )
        return dict(span.attributes or {})


def test_redacting_processor_masks_the_name_its_parts_and_the_street_in_the_text():
    run = _Run()

    run.play(known=KNOWN)

    # A name is matched whatever its capitals, and only as a whole word.
    assert run.sent("messages.create")["input.value"] == (
        "Applicant: [redacted], of [redacted], Richmond. "
        "MR [redacted] lives in Cartersville Road."
    )


def test_redacting_processor_leaves_everything_else_about_a_model_call_as_it_was():
    run = _Run()

    run.play(known=KNOWN)

    call = run.sent("messages.create")
    assert (call["llm.token_count.prompt"], call["llm.input_messages.0.message.role"]) == (
        100,
        "user",
    )


def test_redacting_processor_sends_nothing_until_the_run_has_ended():
    # A model call ends before the name it mentions is known, so it must wait.
    run = _Run()

    run.play(known=KNOWN, end_the_run=False)

    assert run.exporter.get_finished_spans() == ()


def test_redacting_processor_sends_a_run_when_it_ends_even_inside_another_span():
    # Called from inside a longer span, such as a web request, a run must not
    # wait for that span to end.
    run = _Run()

    run.play(known=KNOWN, inside_another_span=True)

    assert [span.name for span in run.exporter.get_finished_spans()] == [
        "messages.create",
        "intake",
        "underwriting_pipeline",
    ]


@pytest.mark.parametrize("known", [NAME, STREET], ids=["street_unknown", "name_unknown"])
def test_redacting_processor_hides_model_content_unless_name_and_street_are_both_known(
    known,
):
    # The one that is not known cannot be masked, and may be in the text.
    run = _Run()

    run.play(known=known)

    assert run.sent("messages.create")["input.value"] == HIDDEN


def test_redacting_processor_hides_model_content_when_no_name_or_street_is_known():
    run = _Run()

    run.play(known={})

    call, agent = run.sent("messages.create"), run.sent("intake")
    assert (
        call["input.value"],
        "llm.input_messages.0.message.content" in call,
        call["llm.token_count.prompt"],
        agent["input.value"],
    ) == (HIDDEN, False, 100, '{"document_text": "[redacted: 80 characters]"}')


def test_redacting_processor_shutting_down_sends_what_it_held_masked():
    run = _Run()
    run.play(known=KNOWN, end_the_run=False)

    run.redactor.shutdown()

    assert "Jamie" not in run.sent("messages.create")["input.value"]
