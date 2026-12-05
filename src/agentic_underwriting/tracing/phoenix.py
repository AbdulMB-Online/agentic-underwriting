"""Arize Phoenix: sends the spans of each run to a Phoenix server to browse.

The step traces in PostgreSQL are the record of a run. Phoenix is a viewer
on top of the same run: it shows the pipeline, each agent step under it, and
each model call under its agent.

The model-call spans come from an instrumentation library that watches the
Anthropic SDK from outside. The model adapter is not changed and no agent
knows about it. Those spans always carry the model, the timing and the
token counts. What they carry of the prompt and the answer is a setting:

- By default, nothing. The intake prompt holds the applicant's own words.
- With `PHOENIX_MODEL_CONTENT=masked`, the prompt and the answer, with the
  applicant's name and street masked wherever they appear. This matches
  text, so it suits synthetic data and a Phoenix on this machine.
"""

import os

from openinference.instrumentation import TraceConfig
from openinference.instrumentation.anthropic import AnthropicInstrumentor
from phoenix.otel import BatchSpanProcessor, TracerProvider, register

from agentic_underwriting.tracing.redaction import RedactingSpanProcessor, activate

ENDPOINT_SETTING = "PHOENIX_COLLECTOR_ENDPOINT"
CONTENT_SETTING = "PHOENIX_MODEL_CONTENT"
MASKED = "masked"
PROJECT_NAME = "agentic-underwriting"


def send_spans_to_phoenix_from_environment() -> str | None:
    """Start sending spans to Phoenix when its address is set.

    Returns the address, or nothing when the setting is empty and no spans
    are sent. Call it once, before the first run.
    """
    endpoint = os.environ.get(ENDPOINT_SETTING)
    if not endpoint:
        return None
    # Spans are sent in the background, so sending adds nothing to the time
    # a step is measured to take. What is left is sent when the process ends.
    traces_endpoint = f"{endpoint.rstrip('/')}/v1/traces"
    provider = register(
        endpoint=traces_endpoint,
        protocol="http/protobuf",
        project_name=PROJECT_NAME,
        batch=True,
        verbose=False,
    )
    if os.environ.get(CONTENT_SETTING, "").strip().lower() == MASKED:
        # Every span now goes through the redactor on its way out. It holds a
        # run's spans until the run ends and masks them before sending.
        redactor = RedactingSpanProcessor(
            BatchSpanProcessor(endpoint=traces_endpoint, protocol="http/protobuf")
        )
        assert isinstance(provider, TracerProvider)
        provider.add_span_processor(redactor, replace_default_processor=True)
        activate(redactor)
        AnthropicInstrumentor().instrument(tracer_provider=provider)
    else:
        AnthropicInstrumentor().instrument(
            tracer_provider=provider,
            config=TraceConfig(hide_inputs=True, hide_outputs=True),
        )
    return endpoint
