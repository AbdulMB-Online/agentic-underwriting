"""Arize Phoenix: sends the spans of each run to a Phoenix server to browse.

The step traces in PostgreSQL are the record of a run. Phoenix is a viewer
on top of the same run: it shows the pipeline, each agent step under it, and
each model call under its agent.

The model-call spans come from an instrumentation library that watches the
Anthropic SDK from outside. The model adapter is not changed and no agent
knows about it. Those spans carry the model, the timing and the token
counts, and not the prompt or the answer, because the intake prompt holds
the applicant's own words.
"""

import os

from openinference.instrumentation import TraceConfig
from openinference.instrumentation.anthropic import AnthropicInstrumentor
from phoenix.otel import register

ENDPOINT_SETTING = "PHOENIX_COLLECTOR_ENDPOINT"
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
    provider = register(
        endpoint=f"{endpoint.rstrip('/')}/v1/traces",
        protocol="http/protobuf",
        project_name=PROJECT_NAME,
        batch=True,
        verbose=False,
    )
    AnthropicInstrumentor().instrument(
        tracer_provider=provider,
        config=TraceConfig(hide_inputs=True, hide_outputs=True),
    )
    return endpoint
