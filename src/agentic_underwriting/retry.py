"""Retry policy: how often a failed step is tried again, and which failures
are worth another try.

The pipeline applies this to every agent step. A step that still fails when
its attempts are used up, or that fails in a way another try cannot fix, is
not tried again: its case is escalated to a person.
"""

from dataclasses import dataclass

from agentic_underwriting.model.interface import (
    ModelCutOffError,
    ModelInvalidOutputError,
    ModelUnavailableError,
)

# Failures that another try can get past. The model service timing out or
# failing is temporary. A reply that was cut off or did not fit the shape
# asked for is the model's own doing, and it may answer properly next time.
#
# Everything else is not retried. A refusal, or a request the service
# rejects for a wrong key or model, comes back the same however often it is
# sent. An error that is none of these is a fault in this code, and running
# the faulty code again does not mend it.
WORTH_RETRYING = (ModelUnavailableError, ModelCutOffError, ModelInvalidOutputError)


@dataclass(frozen=True)
class RetryPolicy:
    """How many times a step may be tried, and how long to wait in between.

    The wait doubles each time: with the defaults a step is tried, then
    tried again after 1 second, then a last time after 2 more.
    """

    max_attempts: int = 3
    first_wait_seconds: float = 1.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("a retry policy must allow at least one attempt")
        if self.first_wait_seconds < 0:
            raise ValueError("a wait cannot be shorter than no time at all")

    def wait_before(self, attempt: int) -> float:
        """Seconds to wait before this attempt, which is the second or a later one."""
        return self.first_wait_seconds * 2.0 ** (attempt - 2)


def worth_retrying(error: BaseException) -> bool:
    """Whether trying the step again could get past this failure."""
    return isinstance(error, WORTH_RETRYING)
