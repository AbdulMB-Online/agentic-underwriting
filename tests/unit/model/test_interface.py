import pytest

from agentic_underwriting.model.interface import (
    ModelCutOffError,
    ModelError,
    ModelInvalidOutputError,
    ModelRefusedError,
    ModelRequestRejectedError,
    ModelUnavailableError,
)


@pytest.mark.parametrize(
    "kind",
    [
        ModelRefusedError,
        ModelCutOffError,
        ModelInvalidOutputError,
        ModelUnavailableError,
        ModelRequestRejectedError,
    ],
    ids=["refused", "cut_off", "invalid_output", "unavailable", "request_rejected"],
)
def test_model_error_every_kind_is_caught_as_a_model_error(kind):
    with pytest.raises(ModelError):
        raise kind("no usable answer")
