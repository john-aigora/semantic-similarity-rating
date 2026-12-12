"""Exercise the gateway example without sending requests."""

from unittest.mock import Mock

import numpy as np
import pytest

from examples.vercel_ai_gateway_decision_model import GatewayDecisionModel


def gateway_with_answer(probabilities):
    model = GatewayDecisionModel("example", "Which option?", api_key="unused")
    model._decide = Mock(
        return_value={"answers": {"answer": {"probabilities": probabilities}}}
    )
    return model


def test_gateway_preserves_option_order_and_normalizes_rounding():
    model = gateway_with_answer({"c": 0.33, "b": 0.44, "a": 0.22})
    options = ["first", "second", "third"]
    assert model.choice_probabilities([], options).shape == (0, 3)
    result = model.choice_probabilities([{}], options)
    np.testing.assert_allclose(result, np.array([[0.22, 0.44, 0.33]]) / 0.99)
    model._decide.assert_called_once()


@pytest.mark.parametrize("value", [-0.5, 0.0, 0.9, np.nan])
def test_gateway_rejects_invalid_probabilities_before_requesting_more(value):
    model = gateway_with_answer({"a": value, "b": value})
    with pytest.raises(ValueError, match="invalid choice probabilities"):
        model.choice_probabilities([{}, {}], ["first", "second"])
    model._decide.assert_called_once()
