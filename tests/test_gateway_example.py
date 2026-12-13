"""Exercise the gateway example without sending requests."""

import io
import json
from unittest.mock import Mock, patch

import numpy as np
import pytest

from examples.vercel_ai_gateway_decision_model import GatewayDecisionModel


def gateway_with_answer(probabilities):
    model = GatewayDecisionModel("example", "Which option?", api_key="unused")
    answer = {"type": "choice", "choice": "a", "probabilities": probabilities}
    model._decide = Mock(return_value={"answers": {"answer": answer}})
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


@pytest.mark.parametrize(
    "answer",
    [
        {"type": "refusal"},
        {"type": "choice", "choice": "a"},
        {"type": "choice", "choice": "a", "probabilities": {"a": 1.0}},
        {"type": "choice", "choice": "a", "probabilities": {"a": 1, "b": 0, "c": 0}},
        {"type": "choice", "choice": "c", "probabilities": {"a": 0.5, "b": 0.5}},
        {"type": "choice", "choice": "a", "probabilities": {"a": True, "b": False}},
    ],
)
def test_gateway_requires_a_choice_distribution_over_the_requested_options(answer):
    model = GatewayDecisionModel("example", "Which option?", api_key="unused")
    model._decide = Mock(return_value={"answers": {"answer": answer}})
    with pytest.raises(ValueError, match="one probability per option"):
        model.choice_probabilities([{}, {}], ["first", "second"])
    model._decide.assert_called_once()


def test_gateway_sends_json_state_and_ordered_criteria():
    context = {"respondent": "Runner", "product": "Shake"}
    settings = {"gateway": {"zeroDataRetention": True}}
    model = GatewayDecisionModel("example", "Buy it?", "unused", settings)
    answer = {"type": "choice", "choice": "b", "probabilities": {"b": 0.5, "a": 0.49}}
    response = io.BytesIO(json.dumps({"answers": {"answer": answer}}).encode())
    with patch("urllib.request.urlopen", return_value=response) as send:
        result = model.choice_probabilities([context], ["no", "yes"])
    request = send.call_args.args[0]
    assert request.get_header("Ai-model-id") == "example"
    body = json.loads(request.data)
    assert body["stateParts"] == [
        {"type": "json", "value": {**context, "survey": "Buy it?"}}
    ]
    assert body["questions"]["answer"]["criteria"] == {"a": "no", "b": "yes"}
    assert body["providerOptions"] == settings
    np.testing.assert_allclose(result, np.array([[0.49, 0.5]]) / 0.99)
