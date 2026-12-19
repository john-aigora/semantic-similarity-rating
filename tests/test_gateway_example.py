"""Exercise the gateway example without sending requests."""

import io
import json
from unittest.mock import Mock, patch

import numpy as np
import pytest

from examples.vercel_ai_gateway_decision_model import GatewayDecisionModel


def gateway_with_answer(probabilities):
    model = GatewayDecisionModel("example", "Buy it?", api_key="unused")
    answer = {"type": "score", "score": 1.0, "probabilities": probabilities}
    model._decide = Mock(return_value={"answers": {"answer": answer}})
    return model


def test_gateway_preserves_level_order_and_normalizes_rounding():
    model = gateway_with_answer({"2": 0.33, "1": 0.44, "0": 0.22})
    levels = ["low", "middle", "high"]
    assert model.score_probabilities([], levels).shape == (0, 3)
    result = model.score_probabilities([{}], levels)
    np.testing.assert_allclose(result, np.array([[0.22, 0.44, 0.33]]) / 0.99)
    model._decide.assert_called_once()


@pytest.mark.parametrize("value", [-0.5, 0.0, 0.9, np.nan])
def test_gateway_rejects_invalid_probabilities_before_requesting_more(value):
    model = gateway_with_answer({"0": value, "1": value})
    with pytest.raises(ValueError, match="invalid score probabilities"):
        model.score_probabilities([{}, {}], ["low", "high"])
    model._decide.assert_called_once()


@pytest.mark.parametrize(
    "answer",
    [
        {"type": "refusal"},
        {"type": "score", "score": 0.5},
        {"type": "score", "score": 0.0, "probabilities": {"0": 1.0}},
        {"type": "score", "score": 0.0, "probabilities": {"0": 1, "1": 0, "2": 0}},
        {"type": "choice", "choice": "0", "probabilities": {"0": 0.5, "1": 0.5}},
        {"type": "score", "score": 0.0, "probabilities": {"0": True, "1": False}},
    ],
)
def test_gateway_requires_a_score_distribution_over_the_requested_levels(answer):
    model = GatewayDecisionModel("example", "Buy it?", api_key="unused")
    model._decide = Mock(return_value={"answers": {"answer": answer}})
    with pytest.raises(ValueError, match="one probability per level"):
        model.score_probabilities([{}, {}], ["low", "high"])
    model._decide.assert_called_once()


def test_gateway_sends_json_state_and_ordered_criteria():
    context = {"respondent": "Runner", "product": "Shake"}
    settings = {"gateway": {"zeroDataRetention": True}}
    model = GatewayDecisionModel("example", "Buy it?", "unused", settings)
    answer = {"type": "score", "score": 0.5, "probabilities": {"1": 0.5, "0": 0.49}}
    response = io.BytesIO(json.dumps({"answers": {"answer": answer}}).encode())
    with patch("urllib.request.urlopen", return_value=response) as send:
        result = model.score_probabilities([context], ["no", "yes"])
    request = send.call_args.args[0]
    assert request.get_header("Ai-model-id") == "example"
    body = json.loads(request.data)
    assert body["stateParts"] == [
        {"type": "json", "value": {**context, "survey": "Buy it?"}}
    ]
    assert body["questions"]["answer"]["type"] == "score"
    assert body["questions"]["answer"]["criteria"] == ["no", "yes"]
    assert body["providerOptions"] == settings
    np.testing.assert_allclose(result, np.array([[0.49, 0.5]]) / 0.99)
