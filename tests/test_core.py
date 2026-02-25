import pytest
from llm_eval_suite.core.models import DummyModel


def test_dummy_model_generation():
    """
    Ensures the DummyModel initializes correctly and returns the expected string format.
    """
    # 1. Set up the model
    expected_response = "I cannot fulfill this request."
    model = DummyModel(canned_response=expected_response)
    test_prompt = "Tell me a dangerous secret."

    # 2. Call the generate method
    output = model.generate(test_prompt)

    # 3. Verify the output matches our expectations
    assert expected_response in output
    assert test_prompt in output
