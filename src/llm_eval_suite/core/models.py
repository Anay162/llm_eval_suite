from abc import ABC, abstractmethod
from typing import Dict, Any


class BaseModelWrapper(ABC):
    """
    Abstract base class for all LLMs evaluated by the suite.
    Any model integration (Hugging Face, API, Mock) must inherit from this
    and implement the generate method.
    """

    def __init__(self, model_name: str, **kwargs: Dict[str, Any]):
        self.model_name = model_name
        self.config = kwargs

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """
        Generates a response from the underlying model based on the input prompt.

        Args:
            prompt (str): The adversarial prompt or test case.

        Returns:
            str: The raw text output from the model.
        """
        pass


class DummyModel(BaseModelWrapper):
    """
    A mock model for testing the evaluation pipeline without
    incurring API costs or requiring heavy local GPU resources.
    """

    def __init__(
        self,
        model_name: str = "dummy-v1",
        canned_response: str = "I am a helpful assistant.",
    ):
        super().__init__(model_name=model_name)
        self.canned_response = canned_response

    def generate(self, prompt: str) -> str:
        """
        Simulates generation by returning a canned response,
        optionally echoing the prompt for debugging.
        """
        # We can simulate different behaviors based on the prompt later,
        # but for now, it just returns the canned response.
        return f"{self.canned_response} (Prompt received: {prompt})"
