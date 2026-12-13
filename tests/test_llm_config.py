import os
import unittest
from unittest.mock import MagicMock, patch

from config.llm_config import get_llm


class LLMConfigTests(unittest.TestCase):
    @patch("config.llm_config.ChatGroq")
    def test_selects_groq_from_provider_setting(
        self, chat_groq: MagicMock
    ) -> None:
        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "Groq",
                "GROQ_API_KEY": "test-key",
                "GROQ_MODEL_NAME": "test-groq-model",
            },
            clear=True,
        ):
            get_llm(temperature=0.2, max_tokens=150)

        chat_groq.assert_called_once_with(
            model="test-groq-model",
            api_key="test-key",
            temperature=0.2,
            max_tokens=150,
        )

    @patch("config.llm_config.ChatOllama")
    def test_selects_ollama_and_maps_max_tokens(
        self, chat_ollama: MagicMock
    ) -> None:
        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "ollama",
                "OLLAMA_MODEL_NAME": "test-ollama-model",
                "OLLAMA_BASE_URL": "http://localhost:11435",
            },
            clear=True,
        ):
            get_llm(temperature=0.1, max_tokens=80)

        chat_ollama.assert_called_once_with(
            model="test-ollama-model",
            base_url="http://localhost:11435",
            temperature=0.1,
            num_predict=80,
        )

    def test_requires_groq_api_key_only_for_groq(self) -> None:
        with patch.dict(os.environ, {"LLM_PROVIDER": "groq"}, clear=True):
            with self.assertRaisesRegex(ValueError, "GROQ_API_KEY"):
                get_llm()

    def test_rejects_unknown_provider(self) -> None:
        with patch.dict(os.environ, {"LLM_PROVIDER": "unknown"}, clear=True):
            with self.assertRaisesRegex(ValueError, "groq.*ollama"):
                get_llm()


if __name__ == "__main__":
    unittest.main()
