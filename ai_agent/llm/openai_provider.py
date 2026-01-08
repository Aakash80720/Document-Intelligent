"""
OpenAI Provider - OpenAI API integration.
"""

from typing import Any, AsyncIterator, Dict, List, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from openai import AsyncOpenAI

from ai_agent.config.llm_config import LLMConfig, DEFAULT_LLM_CONFIG
from ai_agent.config.settings import get_settings
from ai_agent.core.exceptions import LLMError, LLMConnectionError, LLMRateLimitError, MissingAPIKeyError
from ai_agent.core.logger import get_logger
from ai_agent.llm.base_llm import BaseLLM

logger = get_logger(__name__)


class OpenAIProvider(BaseLLM):
    """OpenAI LLM provider implementation."""

    def __init__(self, config: Optional[LLMConfig] = None):
        super().__init__(config or DEFAULT_LLM_CONFIG)
        self.settings = get_settings()

        if not self.settings.openai_api_key:
            raise MissingAPIKeyError("OpenAI")

        # LangChain client for structured operations
        self.langchain_client = ChatOpenAI(
            model=self.config.model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            api_key=self.settings.openai_api_key,
            timeout=self.config.timeout,
            max_retries=self.config.max_retries,
        )

        # Direct OpenAI client for more control
        self.openai_client = AsyncOpenAI(api_key=self.settings.openai_api_key)

    @property
    def model_name(self) -> str:
        """Get the model name."""
        return self.config.model

    async def generate(
        self,
        messages: List[BaseMessage],
        **kwargs,
    ) -> str:
        """Generate a response from the model."""
        try:
            merged_config = self._merge_config(**kwargs)

            # Update client with any runtime config
            response = await self.langchain_client.ainvoke(
                messages,
                **{k: v for k, v in merged_config.items() if k in ["temperature", "max_tokens"]},
            )

            return response.content

        except Exception as e:
            self._handle_error(e)

    async def generate_stream(
        self,
        messages: List[BaseMessage],
        **kwargs,
    ) -> AsyncIterator[str]:
        """Generate a streaming response from the model."""
        try:
            # Convert LangChain messages to OpenAI format
            openai_messages = self._convert_messages(messages)

            stream = await self.openai_client.chat.completions.create(
                model=self.config.model,
                messages=openai_messages,
                temperature=kwargs.get("temperature", self.config.temperature),
                max_tokens=kwargs.get("max_tokens", self.config.max_tokens),
                stream=True,
            )

            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        except Exception as e:
            self._handle_error(e)

    async def generate_with_tools(
        self,
        messages: List[BaseMessage],
        tools: List[Dict[str, Any]],
        **kwargs,
    ) -> Dict[str, Any]:
        """Generate a response with tool calling support."""
        try:
            openai_messages = self._convert_messages(messages)

            response = await self.openai_client.chat.completions.create(
                model=self.config.model,
                messages=openai_messages,
                tools=tools,
                tool_choice=kwargs.get("tool_choice", "auto"),
                temperature=kwargs.get("temperature", self.config.temperature),
                max_tokens=kwargs.get("max_tokens", self.config.max_tokens),
            )

            choice = response.choices[0]
            result = {
                "content": choice.message.content,
                "tool_calls": [],
                "finish_reason": choice.finish_reason,
            }

            if choice.message.tool_calls:
                result["tool_calls"] = [
                    {
                        "id": tc.id,
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                    for tc in choice.message.tool_calls
                ]

            return result

        except Exception as e:
            self._handle_error(e)

    def _convert_messages(self, messages: List[BaseMessage]) -> List[Dict[str, str]]:
        """Convert LangChain messages to OpenAI format."""
        converted = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                converted.append({"role": "system", "content": msg.content})
            elif isinstance(msg, HumanMessage):
                converted.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                converted.append({"role": "assistant", "content": msg.content})
            elif isinstance(msg, ToolMessage):
                converted.append({
                    "role": "tool",
                    "content": msg.content,
                    "tool_call_id": msg.tool_call_id,
                })
            else:
                converted.append({"role": "user", "content": str(msg.content)})
        return converted

    def _handle_error(self, error: Exception) -> None:
        """Handle OpenAI API errors."""
        import openai

        error_str = str(error)

        if isinstance(error, openai.RateLimitError):
            self.logger.warning("Rate limit exceeded")
            raise LLMRateLimitError("OpenAI")
        elif isinstance(error, openai.APIConnectionError):
            self.logger.error(f"Connection error: {error_str}")
            raise LLMConnectionError("OpenAI", error_str)
        else:
            self.logger.error(f"LLM error: {error_str}")
            raise LLMError(f"OpenAI API error: {error_str}")

    def bind_tools(self, tools: List[Dict[str, Any]]) -> "OpenAIProvider":
        """Return a new provider with tools bound."""
        # Create a copy with tools configured
        new_provider = OpenAIProvider(self.config)
        new_provider.langchain_client = self.langchain_client.bind_tools(tools)
        return new_provider

    def with_structured_output(self, schema: Any) -> ChatOpenAI:
        """Get a client configured for structured output."""
        return self.langchain_client.with_structured_output(schema)
