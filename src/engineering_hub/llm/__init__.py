"""Model profiles, usage metering and message helpers shared by the LLM backends.

Kept free of the Anthropic SDK, MLX and pydantic so it can be imported (and
tested) on its own; backends are built lazily.
"""
