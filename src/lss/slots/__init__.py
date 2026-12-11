"""Inference slots: one llama.cpp server (`llm-<slot>`) per GPU, and the logic that decides which
slot serves `text_llm` / `vlm` and which model is resident (README §5)."""

from lss.slots.client import ChatResult, LlamaClient, SlotError, image_part, user_message
from lss.slots.manager import LLM_TASKS, Lease, SlotManager, model_id

__all__ = [
    "LLM_TASKS",
    "ChatResult",
    "LlamaClient",
    "Lease",
    "SlotError",
    "SlotManager",
    "image_part",
    "model_id",
    "user_message",
]
