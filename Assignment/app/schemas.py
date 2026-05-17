"""Wire schemas for /chat. Frozen to the PDF spec — deviation breaks scoring."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, HttpUrl


class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)


class Recommendation(BaseModel):
    name: str
    url: HttpUrl
    test_type: str


class ChatResponse(BaseModel):
    reply: str
    recommendations: list[Recommendation]
    end_of_conversation: bool
