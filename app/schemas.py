"""数据结构定义：各个模块之间只通过这些 dataclass 传递结果。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class PreprocessResult:
    original: str
    cleaned: str
    masked_words: list[str] = field(default_factory=list)
    injection: bool = False


@dataclass
class SentimentResult:
    label: str  # positive / neutral / negative
    score: float  # -1.0 ~ 1.0
    intensity: str  # none / mild / strong
    keywords: list[str] = field(default_factory=list)
    strategy: str = ""


@dataclass
class IntentResult:
    intent: str
    intent_name: str
    confidence: float
    handler: str  # rag / tool / transfer / llm
    entities: dict[str, Any] = field(default_factory=dict)
    matched: list[str] = field(default_factory=list)


@dataclass
class ToolResult:
    tool: str
    ok: bool
    data: Any = None
    message: str = ""
    error: Optional[str] = None


@dataclass
class ChatReply:
    reply: str
    intent: str = "fallback"
    intent_name: str = "其他"
    confidence: float = 0.0
    sentiment: str = "neutral"
    escalated: bool = False
    mode: str = "offline"  # offline / deepseek
    trace: list[dict] = field(default_factory=list)
    tool_calls: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SessionState:
    session_id: str
    user_id: str = "U1001"
    history: list[dict] = field(default_factory=list)  # [{role, content}]
    pending: Optional[dict] = None  # 等待用户确认/选择的多轮动作
    escalated: bool = False
    tickets: list[str] = field(default_factory=list)
    turn: int = 0