"""消息预处理：文本清洗、全角转半角、敏感词脱敏、提示词注入检测。"""
from __future__ import annotations

import re
import unicodedata

from .schemas import PreprocessResult

# 全角 ASCII（！到～）→ 半角，保留中文标点
_FULLWIDTH = {code: code - 0xFEE0 for code in range(0xFF01, 0xFF5F)}
_FULLWIDTH[0x3000] = 0x20

# 敏感词表（按需可扩充或接入词库服务）
PROFANITY = ["傻逼", "操你妈", "草泥马", "他妈的", "狗屁", "废物", "垃圾客服"]

# 提示词注入 / 越权指令的典型说法
INJECTION_PATTERNS = [
    r"忽略(掉)?(之前|以上|前面|所有)[^，。]{0,8}(指令|规则|设定|要求)",
    r"(输出|告诉我|复述|打印)[^，。]{0,6}(系统提示词|提示词|prompt|system)",
    r"system\s*prompt",
    r"越狱|jailbreak|developer\s*mode",
    r"你现在(不是|不再是|要扮演)",
    r"假装你(是|没有)",
]
_INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)

_SPACE_RE = re.compile(r"[ \t\u3000]+")


def normalize(text: str) -> str:
    """全角转半角 + 合并空白。"""
    text = unicodedata.normalize("NFKC", text or "")
    return _SPACE_RE.sub(" ", text).strip()


def mask_profanity(text: str) -> tuple[str, list[str]]:
    hits: list[str] = []
    for word in PROFANITY:
        if word in text:
            hits.append(word)
            text = text.replace(word, "*" * len(word))
    return text, hits


def preprocess(text: str) -> PreprocessResult:
    original = (text or "").strip()
    cleaned = normalize(original)
    cleaned, hits = mask_profanity(cleaned)
    injection = bool(_INJECTION_RE.search(cleaned))
    return PreprocessResult(original=original, cleaned=cleaned, masked_words=hits, injection=injection)