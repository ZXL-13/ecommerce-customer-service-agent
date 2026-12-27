"""情感分析：情感词典 + 程度副词加权 + 否定词翻转（离线可解释，不依赖模型）。"""
from __future__ import annotations

import re

from .schemas import SentimentResult

POSITIVE = {
    "满意": 0.6, "喜欢": 0.6, "谢谢": 0.5, "感谢": 0.6, "好评": 0.7, "划算": 0.5,
    "不错": 0.5, "好用": 0.5, "很棒": 0.7, "棒": 0.5, "赞": 0.5, "开心": 0.6,
    "耐心": 0.5, "专业": 0.4, "及时": 0.3, "解决了": 0.5, "给力": 0.6,
}
NEGATIVE = {
    "失望": -0.7, "差评": -0.8, "投诉": -0.8, "很差": -0.8, "不满意": -0.7,
    "生气": -0.8, "无语": -0.6, "垃圾": -0.9, "骗子": -1.0, "太差": -0.9,
    "态度差": -0.9, "慢": -0.4, "破损": -0.6, "坏了": -0.6, "假货": -1.0,
    "气死了": -1.0, "离谱": -0.6, "坑": -0.6, "等了很久": -0.5, "差劲": -0.8,
    "什么破": -0.8, "维权": -0.6, "举报": -0.6, "受不了": -0.8, "烦": -0.5,
}
STRONG_WORDS = {"气死了", "垃圾", "骗子", "假货", "态度差", "太差", "差劲", "什么破", "受不了", "举报"}

INTENSIFIERS = ["非常", "特别", "极其", "十分", "实在", "超级", "真的", "太", "很", "贼"]
NEGATIONS = ["不太", "不是很", "并不", "不", "没", "没有", "别", "未", "毫无"]

LEXICON = {**POSITIVE, **NEGATIVE}
_TERMS = sorted(LEXICON, key=len, reverse=True)

STRATEGY = {
    ("negative", "strong"): "安抚优先 + 主动转人工",
    ("negative", "mild"): "先共情安抚，再给出解决方案",
    ("positive", "none"): "热情回应 + 可适当推荐",
    ("neutral", "none"): "标准服务流程",
}


def _weight(word: str, prefix: str) -> float:
    """根据词前窗口里的否定词/程度副词调整权重。"""
    w = LEXICON[word]
    for neg in NEGATIONS:
        if prefix.endswith(neg):
            w = -w * 0.8
            break
    else:
        for adv in INTENSIFIERS:
            if prefix.endswith(adv):
                w *= 1.5
                break
    return w


def analyze(text: str) -> SentimentResult:
    text = text or ""
    used: list[tuple[int, int]] = []
    hits: list[tuple[str, float]] = []

    for term in _TERMS:
        start = 0
        while True:
            idx = text.find(term, start)
            if idx < 0:
                break
            end = idx + len(term)
            if not any(a < end and idx < b for a, b in used):  # 不与已匹配的长词重叠
                used.append((idx, end))
                prefix = text[max(0, idx - 4):idx]
                hits.append((term, _weight(term, prefix)))
            start = end

    if not hits:
        score = 0.0
        keywords: list[str] = []
    else:
        score = max(-1.0, min(1.0, sum(w for _, w in hits)))
        keywords = [t for t, _ in sorted(hits, key=lambda x: -abs(x[1]))]

    if score <= -0.25:
        label = "negative"
    elif score >= 0.2:
        label = "positive"
    else:
        label = "neutral"

    if label == "negative":
        strong = score <= -0.75 or any(k in STRONG_WORDS for k in keywords)
        intensity = "strong" if strong else "mild"
    else:
        intensity = "none"

    strategy = STRATEGY.get((label, intensity), "标准服务流程")
    return SentimentResult(label=label, score=round(score, 3), intensity=intensity,
                           keywords=keywords, strategy=strategy)