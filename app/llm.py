"""可选的大模型接入（DeepSeek，OpenAI 兼容接口）。

没有配置 DEEPSEEK_API_KEY 时整个 Agent 完全离线运行（模板回复），配了之后只让模型做
"把已确定的回复润色得更自然"这一件事：订单号、金额、政策结论全部来自工具层，模型改不了事实。
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"

POLISH_SYSTEM_PROMPT = """你是电商平台的智能客服「小e」。下面给你一段已经写好事实的客服回复草稿，请你润色：
1. 语气亲切自然、口语化，适当使用 emoji 和换行让信息更清楚；
2. 严格保留草稿里的订单号、金额、天数、政策结论等所有事实，不得新增承诺、不得改数字；
3. 不要输出草稿之外的内容，直接给出润色后的回复文本。"""


class LLMClient:
    def __init__(self, api_key: str | None = None, base_url: str | None = None,
                 model: str | None = None, timeout: int = 30) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("DEEPSEEK_API_KEY", "")
        self.base_url = (base_url or os.getenv("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.model = model or os.getenv("DEEPSEEK_MODEL") or DEFAULT_MODEL
        self.timeout = timeout
        self.last_error: str | None = None

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _chat(self, messages: list[dict], temperature: float = 0.4) -> str:
        payload = json.dumps({"model": self.model, "messages": messages, "temperature": temperature}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=payload,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError, OSError) as exc:
            self.last_error = str(exc)
            raise

    def polish(self, draft: str) -> str:
        """润色草稿；任何异常都回退返回原草稿（保证客服永远有回复）。"""
        if not self.available:
            return draft
        try:
            return self._chat([
                {"role": "system", "content": POLISH_SYSTEM_PROMPT},
                {"role": "user", "content": f"回复草稿：\n{draft}"},
            ]) or draft
        except Exception:  # noqa: BLE001 - 兜底：调用失败就用草稿
            return draft