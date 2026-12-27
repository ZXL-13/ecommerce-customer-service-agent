"""命令行自检：python -m app.check_llm —— 检查 DEEPSEEK_API_KEY 是否可用。"""
from __future__ import annotations

from .llm import LLMClient


def main() -> None:
    client = LLMClient()
    if not client.available:
        print("未配置 DEEPSEEK_API_KEY → 当前为离线模式（模板回复），Agent 仍可完整运行。")
        print("如需开启润色：复制 .env.example 为 .env 并填入 DEEPSEEK_API_KEY，然后重启终端。")
        return
    print(f"检测到 API Key（model={client.model}, base_url={client.base_url}），正在请求……")
    try:
        reply = client._chat([{"role": "user", "content": "用一句话回复：连通性测试通过"}], temperature=0)
        print("✅ 连通成功，模型回复：", reply)
    except Exception as exc:  # noqa: BLE001
        print("❌ 连通失败：", exc)
        print("Agent 会自动回退离线模板回复，不影响使用。")


if __name__ == "__main__":
    main()