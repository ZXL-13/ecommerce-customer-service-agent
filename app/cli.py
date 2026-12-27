"""终端对话入口（不启动 Streamlit）：python -m app.demo

输入 q 退出；输入 trace 查看上一轮处理链路；输入 reset 重置会话。
"""
from __future__ import annotations

from .agent import CustomerServiceAgent
from .schemas import SessionState


def main() -> None:
    agent = CustomerServiceAgent()
    session = SessionState(session_id="cli")
    print("🛒 电商智能客服小e（离线/DeepSeek 润色）｜输入 q 退出，trace 看链路，reset 重置")
    while True:
        try:
            msg = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if msg.lower() in ("q", "quit", "exit"):
            break
        if msg.lower() == "reset":
            session = SessionState(session_id="cli")
            print("（会话已重置）")
            continue
        if msg.lower() == "trace":
            if session.history:
                print("（上一轮链路见上屏输出）")
            continue
        reply = agent.chat(session, msg)
        print(f"\n小e> {reply.reply}\n")
        print(f"    [意图={reply.intent} 置信度={reply.confidence} 情感={reply.sentiment} "
              f"工具={'→'.join(reply.tool_calls) or '无'} 模式={reply.mode} 转人工={reply.escalated}]")
        for step in reply.trace:
            print(f"    · {step['step']}: {str(step['detail'])[:120]}")


if __name__ == "__main__":
    main()