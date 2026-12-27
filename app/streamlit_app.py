"""Streamlit 界面：左侧配置 + 右侧对话，每轮回复可展开查看处理链路（trace）。

启动：streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agent import CustomerServiceAgent  # noqa: E402
from app.schemas import SessionState  # noqa: E402

st.set_page_config(page_title="电商智能客服 Agent · 小e", page_icon="🛒", layout="wide")

EXAMPLES = [
    "你好",
    "查一下我的订单",
    "查订单 EC20261201001 的物流",
    "我要退货",
    "订单 EC20261215002 想退货",
    "订单 EC20261220005 的杯子裂了，要退货",
    "蓝牙耳机有什么优惠",
    "退货运费谁出",
    "你们这什么垃圾客服，气死了",
    "转人工",
]


@st.cache_resource
def get_agent() -> CustomerServiceAgent:
    return CustomerServiceAgent()


agent = get_agent()
if "session" not in st.session_state:
    st.session_state.session = SessionState(session_id="web", user_id="U1001")
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------- 侧边栏 ----------------
with st.sidebar:
    st.header("⚙️ 会话设置")
    user_id = st.selectbox("当前用户", ["U1001（林晓）", "U1002（周航）"]).split("（")[0]
    llm_available = agent.llm.available
    mode = st.radio(
        "回复润色模式",
        ["离线模式（模板回复）", "自动（有 Key 用 DeepSeek 润色）"],
        index=1 if llm_available else 0,
        help="DeepSeek 只负责润色措辞；订单号、金额、退款结论全部来自工具层，模型改不了事实。",
    )
    agent.use_llm = llm_available and mode.startswith("自动")
    st.caption(f"DeepSeek Key：{'已配置 ✅' if llm_available else '未配置（.env 里填 DEEPSEEK_API_KEY 可开启）'}")

    if st.button("🔄 重置会话", use_container_width=True):
        st.session_state.session = SessionState(session_id="web", user_id=user_id)
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("📊 当前会话状态")
    sess: SessionState = st.session_state.session
    st.write(f"轮次：{sess.turn}")
    st.write(f"已转人工：{'是' if sess.escalated else '否'}")
    st.write("挂起动作：", sess.pending["action"] if sess.pending else "无")
    if sess.tickets:
        st.write("已建工单：", "、".join(sess.tickets))

    st.divider()
    st.subheader("🧪 示例问题")
    for ex in EXAMPLES:
        if st.button(ex, key=f"ex_{ex}", use_container_width=True):
            st.session_state.queued_input = ex

if st.session_state.session.user_id != user_id:  # 切换用户 → 重置会话
    st.session_state.session = SessionState(session_id="web", user_id=user_id)
    st.session_state.messages = []

st.title("🛒 电商智能客服 Agent · 小e")
st.caption("预处理 → 敏感词/注入检测 → 情感分析 → 意图识别 → RAG 知识库 / 业务工具 / 转人工 → 模板或 DeepSeek 润色")

for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "🛒"):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            meta = m.get("meta", {})
            st.caption(f"意图：{meta.get('intent_name')}（{meta.get('intent')}，置信度 {meta.get('confidence')}）｜"
                       f"情感：{meta.get('sentiment')}｜工具：{' → '.join(meta.get('tool_calls') or []) or '无'}｜"
                       f"模式：{meta.get('mode')}｜{'已转人工' if meta.get('escalated') else '未转人工'}")
            with st.expander("查看处理链路（trace）"):
                for step in meta.get("trace", []):
                    st.markdown(f"**{step['step']}**  \n`{step['detail']}`")

prompt = st.chat_input("想咨询订单、物流、退货退款还是商品？") or st.session_state.pop("queued_input", None)

if prompt:
    session: SessionState = st.session_state.session
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(prompt)
    with st.chat_message("assistant", avatar="🛒"):
        with st.spinner("思考中…"):
            reply = agent.chat(session, prompt)
        st.markdown(reply.reply)
        st.caption(f"意图：{reply.intent_name}（{reply.intent}，置信度 {reply.confidence}）｜"
                   f"情感：{reply.sentiment}｜工具：{' → '.join(reply.tool_calls) or '无'}｜"
                   f"模式：{reply.mode}｜{'已转人工' if reply.escalated else '未转人工'}")
        with st.expander("查看处理链路（trace）"):
            for step in reply.trace:
                st.markdown(f"**{step['step']}**  \n`{step['detail']}`")
    st.session_state.messages.append({"role": "assistant", "content": reply.reply, "meta": reply.to_dict()})
    st.rerun()