"""Agent 编排层：预处理 → 注入拦截 → 情感分析 → 意图识别 → 路由（RAG / 工具 / 转人工）→ 回复。

关键设计：
- 退款"能不能退、退多少"由 tools.check_refund 的确定性规则决定，模型只负责润色措辞；
- 多轮确认（选订单 → 确认退款）用 SessionState.pending 显式管理，不依赖模型记忆；
- 每一步都写进 trace，界面上可以逐步展开查看。
"""
from __future__ import annotations

import re

from . import sentiment as sentiment_mod
from .llm import LLMClient
from .nlu import NLU, ORDER_NO_RE
from .preprocess import normalize, preprocess
from .rag import KnowledgeBase
from .schemas import ChatReply, PreprocessResult, SentimentResult, SessionState
from .tools import STATUS_TEXT, Store

GREETING_REPLY = ("您好！我是智能客服小e，很高兴为您服务～\n"
                  "我可以帮您：📦 查订单/物流　💸 退货退款　🔍 商品与优惠咨询\n请问有什么可以帮您？")
INJECTION_REPLY = ("抱歉，我只能作为电商智能客服为您服务，没法执行修改规则、扮演其他角色或输出内部设定的请求。"
                   "如果您有订单、退款、商品方面的问题，我很乐意帮忙～")
CONFIRM_WORDS = ("确认", "确定", "好的", "好", "可以", "同意", "是的", "对", "嗯", "行", "没问题", "提交", "退吧")
CANCEL_WORDS = ("算了", "不用了", "先不", "不要了", "取消", "不退了", "暂不", "再想想")
LOGISTICS_WORDS = ("物流", "快递", "到哪", "签收", "派送", "运单", "什么时候到", "几天到", "发货")
UUID_SAFE = ("positive", "neutral", "negative")


class CustomerServiceAgent:
    def __init__(self, store: Store | None = None, kb: KnowledgeBase | None = None,
                 llm: LLMClient | None = None, enable_llm: bool | None = None) -> None:
        self.store = store or Store()
        self.kb = kb or KnowledgeBase()
        self.nlu = NLU()
        self.llm = llm if llm is not None else LLMClient()
        self.use_llm = bool(self.llm.available) and enable_llm is not False

    # ==================== 对外入口 ====================
    def chat(self, session: SessionState, message: str) -> ChatReply:
        session.turn += 1
        trace: list[dict] = []
        tool_calls: list[str] = []

        pre = preprocess(message)
        detail = f"清洗后：{pre.cleaned!r}"
        if pre.masked_words:
            detail += f"｜敏感词已脱敏：{pre.masked_words}"
        if pre.injection:
            detail += "｜检测到提示词注入"
        trace.append({"step": "1. 消息预处理", "detail": detail})

        if not pre.cleaned:
            return self._finish(session, "您好，我在的～请问有什么可以帮您？", "fallback", "其他", 0.0,
                                SentimentResult("neutral", 0.0, "none", [], "标准服务流程"), trace, tool_calls, pre.original)

        if pre.injection:
            return self._finish(session, INJECTION_REPLY, "security", "安全拦截", 0.99,
                                SentimentResult("neutral", 0.0, "none", [], "安全策略：拒绝越权指令"), trace, tool_calls, pre.original)

        sent = sentiment_mod.analyze(normalize(pre.original))
        trace.append({"step": "2. 情感分析",
                      "detail": f"{sent.label}（score={sent.score}，强度={sent.intensity}）关键词={sent.keywords} → 策略：{sent.strategy}"})

        # ---- 多轮：上一轮在等用户确认 / 选订单 ----
        if session.pending:
            handled = self._handle_pending(session, pre, trace, tool_calls)
            if handled is not None:
                text, code, name, conf, esc = handled
                return self._finish(session, text, code, name, conf, sent, trace, tool_calls, pre.original, esc)

        intent = self.nlu.recognize(pre.cleaned)
        trace.append({"step": "3. 意图识别",
                      "detail": f"{intent.intent} / {intent.intent_name}（置信度 {intent.confidence}）命中={intent.matched} 实体={intent.entities}"})

        esc = False
        if intent.intent in ("human_agent", "complaint"):
            text, esc = self._handle_transfer(session, pre, intent, trace, tool_calls)
        elif intent.intent == "greeting":
            text = GREETING_REPLY
        elif intent.intent == "order_query":
            text = self._handle_order(session, pre, intent, trace, tool_calls)
        elif intent.intent == "refund_request":
            text, esc = self._handle_refund(session, pre, intent, trace, tool_calls)
        elif intent.intent == "product_inquiry":
            text = self._handle_product(session, pre, intent, trace, tool_calls)
        else:
            text, esc = self._handle_fallback(session, pre, sent, trace, tool_calls)

        return self._finish(session, text, intent.intent, intent.intent_name, intent.confidence, sent, trace, tool_calls, pre.original, esc)

    # ==================== 各意图处理 ====================
    def _handle_transfer(self, session, pre, intent, trace, tool_calls):
        ticket_no = None
        if intent.intent == "complaint":
            res = self.store.create_ticket(session.user_id, "投诉", "用户投诉/反馈", pre.cleaned)
            tool_calls.append("create_ticket")
            trace.append({"step": "4. 调用工具 create_ticket", "detail": res.data})
            ticket_no = res.data["ticket_no"]
            session.tickets.append(ticket_no)
        res = self.store.transfer_human(session.user_id, reason=intent.intent)
        tool_calls.append("transfer_human")
        trace.append({"step": "5. 调用工具 transfer_human", "detail": res.data})
        session.escalated = True
        parts = []
        if ticket_no:
            parts.append(f"非常抱歉给您带来了不好的体验。您的反馈我已记录为工单 {ticket_no}，会有专人跟进核实处理。")
        else:
            parts.append("好的，正在为您转接人工客服。")
        d = res.data
        parts.append(f"👤 排队号：{d['queue_no']}，预计等待 {d['wait_minutes']} 分钟（人工服务时间 {d['service_hours']}）。")
        return "\n".join(parts), True

    def _handle_order(self, session, pre, intent, trace, tool_calls):
        order_no = intent.entities.get("order_no")
        want_logistics = any(w in pre.cleaned for w in LOGISTICS_WORDS)
        if order_no:
            res = self.store.query_order(session.user_id, order_no)
            tool_calls.append("query_order")
            trace.append({"step": "4. 调用工具 query_order", "detail": res.data if res.ok else res.message})
            if not res.ok:
                return f"没有查到订单 {order_no}，请核对一下订单号～\n\n" + self._order_list_text(session)
            view = res.data
            text = self._format_order(view)
            if want_logistics and view.get("logistics"):
                lr = self.store.query_logistics(session.user_id, order_no)
                tool_calls.append("query_logistics")
                trace.append({"step": "5. 调用工具 query_logistics", "detail": lr.data})
                lg = lr.data
                text += (f"\n\n🚚 物流详情\n承运商：{lg['carrier']}\n运单号：{lg['tracking_no']}\n"
                         f"最新进度：{lg['latest']}\n预计送达：{lg['expected']}")
            return text
        res = self.store.query_order(session.user_id)
        tool_calls.append("query_order")
        trace.append({"step": "4. 调用工具 query_order（订单列表）", "detail": f"{len(res.data)} 笔订单"})
        return ("您名下共有 {} 笔订单：\n".format(len(res.data))
                + "\n".join(self._order_line(v) for v in res.data)
                + "\n\n把订单号发我，就可以帮您查详情或物流啦～")

    def _handle_refund(self, session, pre, intent, trace, tool_calls):
        cleaned = pre.cleaned
        is_exchange = "换货" in cleaned
        order_no = intent.entities.get("order_no")
        sku = (intent.entities.get("product") or {}).get("sku")
        target = None
        if order_no:
            target = self.store.find_order(session.user_id, order_no)
            if not target:
                return f"没有查到订单 {order_no}，请核对一下订单号～\n\n" + self._order_list_text(session), False
        elif sku:
            matches = sorted([o for o in self.store.orders_of(session.user_id)
                              if o["sku"] == sku and o["status"] in ("paid", "shipped", "delivered")],
                             key=lambda o: o["created_at"], reverse=True)
            if matches:
                target = matches[0]
        if target is None:
            cands = [o for o in self.store.orders_of(session.user_id) if o["status"] in ("paid", "shipped", "delivered")]
            if not cands:
                return "您名下暂时没有可以申请售后的订单哦～", False
            if len(cands) == 1:
                target = cands[0]
            else:
                session.pending = {"action": "choose_order", "candidates": [o["order_no"] for o in cands],
                                   "reason": cleaned, "is_exchange": is_exchange}
                trace.append({"step": "4. 多轮：待用户选择订单", "detail": session.pending["candidates"]})
                lines = [f"{i}. {o['order_no']}｜{o['product']}｜{STATUS_TEXT[o['status']]}｜已付 ¥{o['paid']:.2f}"
                         for i, o in enumerate(cands, 1)]
                return ("好的，您名下有 {} 笔订单可以申请售后，请问是哪一笔？\n".format(len(cands))
                        + "\n".join(lines) + "\n\n直接回复序号或订单号就行～"), False
        return self._check_and_ask_confirm(session, target["order_no"], cleaned, is_exchange, trace, tool_calls)

    def _check_and_ask_confirm(self, session, order_no, reason, is_exchange, trace, tool_calls):
        res = self.store.check_refund(session.user_id, order_no, reason=reason, is_exchange=is_exchange)
        tool_calls.append("check_refund")
        trace.append({"step": "4. 调用工具 check_refund（退款资格判定）", "detail": res.data if res.ok else res.message})
        if not res.ok:
            return res.message, False
        d = res.data
        if not d["eligible"]:
            return (f"抱歉，这笔订单暂时无法自助办理退款：\n📦 {d['order_no']}｜{d['product']}\n原因：{d['message']}\n\n"
                    "如果对处理结果有疑问，回复「转人工」我帮您叫人工客服。"), False
        session.pending = {"action": "refund_confirm", "order_no": d["order_no"], "rtype": d["type"],
                           "title": d["title"], "amount": d["amount"], "note": d.get("note", ""), "reason": reason}
        trace.append({"step": "5. 多轮：等待用户确认退款", "detail": session.pending})
        return (f"已为您核对：\n📦 订单：{d['order_no']}（{d['product']}）\n🛠 售后类型：{d['title']}\n"
                f"💰 退款金额：¥{d['amount']:.2f}\n📌 说明：{d['note']}\n\n"
                "请确认是否提交申请？回复「确认」提交，回复「算了」取消。"), False

    def _handle_product(self, session, pre, intent, trace, tool_calls):
        cleaned = pre.cleaned
        prods: list[dict] = []
        if intent.entities.get("product"):
            p = self.store.find_product_by_sku(intent.entities["product"]["sku"])
            if p:
                prods = [p]
        if not prods:
            prods = self.store.search_products(cleaned)[:3]
        if prods:
            tool_calls.append("query_product")
            trace.append({"step": "4. 调用工具 query_product", "detail": [p["sku"] for p in prods]})
            text = "\n\n".join(self._format_product(p) for p in prods[:3])
            kb_res = self.kb.best(cleaned)
            if kb_res and kb_res["keyword_hits"] and kb_res["entry"]["category"] not in ("商品保修",):
                text += f"\n\n📖 相关说明：{kb_res['entry']['answer']}"
            return text
        res = self.kb.search(cleaned, top_k=2)
        trace.append({"step": "4. 调用工具 search_knowledge（RAG）",
                      "detail": [{"id": r["entry"]["id"], "score": r["score"]} for r in res]})
        if res:
            tool_calls.append("search_knowledge")
            return self._kb_text(res)
        return "抱歉，我暂时没找到相关的商品或政策信息～您可以换个说法，或者回复「转人工」让客服帮您查询。"

    def _handle_fallback(self, session, pre, sent, trace, tool_calls):
        res = self.kb.search(pre.cleaned, top_k=2)
        trace.append({"step": "4. 调用工具 search_knowledge（RAG）",
                      "detail": [{"id": r["entry"]["id"], "score": r["score"]} for r in res]})
        if res and res[0]["score"] >= 1.0:
            tool_calls.append("search_knowledge")
            return self._kb_text(res), False
        if sent.label == "negative" and sent.intensity == "strong":
            tr = self.store.transfer_human(session.user_id, reason="用户情绪激动且问题未识别")
            tool_calls.append("transfer_human")
            trace.append({"step": "5. 兜底：强负面情绪 → 转人工", "detail": tr.data})
            session.escalated = True
            return (f"抱歉没能第一时间理解您的问题，我已经为您转接人工客服：排队号 {tr.data['queue_no']}，"
                    f"预计等待 {tr.data['wait_minutes']} 分钟。"), True
        return ("抱歉，我还没太理解您的意思～您可以这样问我：\n"
                "• 查订单 / 查物流（如「查订单 EC20261201001 的物流」）\n"
                "• 退货退款（如「订单 EC20261220005 想退货」）\n"
                "• 商品与优惠咨询（如「蓝牙耳机有什么优惠」）\n"
                "或者直接回复「转人工」找我的同事～"), False

    # ==================== 多轮挂起动作 ====================
    def _handle_pending(self, session, pre, trace, tool_calls):
        p = session.pending
        text = pre.cleaned

        if p["action"] == "choose_order":
            chosen = None
            m = ORDER_NO_RE.search(text)
            if m and m.group(0).upper() in p["candidates"]:
                chosen = m.group(0).upper()
            if chosen is None:
                dm = re.search(r"[1-9]", text)
                if dm and 1 <= int(dm.group(0)) <= len(p["candidates"]):
                    chosen = p["candidates"][int(dm.group(0)) - 1]
            if chosen is None:
                ents = self.nlu.extract_entities(text)
                sku = (ents.get("product") or {}).get("sku")
                if sku:
                    for no in p["candidates"]:
                        o = self.store.find_order(session.user_id, no)
                        if o and o["sku"] == sku:
                            chosen = no
                            break
            if chosen is None:
                if any(w in text for w in CANCEL_WORDS):
                    session.pending = None
                    return "好的，已为您取消本次售后申请，有需要随时找我～", "refund_request", "退款退货", 0.9, False
                return None  # 不是回答 → 当作新问题走正常流程
            session.pending = None
            trace.append({"step": "3.5 多轮上下文", "detail": f"用户选择订单 {chosen}，继续售后资格判定"})
            reply, esc = self._check_and_ask_confirm(session, chosen, p.get("reason", ""), p.get("is_exchange", False), trace, tool_calls)
            return reply, "refund_request", "退款退货", 0.92, esc

        if p["action"] == "refund_confirm":
            if any(w in text for w in CANCEL_WORDS) and not any(w in text for w in ("确认", "确定", "提交")):
                session.pending = None
                return "好的，已为您取消本次售后申请，订单保持原状～", "refund_request", "退款退货", 0.9, False
            if any(w in text for w in CONFIRM_WORDS):
                session.pending = None
                res = self.store.create_refund(session.user_id, p["order_no"], p["rtype"], p["title"], p["amount"], p["reason"])
                tool_calls.append("create_refund")
                trace.append({"step": "4. 调用工具 create_refund", "detail": res.data})
                d = res.data
                if p["rtype"] == "exchange":
                    tail = f"换货单号：{d['refund_no']}\n后续请按短信指引寄回商品（或等待上门取件）。"
                    amount_line = ""
                else:
                    tail = (f"退款单号：{d['refund_no']}\n预计 1-3 个工作日原路退回（微信/支付宝），"
                            "银行卡 3-7 个工作日到账。")
                    amount_line = f"退款金额：¥{d['amount']:.2f}\n"
                return (f"✅ 申请已提交成功！\n订单：{d['order_no']}（{d['product']}）\n售后类型：{d['title']}\n"
                        f"{amount_line}{tail}\n\n进度可在「我的-退款/售后」查看，还需要帮您做别的吗？"), "refund_request", "退款退货", 0.95, False
            return (f"正在等您确认：订单 {p['order_no']}｜{p['title']}｜退款 ¥{p['amount']:.2f}。\n"
                    "回复「确认」提交申请，回复「算了」取消～"), "refund_request", "退款退货", 0.9, False
        return None

    # ==================== 文本拼装 ====================
    @staticmethod
    def _kb_text(res: list[dict]) -> str:
        top = res[0]
        text = f"📖 {top['entry']['question']}\n{top['entry']['answer']}"
        if len(res) > 1 and res[1]["score"] >= top["score"] * 0.75:
            text += f"\n\n补充：{res[1]['entry']['answer']}"
        return text

    @staticmethod
    def _order_line(v: dict) -> str:
        return f"• {v['order_no']}｜{v['product']}×{v['quantity']}｜¥{v['paid']:.2f}｜{v['status_text']}"

    def _order_list_text(self, session: SessionState) -> str:
        orders = self.store.query_order(session.user_id).data or []
        if not orders:
            return "您名下暂时没有订单哦～"
        return "您名下最近的订单：\n" + "\n".join(self._order_line(v) for v in orders)

    @staticmethod
    def _format_order(v: dict) -> str:
        lines = [f"📦 订单号：{v['order_no']}", f"商品：{v['product']} ×{v['quantity']}",
                 f"金额：已付 ¥{v['paid']:.2f}", f"状态：{v['status_text']}", f"下单时间：{v['created_at']}"]
        lg = v.get("logistics")
        if lg:
            lines.append(f"🚚 物流：{lg['carrier']} {lg['tracking_no']}\n   最新：{lg['latest']}\n   预计：{lg['expected']}")
        else:
            lines.append("🚚 物流：尚未发货（仓库打包中，预计 48 小时内发出）")
        return "\n".join(lines)

    @staticmethod
    def _format_product(p: dict) -> str:
        policy = "支持 7 天无理由退货" if p.get("return_policy") == "seven_day" else "特殊商品：非质量问题不支持 7 天无理由退货"
        return (f"🔍 {p['name']}（{p['sku']}）\n💰 价格：¥{p['price']:.2f}｜促销：{p['promo']}\n"
                f"📦 库存：{p['stock']} 件｜评分：{p['rating']}\n✨ 亮点：{p['highlights']}\n"
                f"🛡 售后：{policy}｜质保：{p['warranty']}")

    # ==================== 收尾：情感前缀 / 转人工 / LLM 润色 ====================
    def _finish(self, session: SessionState, text: str, intent_code: str, intent_name: str, confidence: float,
                sent: SentimentResult, trace: list[dict], tool_calls: list[str], user_text: str = "",
                escalated: bool = False) -> ChatReply:
        draft = text
        if sent.label == "negative" and not escalated:
            draft = ("非常抱歉给您带来这么不好的体验，先向您真诚道歉。\n\n" if sent.intensity == "strong"
                     else "很抱歉给您带来不便，请别着急，我来帮您处理。\n\n") + draft
        if sent.label == "positive" and sent.score >= 0.5:
            draft += "\n\n感谢您的理解与支持～"

        # 强烈负面情绪 → 自动转人工（安抚优先）
        if sent.intensity == "strong" and not escalated:
            tr = self.store.transfer_human(session.user_id, reason="用户情绪强烈负面")
            tool_calls.append("transfer_human")
            trace.append({"step": "6. 情感策略：强烈负面 → 自动转人工", "detail": tr.data})
            session.escalated = True
            escalated = True
            draft += (f"\n\n👤 已为您优先转接人工客服：排队号 {tr.data['queue_no']}，"
                      f"预计等待 {tr.data['wait_minutes']} 分钟，请稍候。")

        mode = "offline"
        if self.use_llm:
            polished = self.llm.polish(draft)
            if polished and polished.strip():
                if polished.strip() != draft.strip():
                    mode = "deepseek"
                draft = polished.strip()
            trace.append({"step": "7. 大模型润色", "detail": f"DeepSeek：{'成功' if mode == 'deepseek' else '无变化/失败回退模板'}"})

        session.history.append({"role": "user", "content": user_text})
        session.history.append({"role": "assistant", "content": draft})
        return ChatReply(reply=draft, intent=intent_code, intent_name=intent_name, confidence=confidence,
                         sentiment=sent.label, escalated=escalated or session.escalated, mode=mode,
                         trace=trace, tool_calls=tool_calls)