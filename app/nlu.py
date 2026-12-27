"""NLU 意图识别：关键词规则打分 + 实体抽取（订单号 / 商品）。

设计取舍：不引入 BERT/向量模型，用「可解释的关键词打分 + 优先级」做第一层；
真实项目里可在同一接口后面换成语义模型或 LLM，Agent 的其他部分不用改。
"""
from __future__ import annotations

import re

from .schemas import IntentResult

# intent -> {name, handler, priority, keywords}
INTENT_CONFIGS: dict[str, dict] = {
    "human_agent": {
        "name": "转人工", "handler": "transfer", "priority": 10,
        "keywords": ["转人工", "人工客服", "人工服务", "真人", "活人", "找人工", "接人工"],
    },
    "complaint": {
        "name": "投诉反馈", "handler": "transfer", "priority": 9,
        "keywords": ["投诉", "差评", "举报", "维权", "12315", "态度差", "骗人", "骗子", "气死了", "太差了"],
    },
    "refund_request": {
        "name": "退款退货", "handler": "tool", "priority": 8,
        "keywords": ["退款", "退货", "退钱", "换货", "不想要了", "不要了", "取消订单", "拒收", "申请退", "售后"],
    },
    "order_query": {
        "name": "订单物流查询", "handler": "tool", "priority": 7,
        "keywords": ["查订单", "我的订单", "订单", "物流", "快递", "发货", "到哪", "什么时候到", "几天到",
                     "签收", "运单", "单号", "派送"],
    },
    "product_inquiry": {
        "name": "商品咨询", "handler": "rag", "priority": 5,
        "keywords": ["商品", "产品", "多少钱", "价格", "库存", "有货", "优惠", "活动", "推荐", "好用",
                     "怎么样", "哪个好", "保修", "质保", "参数", "续航"],
    },
    "greeting": {
        "name": "问候", "handler": "llm", "priority": 1,
        "keywords": ["你好", "您好", "hi", "hello", "在吗", "早上好", "晚上好", "下午好"],
    },
    "fallback": {"name": "其他", "handler": "rag", "priority": 0, "keywords": []},
}

ORDER_NO_RE = re.compile(r"(?:EC|ORDER)\d{6,}", re.IGNORECASE)

# 问规则（交给 RAG）还是办业务（走工具流程）
POLICY_CUES = ("谁出", "谁承担", "多久", "几天到账", "怎么操作", "怎么申请", "怎么办", "政策", "规则", "流程", "标准", "条件", "需要什么")
ACTION_CUES = ("我要", "想退", "想换", "帮我", "申请", "退了", "退掉", "不想要", "取消订单", "拒收", "查", "我的订单", "物流", "快递", "到哪", "发货", "什么时候到")


class NLU:
    def __init__(self) -> None:
        from .tools import Store  # 延迟导入，避免循环依赖

        self.products = Store().products

    # ---------- 实体抽取 ----------
    def extract_entities(self, text: str) -> dict:
        entities: dict = {}
        m = ORDER_NO_RE.search(text)
        if m:
            entities["order_no"] = m.group(0).upper()

        low = text.lower()
        matched_products = []
        for p in self.products:
            names = [p["name"], *p.get("aliases", [])]
            if any(n.lower() in low for n in names):
                matched_products.append({"sku": p["sku"], "name": p["name"]})
        if matched_products:
            entities["products"] = matched_products
            entities["product"] = matched_products[0]
        return entities

    # ---------- 意图打分 ----------
    def recognize(self, text: str) -> IntentResult:
        text = (text or "").strip()
        low = text.lower()
        scores: dict[str, float] = {}
        matched: dict[str, list[str]] = {}

        for code, cfg in INTENT_CONFIGS.items():
            hits = [kw for kw in cfg["keywords"] if kw.lower() in low]
            if hits:
                scores[code] = float(len(hits))
                matched[code] = hits

        entities = self.extract_entities(text)
        # 命中商品名/别名 → 更可能是商品咨询
        if "product" in entities:
            scores["product_inquiry"] = scores.get("product_inquiry", 0) + 1.0

        if not scores:
            return IntentResult("fallback", "其他", 0.30, "rag", entities, [])

        best = max(scores, key=lambda c: (scores[c], INTENT_CONFIGS[c]["priority"]))

        # 政策咨询 vs 办理业务：像「退货运费谁出」「退款多久到账」是在问规则，交给 RAG 而不是走退款流程
        if best in ("refund_request", "order_query") and "order_no" not in entities:
            is_policy = any(c in text for c in POLICY_CUES)
            is_action = any(c in text for c in ACTION_CUES)
            if is_policy and not is_action:
                return IntentResult("fallback", "政策咨询", 0.45, "rag", entities, [c for c in POLICY_CUES if c in text])

        cfg = INTENT_CONFIGS[best]
        conf = min(0.95, 0.52 + 0.1 * scores[best])
        return IntentResult(best, cfg["name"], round(conf, 2), cfg["handler"], entities, matched.get(best, []))