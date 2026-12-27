"""业务工具层：订单、物流、商品、退款资格判定、退款单、工单、转人工。

所有"能不能退"的规则都写在这里（确定性代码），不交给大模型猜。
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from .schemas import ToolResult

DATA_PATH = Path(__file__).parent / "data" / "orders.json"

# 质量问题的说法（命中这些词按"质量问题"处理）
QUALITY_WORDS = ["质量", "坏", "破损", "碎", "漏", "瑕疵", "不能用", "无法开机", "没声音", "不工作",
                 "故障", "少发", "漏发", "错发", "过期", "有味道", "掉色", "开胶", "划痕", "裂", "漏液"]
NO_REASON_DAYS = 7
QUALITY_DAYS = 15


def _parse_date(s: str | None) -> date | None:
    return date.fromisoformat(s) if s else None


class Store:
    """内存数据仓库：初始数据来自 data/orders.json，运行期产生的退款单/工单只保存在内存里。"""

    def __init__(self, data_path: str | Path | None = None) -> None:
        data = json.loads(Path(data_path or DATA_PATH).read_text(encoding="utf-8"))
        self.today = date.fromisoformat(data["today"])
        self.customers: dict = data["customers"]
        self.orders: list[dict] = data["orders"]
        self.products: list[dict] = data["products"]
        self.refunds: list[dict] = []
        self.tickets: list[dict] = []
        self._seq = 0

    # ---------- 内部工具 ----------
    def _next_no(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}{self.today.strftime('%Y%m%d')}{self._seq:03d}"

    def product_of(self, order: dict) -> dict:
        return next((p for p in self.products if p["sku"] == order["sku"]), {})

    def find_product_by_sku(self, sku: str) -> dict | None:
        return next((p for p in self.products if p["sku"] == sku), None)

    # ---------- 订单 / 物流 ----------
    def orders_of(self, user_id: str) -> list[dict]:
        return [o for o in self.orders if o["user_id"] == user_id]

    def find_order(self, user_id: str, order_no: str) -> dict | None:
        order_no = (order_no or "").upper()
        for o in self.orders:
            if o["order_no"].upper() == order_no and o["user_id"] == user_id:
                return o
        return None

    def query_order(self, user_id: str, order_no: str | None = None) -> ToolResult:
        if order_no:
            order = self.find_order(user_id, order_no)
            if not order:
                return ToolResult("query_order", False, error="ORDER_NOT_FOUND",
                                  message="没有查到该订单，请核对订单号是否为本人账号下的订单")
            return ToolResult("query_order", True, data=self._order_view(order))
        orders = self.orders_of(user_id)
        return ToolResult("query_order", True, data=[self._order_view(o) for o in orders])

    def _order_view(self, order: dict) -> dict:
        return {
            "order_no": order["order_no"], "product": order["product"], "quantity": order["quantity"],
            "paid": order["paid"], "status": order["status"], "status_text": STATUS_TEXT.get(order["status"], order["status"]),
            "created_at": order["created_at"], "delivered_at": order.get("delivered_at"),
            "logistics": order.get("logistics"), "address": order.get("address"),
        }

    def query_logistics(self, user_id: str, order_no: str) -> ToolResult:
        order = self.find_order(user_id, order_no)
        if not order:
            return ToolResult("query_logistics", False, error="ORDER_NOT_FOUND", message="没有查到该订单")
        if not order.get("logistics"):
            return ToolResult("query_logistics", True, data=None,
                              message="该订单还没有物流信息，仓库正在打包，预计 48 小时内发货")
        return ToolResult("query_logistics", True, data={"order_no": order["order_no"], **order["logistics"]})

    # ---------- 商品 ----------
    def search_products(self, query: str = "") -> list[dict]:
        q = (query or "").lower()
        hits = []
        for p in self.products:
            names = [p["name"], p["category"], *p.get("aliases", []), *p.get("highlights", "").split("、")]
            if not q or any(n and n.lower() in q or (q in n.lower() and len(q) >= 1) for n in names):
                hits.append(p)
        return hits

    # ---------- 退款资格判定（纯规则） ----------
    def check_refund(self, user_id: str, order_no: str | None, reason: str = "",
                     is_exchange: bool = False, today: date | None = None) -> ToolResult:
        """返回 data={eligible, type, title, amount, message}。"""
        if not order_no:
            return ToolResult("check_refund", False, error="ORDER_NO_REQUIRED", message="需要先确定是哪一笔订单")
        order = self.find_order(user_id, order_no)
        if not order:
            return ToolResult("check_refund", False, error="ORDER_NOT_FOUND", message="没有查到该订单")
        today = today or self.today
        product = self.product_of(order)
        quality = any(w in (reason or "") for w in QUALITY_WORDS)
        status = order["status"]

        def ok(rtype: str, title: str, amount: float, note: str = "") -> ToolResult:
            return ToolResult("check_refund", True, data={
                "eligible": True, "type": rtype, "title": title, "amount": round(amount, 2),
                "order_no": order["order_no"], "product": order["product"], "note": note})

        def no(msg: str) -> ToolResult:
            return ToolResult("check_refund", True, data={
                "eligible": False, "order_no": order["order_no"], "product": order["product"], "message": msg})

        if status == "cancelled":
            return no("该订单已取消，无需重复申请退款。")
        if status == "paid":
            if is_exchange:
                return no("订单还未发货，无法换货；可以先取消订单后重新下单。")
            return ok("cancel", "取消订单退款", order["paid"], "仓库尚未发货，取消后立即拦截出库")
        if status == "shipped":
            if is_exchange:
                return no("订单还在运输中，建议签收后在订单内申请换货。")
            return ok("intercept", "拦截/拒收退款", order["paid"], "已通知快递拦截，拦截成功后退款")
        # delivered
        delivered = _parse_date(order.get("delivered_at")) or _parse_date(order.get("shipped_at"))
        days = (today - delivered).days if delivered else 0
        excluded = product.get("return_policy") == "no_reason_excluded"
        if is_exchange:
            if quality and days <= QUALITY_DAYS:
                return ok("exchange", "质量问题换货", 0.0, f"签收 {days} 天，在 {QUALITY_DAYS} 天质量问题换货期内")
            return no(f"换货仅支持质量问题，请在签收 {QUALITY_DAYS} 天内提交质量凭证。")
        if quality and days <= QUALITY_DAYS:
            return ok("quality_return", "质量问题退换货", order["paid"], f"签收 {days} 天，在 {QUALITY_DAYS} 天质量问题期内，运费由平台承担")
        if excluded:
            return no(f"「{order['product']}」属于贴身衣物/个护类特殊商品，非质量问题不支持 7 天无理由退货；"
                      f"如有质量问题请上传照片凭证，可在签收 {QUALITY_DAYS} 天内申请。")
        if days <= NO_REASON_DAYS:
            return ok("no_reason", "七天无理由退货", order["paid"], f"签收 {days} 天，符合 7 天无理由退货，寄回运费由买家承担")
        return no(f"该订单已签收 {days} 天，超过 7 天无理由退货期限（质量问题可在签收 {QUALITY_DAYS} 天内申请）。")

    def create_refund(self, user_id: str, order_no: str, rtype: str, title: str,
                      amount: float, reason: str = "") -> ToolResult:
        order = self.find_order(user_id, order_no)
        if not order:
            return ToolResult("create_refund", False, error="ORDER_NOT_FOUND", message="没有查到该订单")
        refund = {
            "refund_no": self._next_no("RF"), "order_no": order_no, "product": order["product"],
            "type": rtype, "title": title, "amount": round(amount, 2), "reason": reason or "用户未填写",
            "status": "已受理", "created_at": self.today.isoformat(),
        }
        self.refunds.append(refund)
        order["refund_status"] = "processing"
        return ToolResult("create_refund", True, data=refund)

    # ---------- 工单 / 转人工 ----------
    def create_ticket(self, user_id: str, ticket_type: str, title: str, content: str) -> ToolResult:
        ticket = {"ticket_no": self._next_no("TK"), "type": ticket_type, "title": title,
                  "content": content, "status": "待处理", "created_at": self.today.isoformat()}
        self.tickets.append(ticket)
        return ToolResult("create_ticket", True, data=ticket)

    def transfer_human(self, user_id: str, reason: str = "") -> ToolResult:
        queue_no = f"A{len(self.tickets) + 1:03d}"
        return ToolResult("transfer_human", True, data={
            "queue_no": queue_no, "wait_minutes": "1-3", "service_hours": "9:00-22:00",
            "reason": reason or "用户要求人工服务"})


STATUS_TEXT = {
    "paid": "已支付，待发货",
    "shipped": "已发货，运输中",
    "delivered": "已签收",
    "cancelled": "已取消",
}