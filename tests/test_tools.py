"""业务工具层测试：订单归属、物流、退款资格判定（核心规则）、退款单/工单/转人工。"""
from datetime import date

from app.tools import Store

TODAY = date(2026, 12, 27)


def make_store() -> Store:
    return Store()


# ---------------- 订单 / 物流 ----------------
def test_query_order_owner_only():
    s = make_store()
    assert s.query_order("U1001", "EC20261201001").ok
    # EC20261210006 属于 U1002，U1001 查不到
    res = s.query_order("U1001", "EC20261210006")
    assert not res.ok and res.error == "ORDER_NOT_FOUND"


def test_query_order_list():
    s = make_store()
    res = s.query_order("U1001")
    assert res.ok and len(res.data) == 5


def test_logistics_present_and_absent():
    s = make_store()
    ok = s.query_logistics("U1001", "EC20261201001")
    assert ok.ok and ok.data["carrier"] == "顺丰速运"
    none = s.query_logistics("U1001", "EC20261226003")  # 还没发货
    assert none.ok and none.data is None and "还没有物流信息" in none.message


# ---------------- 退款资格判定 ----------------
def check(order_no, reason="", is_exchange=False, user="U1001", today=TODAY):
    return make_store().check_refund(user, order_no, reason=reason, is_exchange=is_exchange, today=today).data


def test_refund_paid_order_can_cancel():
    d = check("EC20261226003")
    assert d["eligible"] and d["type"] == "cancel" and d["amount"] == 399.0


def test_refund_shipped_order_intercept():
    d = check("EC20261201001")
    assert d["eligible"] and d["type"] == "intercept"


def test_refund_delivered_within_7_days_no_reason():
    d = check("EC20261220005")  # 12-24 签收，3 天
    assert d["eligible"] and d["type"] == "no_reason" and d["amount"] == 79.8


def test_refund_delivered_over_7_days_rejected_without_quality():
    d = check("EC20261215002")  # 12-18 签收，9 天
    assert not d["eligible"]
    assert "超过 7 天" in d["message"]


def test_refund_delivered_over_7_days_ok_when_quality_issue():
    d = check("EC20261215002", reason="用了两次就不转了，有质量问题")
    assert d["eligible"] and d["type"] == "quality_return"


def test_refund_special_goods_excluded_from_no_reason():
    no_reason = check("EC20261120004")  # 加绒睡衣，签收 5 天
    assert not no_reason["eligible"]
    assert "特殊商品" in no_reason["message"]
    quality = check("EC20261120004", reason="开胶了，质量太差")
    assert quality["eligible"] and quality["type"] == "quality_return"


def test_refund_quality_window_15_days():
    assert not check("EC20261215002", reason="有质量问题", today=date(2027, 1, 3))["eligible"]  # 签收 16 天


def test_exchange_requires_quality_issue():
    assert check("EC20261220005", reason="杯身有裂纹，有质量问题", is_exchange=True)["type"] == "exchange"
    assert not check("EC20261215002", is_exchange=True)["eligible"]


def test_refund_unknown_order():
    res = make_store().check_refund("U1001", "EC000000000")
    assert not res.ok and res.error == "ORDER_NOT_FOUND"


# ---------------- 退款单 / 工单 / 转人工 ----------------
def test_create_refund_and_sequence():
    s = make_store()
    r1 = s.create_refund("U1001", "EC20261220005", "no_reason", "七天无理由退货", 79.8, "不想要了")
    r2 = s.create_refund("U1001", "EC20261226003", "cancel", "取消订单退款", 399.0)
    assert r1.ok and r1.data["refund_no"] == "RF20261227001"
    assert r2.data["refund_no"] == "RF20261227002"
    assert len(s.refunds) == 2
    assert s.find_order("U1001", "EC20261220005")["refund_status"] == "processing"


def test_create_ticket_and_transfer():
    s = make_store()
    t = s.create_ticket("U1001", "投诉", "投诉客服态度", "态度太差")
    assert t.ok and t.data["ticket_no"] == "TK20261227001" and t.data["status"] == "待处理"
    h = s.transfer_human("U1001")
    assert h.ok and h.data["queue_no"].startswith("A") and h.data["wait_minutes"] == "1-3"