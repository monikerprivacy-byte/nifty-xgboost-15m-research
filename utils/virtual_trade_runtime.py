from __future__ import annotations

from typing import Any, Dict, Optional


CONTRACT_REALITY_FIELD_NAMES = (
    "contract_bid_price",
    "contract_ask_price",
    "contract_bid_qty",
    "contract_ask_qty",
    "contract_tbq",
    "contract_tsq",
    "contract_spread_pct",
    "contract_depth_support_qty",
    "contract_depth_support_lots",
    "contract_iv",
    "contract_delta",
    "contract_theta",
    "contract_gamma",
    "contract_vega",
    "contract_rho",
    "contract_oi",
    "contract_volume",
    "contract_reality_grade",
    "contract_reality_tone",
    "contract_mark_mode",
    "contract_reality_note",
    "contract_buyer_cost_tone",
    "contract_buyer_cost_note",
    "contract_wide_spread",
    "contract_thin_depth",
)


def _to_float(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        return float(v)
    except Exception:
        return None


def _to_int(v: Any) -> Optional[int]:
    try:
        if v is None:
            return None
        return int(v)
    except Exception:
        return None


def build_virtual_cost_cfg(cfg: Optional[Dict[str, Any]]) -> Dict[str, float]:
    src = cfg if isinstance(cfg, dict) else {}
    return {
        "slippage_pct": max(0.0, float(src.get("virtual_slippage_pct", 0.15) or 0.15)),
        "spread_half_pct": max(0.0, float(src.get("virtual_spread_half_pct", 0.05) or 0.05)),
        "brokerage_per_order": max(0.0, float(src.get("virtual_brokerage_per_order", 20.0) or 20.0)),
        "exchange_txn_pct_nse_options": max(
            0.0,
            float(src.get("virtual_exchange_txn_pct_nse_options", 0.03553) or 0.03553),
        ),
        "exchange_txn_pct_bse_options": max(
            0.0,
            float(src.get("virtual_exchange_txn_pct_bse_options", 0.0325) or 0.0325),
        ),
        "sebi_turnover_pct": max(
            0.0,
            float(src.get("virtual_sebi_turnover_pct", 0.0001) or 0.0001),
        ),
        "gst_pct": max(0.0, float(src.get("virtual_gst_pct", 18.0) or 18.0)),
        "stamp_duty_buy_pct": max(
            0.0,
            float(src.get("virtual_stamp_duty_buy_pct", 0.003) or 0.003),
        ),
        "stt_sell_pct": max(0.0, float(src.get("virtual_stt_sell_pct", 0.1) or 0.1)),
        "depth_impact_per_turn_pct": max(
            0.0,
            float(src.get("virtual_depth_impact_per_turn_pct", 0.18) or 0.18),
        ),
        "depth_impact_cap_pct": max(
            0.0,
            float(src.get("virtual_depth_impact_cap_pct", 1.5) or 1.5),
        ),
        "model_version": "india_option_cost_v1",
    }


def copy_contract_reality_fields(target: Dict[str, Any], source: Any) -> None:
    if not isinstance(target, dict) or not isinstance(source, dict):
        return
    for key in CONTRACT_REALITY_FIELD_NAMES:
        if key in source and source.get(key) is not None:
            target[key] = source.get(key)


def virtual_fill_execution(
    quote_price: float,
    qty: int,
    side: str,
    *,
    context: Optional[Dict[str, Any]] = None,
    cost_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    side_u = str(side or "").strip().upper() or "BUY"
    quote = max(0.0, float(quote_price or 0.0))
    qty_i = max(0, int(qty or 0))
    ctx = context if isinstance(context, dict) else {}
    cfg = cost_cfg if isinstance(cost_cfg, dict) else build_virtual_cost_cfg({})
    slippage_pct = float(cfg["slippage_pct"])
    spread_half_pct = float(cfg["spread_half_pct"])
    depth_impact_per_turn_pct = float(cfg["depth_impact_per_turn_pct"])
    depth_impact_cap_pct = float(cfg["depth_impact_cap_pct"])
    bid = _to_float(ctx.get("contract_bid_price"))
    ask = _to_float(ctx.get("contract_ask_price"))
    bid_qty = _to_int(ctx.get("contract_bid_qty"))
    ask_qty = _to_int(ctx.get("contract_ask_qty"))
    lot_size = max(1, int(_to_int(ctx.get("lot_size")) or 1))
    used_bid_ask = bool(
        bid is not None and bid > 0.0 and ask is not None and ask > 0.0 and ask >= bid
    )
    touch_qty = None
    base_quote = float(quote)
    fill_mode = "LTP_PLUS_SPREAD"
    applied_spread_half_pct = float(spread_half_pct)
    if used_bid_ask:
        if side_u == "BUY":
            base_quote = float(ask)
            touch_qty = max(0, int(ask_qty or 0))
            fill_mode = "ASK_TOUCH"
        else:
            base_quote = float(bid)
            touch_qty = max(0, int(bid_qty or 0))
            fill_mode = "BID_TOUCH"
        applied_spread_half_pct = 0.0
    depth_walk_pct = 0.0
    if qty_i > 0 and touch_qty is not None and touch_qty > 0 and qty_i > touch_qty:
        extra_turns = max(0.0, (float(qty_i) / float(touch_qty)) - 1.0)
        depth_walk_pct = min(float(depth_impact_cap_pct), float(extra_turns) * float(depth_impact_per_turn_pct))
        fill_mode = f"{fill_mode}_DEPTH_WALK"
    elif qty_i > 0 and used_bid_ask and touch_qty is not None and touch_qty <= 0:
        depth_walk_pct = min(float(depth_impact_cap_pct), float(depth_impact_per_turn_pct))
        fill_mode = f"{fill_mode}_NO_TOUCH_QTY"
    extra_pct = float(slippage_pct) + float(applied_spread_half_pct) + float(depth_walk_pct)
    if side_u == "BUY":
        exec_price = float(base_quote) * (1.0 + (extra_pct / 100.0))
    else:
        exec_price = float(base_quote) * (1.0 - (extra_pct / 100.0))
    return {
        "side": side_u,
        "quote_price": round(float(quote), 6),
        "base_quote_price": round(float(base_quote), 6),
        "exec_price": round(float(exec_price), 6),
        "fill_mode": str(fill_mode),
        "used_bid_ask": bool(used_bid_ask),
        "touch_qty": int(max(0, touch_qty or 0)),
        "slippage_pct": round(float(slippage_pct), 6),
        "spread_half_pct_applied": round(float(applied_spread_half_pct), 6),
        "depth_walk_pct": round(float(depth_walk_pct), 6),
        "qty_to_touch_ratio": round((float(qty_i) / float(touch_qty)), 6) if touch_qty and touch_qty > 0 else None,
        "lot_size": int(lot_size),
    }


def virtual_fill_execution_sliced(
    quote_price: float,
    qty: int,
    side: str,
    *,
    context: Optional[Dict[str, Any]] = None,
    cost_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    qty_i = max(0, int(qty or 0))
    ctx = context if isinstance(context, dict) else {}
    cfg = cost_cfg if isinstance(cost_cfg, dict) else build_virtual_cost_cfg({})
    base_fill = virtual_fill_execution(
        float(quote_price),
        int(qty_i),
        side,
        context=ctx,
        cost_cfg=cfg,
    )
    if qty_i <= 0:
        out = dict(base_fill)
        out.update(
            {
                "sliced": False,
                "slice_count": 0,
                "order_count": 0,
                "slice_reasons": [],
                "slice_sizes": [],
                "slice_qty_limit": None,
                "freeze_slice_qty": None,
                "touch_slice_qty": None,
            }
        )
        return out

    lot_size = max(1, int(_to_int(ctx.get("lot_size")) or 1))
    quantity_freeze = _to_int(ctx.get("quantity_freeze"))
    freeze_slice_qty: Optional[int] = None
    if quantity_freeze is not None and quantity_freeze > 0:
        freeze_slice_qty = int(quantity_freeze)
        if lot_size > 1 and freeze_slice_qty >= lot_size:
            aligned_freeze = int((freeze_slice_qty // lot_size) * lot_size)
            if aligned_freeze > 0:
                freeze_slice_qty = int(aligned_freeze)

    touch_qty_raw = max(0, int(base_fill.get("touch_qty") or 0))
    touch_slice_qty: Optional[int] = None
    if touch_qty_raw > 0:
        touch_slice_qty = int(touch_qty_raw)
        if lot_size > 1 and touch_slice_qty >= lot_size:
            aligned_touch = int((touch_slice_qty // lot_size) * lot_size)
            if aligned_touch > 0:
                touch_slice_qty = int(aligned_touch)

    slice_qty_limit = int(qty_i)
    slice_reasons: list[str] = []
    if freeze_slice_qty is not None and qty_i > int(freeze_slice_qty):
        slice_qty_limit = min(int(slice_qty_limit), int(freeze_slice_qty))
        slice_reasons.append("FREEZE")
    if touch_slice_qty is not None and qty_i > int(touch_slice_qty):
        slice_qty_limit = min(int(slice_qty_limit), int(touch_slice_qty))
        slice_reasons.append("TOUCH_DEPTH")
    if slice_qty_limit <= 0:
        slice_qty_limit = max(1, lot_size)

    if slice_qty_limit >= qty_i:
        out = dict(base_fill)
        out.update(
            {
                "sliced": False,
                "slice_count": 1,
                "order_count": 1,
                "slice_reasons": list(slice_reasons),
                "slice_sizes": [int(qty_i)],
                "slice_qty_limit": int(slice_qty_limit),
                "freeze_slice_qty": int(freeze_slice_qty) if freeze_slice_qty is not None else None,
                "touch_slice_qty": int(touch_slice_qty) if touch_slice_qty is not None else None,
            }
        )
        return out

    remaining = int(qty_i)
    slice_sizes: list[int] = []
    slice_fills: list[Dict[str, Any]] = []
    while remaining > 0:
        slice_qty = min(int(remaining), int(slice_qty_limit))
        if lot_size > 1 and remaining > slice_qty_limit:
            aligned_qty = int((slice_qty // lot_size) * lot_size)
            if aligned_qty > 0:
                slice_qty = int(aligned_qty)
        if slice_qty <= 0:
            slice_qty = min(int(remaining), max(1, lot_size))
        slice_fill = virtual_fill_execution(
            float(quote_price),
            int(slice_qty),
            side,
            context=ctx,
            cost_cfg=cfg,
        )
        slice_sizes.append(int(slice_qty))
        slice_fills.append(slice_fill)
        remaining -= int(slice_qty)

    weighted_exec = sum(float(f.get("exec_price", quote_price) or quote_price) * float(q) for f, q in zip(slice_fills, slice_sizes)) / float(qty_i)
    weighted_depth = sum(float(f.get("depth_walk_pct", 0.0) or 0.0) * float(q) for f, q in zip(slice_fills, slice_sizes)) / float(qty_i)
    weighted_slippage = sum(float(f.get("slippage_pct", 0.0) or 0.0) * float(q) for f, q in zip(slice_fills, slice_sizes)) / float(qty_i)
    weighted_spread = sum(float(f.get("spread_half_pct_applied", 0.0) or 0.0) * float(q) for f, q in zip(slice_fills, slice_sizes)) / float(qty_i)
    fill_mode_seed = str(base_fill.get("fill_mode") or "")
    fill_mode = f"{fill_mode_seed}_SLICED" if fill_mode_seed else "SLICED"

    out = dict(base_fill)
    out.update(
        {
            "exec_price": round(float(weighted_exec), 6),
            "fill_mode": str(fill_mode),
            "depth_walk_pct": round(float(weighted_depth), 6),
            "slippage_pct": round(float(weighted_slippage), 6),
            "spread_half_pct_applied": round(float(weighted_spread), 6),
            "sliced": True,
            "slice_count": int(len(slice_sizes)),
            "order_count": int(len(slice_sizes)),
            "slice_reasons": list(slice_reasons),
            "slice_sizes": list(slice_sizes),
            "slice_qty_limit": int(slice_qty_limit),
            "freeze_slice_qty": int(freeze_slice_qty) if freeze_slice_qty is not None else None,
            "touch_slice_qty": int(touch_slice_qty) if touch_slice_qty is not None else None,
        }
    )
    return out


def virtual_exchange_bucket(exchange: Any) -> str:
    ex = str(exchange or "").strip().upper()
    if ex.startswith("BSE") or ex.startswith("BFO"):
        return "BSE"
    return "NSE"


def virtual_charge_breakdown(
    premium_price: float,
    qty: int,
    side: str,
    exchange: Any,
    *,
    cost_cfg: Optional[Dict[str, Any]] = None,
    order_count: int = 1,
) -> Dict[str, Any]:
    qty_i = max(0, int(qty or 0))
    premium = max(0.0, float(premium_price or 0.0))
    exchange_bucket = virtual_exchange_bucket(exchange)
    cfg = cost_cfg if isinstance(cost_cfg, dict) else build_virtual_cost_cfg({})
    turnover = float(premium * qty_i)
    exchange_txn_pct = float(
        cfg["exchange_txn_pct_bse_options"]
        if exchange_bucket == "BSE"
        else cfg["exchange_txn_pct_nse_options"]
    )
    side_u = str(side or "").strip().upper() or "BUY"
    order_count_i = max(1, int(order_count or 1)) if turnover > 0.0 and qty_i > 0 else 0
    brokerage = float(cfg["brokerage_per_order"]) * float(order_count_i) if turnover > 0.0 and qty_i > 0 else 0.0
    exchange_txn = float(turnover * (exchange_txn_pct / 100.0))
    sebi = float(turnover * (float(cfg["sebi_turnover_pct"]) / 100.0))
    gst_base = float(brokerage + exchange_txn + sebi)
    gst = float(gst_base * (float(cfg["gst_pct"]) / 100.0))
    stamp_duty = (
        float(turnover * (float(cfg["stamp_duty_buy_pct"]) / 100.0))
        if side_u == "BUY"
        else 0.0
    )
    stt = (
        float(turnover * (float(cfg["stt_sell_pct"]) / 100.0))
        if side_u == "SELL"
        else 0.0
    )
    total = float(brokerage + exchange_txn + sebi + gst + stamp_duty + stt)
    return {
        "model": str(cfg.get("model_version") or "india_option_cost_v1"),
        "exchange": exchange_bucket,
        "side": side_u,
        "qty": int(qty_i),
        "order_count": int(order_count_i),
        "brokerage_per_order": round(float(cfg["brokerage_per_order"]), 2),
        "premium_price": round(float(premium), 6),
        "turnover": round(float(turnover), 2),
        "brokerage": round(float(brokerage), 2),
        "exchange_txn_pct": round(float(exchange_txn_pct), 6),
        "exchange_txn": round(float(exchange_txn), 2),
        "sebi_turnover_pct": round(float(cfg["sebi_turnover_pct"]), 6),
        "sebi": round(float(sebi), 2),
        "gst_pct": round(float(cfg["gst_pct"]), 4),
        "gst_base": round(float(gst_base), 2),
        "gst": round(float(gst), 2),
        "stamp_duty_buy_pct": round(float(cfg["stamp_duty_buy_pct"]), 6),
        "stamp_duty": round(float(stamp_duty), 2),
        "stt_sell_pct": round(float(cfg["stt_sell_pct"]), 6),
        "stt": round(float(stt), 2),
        "total": round(float(total), 2),
    }


def virtual_scale_charge_breakdown(
    breakdown: Optional[Dict[str, Any]],
    ratio: float,
    qty: Optional[int] = None,
) -> Dict[str, Any]:
    if not isinstance(breakdown, dict) or not breakdown:
        return {}
    r = max(0.0, float(ratio or 0.0))
    out: Dict[str, Any] = {}
    numeric_scale_keys = {
        "turnover",
        "brokerage",
        "exchange_txn",
        "sebi",
        "gst_base",
        "gst",
        "stamp_duty",
        "stt",
        "total",
    }
    passthrough_keys = {
        "model",
        "exchange",
        "side",
        "premium_price",
        "order_count",
        "brokerage_per_order",
        "exchange_txn_pct",
        "sebi_turnover_pct",
        "gst_pct",
        "stamp_duty_buy_pct",
        "stt_sell_pct",
    }
    for key, value in breakdown.items():
        if key in passthrough_keys:
            out[key] = value
            continue
        if key == "qty":
            out[key] = int(max(0, qty if qty is not None else round(float(value or 0.0) * r)))
            continue
        if key in numeric_scale_keys and isinstance(value, (int, float)):
            out[key] = round(float(value) * r, 2)
            continue
        out[key] = value
    if "qty" not in out:
        out["qty"] = int(max(0, qty if qty is not None else 0))
    return out


def manual_virtual_reliability_grade(
    reliability: Any,
    *,
    review_only: bool = False,
    contract_truth_complete: bool = True,
    thin_contract_truth: bool = False,
) -> str:
    if bool(review_only):
        return "X"
    if not bool(contract_truth_complete):
        return "X"
    if bool(thin_contract_truth):
        return "D"
    rel = str(reliability or "").strip().upper()
    if rel in {"ENTRY LIVE", "LIVE EXACT"}:
        return "A"
    if rel == "LIVE MATCH":
        return "B"
    if rel == "LIVE HOLD":
        return "C"
    if rel == "STALE HOLD":
        return "D"
    return "X"
