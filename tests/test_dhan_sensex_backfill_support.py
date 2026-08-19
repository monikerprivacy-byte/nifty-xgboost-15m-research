from __future__ import annotations

from datetime import date, datetime

from dhan_intraday_backfill import Contract, _contract_window, _rolling_expiry_flag, _select_contracts


def test_select_contracts_keeps_bse_fno_segment_for_sensex() -> None:
    rows = [
        {
            "UNDERLYING_SYMBOL": "SENSEX",
            "OPTION_TYPE": "CE",
            "EXPIRY_FLAG": "Q",
            "SM_EXPIRY_DATE": str(date(2099, 3, 25)),
            "SECURITY_ID": "1101138",
            "STRIKE_PRICE": "80000",
            "INSTRUMENT": "OPTIDX",
            "__exchange_segment__": "BSE_FNO",
        },
        {
            "UNDERLYING_SYMBOL": "SENSEX",
            "OPTION_TYPE": "PE",
            "EXPIRY_FLAG": "Q",
            "SM_EXPIRY_DATE": str(date(2099, 3, 25)),
            "SECURITY_ID": "1101258",
            "STRIKE_PRICE": "80000",
            "INSTRUMENT": "OPTIDX",
            "__exchange_segment__": "BSE_FNO",
        },
    ]
    out = _select_contracts(
        fno_rows=rows,
        symbols=["SENSEX"],
        spot_prices={"SENSEX": 80000.0},
        max_expiries_per_symbol=1,
        include_monthly_expiry=True,
        max_monthly_expiries_per_symbol=1,
        max_strikes_per_side=1,
        max_future_expiry_days=36500,
    )
    assert len(out) == 2
    assert {c.exchange_segment for c in out} == {"BSE_FNO"}


def test_quarterly_expiry_maps_to_month_rolling_flag() -> None:
    assert _rolling_expiry_flag("Q") == "MONTH"


def test_contract_window_expands_lookback_to_overlap_requested_recent_range() -> None:
    contract = Contract(
        symbol="RELIANCE",
        strike=1400.0,
        option_type="CE",
        expiry_date=date(2099, 3, 30),
        expiry_flag="M",
        security_id=123,
        instrument="OPTSTK",
        exchange_segment="NSE_FNO",
    )
    global_from_dt = datetime(2099, 3, 16, 9, 15)
    global_to_dt = datetime(2099, 3, 16, 15, 30)

    start_dt, end_dt = _contract_window(
        contract=contract,
        global_from_dt=global_from_dt,
        global_to_dt=global_to_dt,
        contract_history_lookback_days=10,
    )

    assert start_dt == global_from_dt
    assert end_dt == global_to_dt
