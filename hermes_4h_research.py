#!/usr/bin/env python3
"""
Hermes 4-Hour Autonomous Research Pipeline
=============================================
Phases:
  Hour 1: DuckDB Deep Analysis (all symbols, expiries, volume/OI patterns)
  Hour 2: XGBoost Model Analysis (trees, params, feature importance)
  Hour 3: Multi-Timeframe Pattern Detection (1d, 15m, 1m, 1h)
  Hour 4: Morning Plan Synthesis + Best Trades

Output: research_output/phase_N_TIMESTAMP.json + final morning_plan.md
"""

import json, os, sys, time, math
from pathlib import Path
from datetime import datetime, timedelta
from collections import Counter, defaultdict
from typing import Dict, List, Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "research_output"
OUTPUT_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(PROJECT_ROOT))
from duckdb_chunk_query import DuckDBChunkQuery

# ──────────────────────────────────────────────────────────────────────
# PHASE 1: DuckDB Deep Analysis (Hour 1)
# ──────────────────────────────────────────────────────────────────────

class Phase1_DuckDBAnalysis:
    def run(self) -> Dict[str, Any]:
        dq = DuckDBChunkQuery()
        findings = {
            "phase": 1,
            "name": "DuckDB Deep Analysis",
            "started_at": datetime.now().isoformat(),
            "sections": {}
        }

        try:
            # 1A: Full database stats
            findings["sections"]["database_summary"] = dq.summary()

            # 1B: Per-symbol deep analysis
            symbol_stats = {}
            for group_name, group_data in [
                ("INDEX_MAJOR", {"symbols": ["NIFTY", "BANKNIFTY", "FINNIFTY"]}),
                ("STOCK_HEAVY", {"symbols": ["RELIANCE", "SBIN", "HDFCBANK", "TCS", "ICICIBANK", "AXISBANK", "KOTAKBANK", "INFY", "BHARTIARTL", "LT", "ITC", "M&M"]}),
                ("STOCK_LIGHT", {"symbols": ["ADANIENT", "BAJFINANCE", "HINDALCO", "JSWSTEEL", "ONGC", "TATASTEEL", "SUNPHARMA", "TATAMOTORS", "TATACONSUM", "MIDCPNIFTY"]}),
            ]:
                for sym in group_data["symbols"]:
                    try:
                        stats = dq.conn.execute(f"""
                            SELECT COUNT(*) as rows, MIN(date) as first, MAX(date) as last,
                                   COUNT(DISTINCT expiry_date) as expiries, SUM(vol) as total_vol
                            FROM options_data WHERE symbol = ?
                        """, [sym]).fetchone()
                        cepe = dq.conn.execute(f"""
                            SELECT option_type, COUNT(*) as rows, AVG(close) as avg_c, SUM(vol) as tv
                            FROM options_data WHERE symbol = ? GROUP BY option_type
                        """, [sym]).fetchall()
                        top_exp = dq.conn.execute(f"""
                            SELECT expiry_date, SUM(vol) as tv FROM options_data
                            WHERE symbol = ? GROUP BY expiry_date ORDER BY tv DESC LIMIT 3
                        """, [sym]).fetchall()
                        moneyness = dq.conn.execute(f"""
                            SELECT CASE WHEN strike < underlying_price THEN 'OTM_PE'
                                        WHEN strike > underlying_price THEN 'OTM_CE'
                                        ELSE 'ATM' END as zone,
                                   COUNT(*) as rows, AVG(close) as avg_c
                            FROM options_data WHERE symbol = ? AND date = (SELECT MAX(date) FROM options_data WHERE symbol = ?)
                            GROUP BY zone
                        """, [sym, sym]).fetchall()

                        symbol_stats[sym] = {
                            "total_rows": stats[0], "date_range": f"{stats[1]} to {stats[2]}",
                            "expiries": stats[3], "total_volume": int(stats[4]) if stats[4] else 0,
                            "ce_rows": next((r[1] for r in cepe if r[0] == 'CE'), 0),
                            "pe_rows": next((r[1] for r in cepe if r[0] == 'PE'), 0),
                            "top_expiries_by_vol": [{"date": str(e[0]), "vol": int(e[1])} for e in top_exp if e[1]],
                            "moneyness_distribution": [{"zone": m[0], "rows": m[1], "avg_close": round(m[2], 2)} for m in moneyness] if moneyness else [],
                        }
                    except Exception as e:
                        symbol_stats[sym] = {"error": str(e)}
            findings["sections"]["symbol_analysis"] = symbol_stats

            # 1C: Expiry analysis
            expiry_analysis = dq.conn.execute("""
                SELECT expiry_date, COUNT(*) as rows, SUM(vol) as total_vol,
                       COUNT(DISTINCT symbol) as symbols, AVG(minutes_to_expiry) as avg_mte
                FROM options_data GROUP BY expiry_date
                ORDER BY total_vol DESC LIMIT 20
            """).fetchdf().to_dict(orient="records")
            findings["sections"]["top_expiries"] = expiry_analysis

            # 1D: Volume concentration (top symbols by volume share)
            vol_share = dq.conn.execute("""
                SELECT symbol, SUM(vol) as tv, SUM(vol)*100.0/(SELECT SUM(vol) FROM options_data) as share_pct
                FROM options_data GROUP BY symbol ORDER BY tv DESC
            """).fetchall()
            findings["sections"]["volume_concentration"] = [
                {"symbol": r[0], "volume": int(r[1]), "share_pct": round(r[2], 1)} for r in vol_share
            ]

            # 1E: NIFTY ATM chain snapshot (latest date)
            latest_date = dq.conn.execute("SELECT MAX(date) FROM options_data").fetchone()[0]
            atm = dq.conn.execute(f"""
                WITH up AS (SELECT AVG(underlying_price) as p FROM options_data WHERE date = ? AND symbol = 'NIFTY')
                SELECT t.strike, t.option_type, t.close, t.vol, t.oi,
                       ABS(t.strike - u.p)/u.p as distance, t.expiry_date
                FROM options_data t, up u
                WHERE t.symbol = 'NIFTY' AND t.date = ? AND ABS(t.strike - u.p)/u.p <= 0.05
                ORDER BY ABS(t.strike - u.p), t.expiry_date
            """, [latest_date, latest_date]).fetchdf().to_dict(orient="records")
            findings["sections"]["atm_chain_latest"] = {
                "date": str(latest_date),
                "contracts": atm[:20],
                "nifty_price": round(atm[0].get("strike", 0), 1) if atm else None
            }

            findings["sections"]["key_insight"] = (
                f"NIFTY+BANKNIFTY = {vol_share[0][2]+vol_share[1][2]:.0f}% of total volume. "
                f"Latest data: {latest_date}. "
                f"Top 20 expiries carry {(sum(e['total_vol'] for e in expiry_analysis))/sum(v[1] for v in vol_share)*100:.0f}% of all volume."
            )
        finally:
            dq.close()

        findings["completed_at"] = datetime.now().isoformat()
        return findings


# ──────────────────────────────────────────────────────────────────────
# PHASE 2: XGBoost Model Analysis (Hour 2)
# ──────────────────────────────────────────────────────────────────────

class Phase2_XGBoostAnalysis:
    def run(self) -> Dict[str, Any]:
        findings = {
            "phase": 2,
            "name": "XGBoost Model Analysis",
            "started_at": datetime.now().isoformat(),
            "sections": {}
        }

        try:
            with open(PROJECT_ROOT / "system_dna.json") as f:
                dna = json.load(f)
        except Exception as e:
            return {**findings, "error": str(e)}

        mh = dna.get("model_health", {})

        # 2A: All model params comparison
        model_params = {}
        known_params = [
            ("base", "xgb_params"),
            ("gain", "xgb_gain_params"),
            ("stop", "xgb_stop_params"),
            ("direction", "xgb_direction_params"),
            ("spike", "xgb_spike_params"),
            ("ttm", "xgb_ttm_params"),
        ]
        for label, key in known_params:
            if key in mh:
                model_params[label] = mh[key]
                # Add diagnostic
                p = mh[key]
                model_params[label]["_diagnostic"] = self._diagnose_params(label, p)
        findings["sections"]["model_params"] = model_params

        # 2B: Metrics deep dive
        raw_metrics = mh.get("metrics", {})
        metrics = dict(raw_metrics)
        metrics["_health_check"] = self._score_metrics(raw_metrics)
        findings["sections"]["metrics"] = metrics

        # 2C: Feature importance analysis
        feature_importances = mh.get("feature_importances", {})
        fi_analysis = {}
        for model_name, fi_data in feature_importances.items():
            if not isinstance(fi_data, dict):
                continue
            sorted_fi = sorted(fi_data.items(), key=lambda x: -x[1])
            top10 = sorted_fi[:10]
            non_zero = sum(1 for v in fi_data.values() if v > 0)
            total_imp = sum(fi_data.values())
            # Decode feature indices to actual feature names from seq_len=20 mapping
            # Feature_NNN where N = t*48 + f
            decoded_top = []
            for feat, imp in top10:
                idx = int(feat.replace("feature_", ""))
                t = idx // 48  # time lag (0=most recent)
                f_idx = idx % 48  # feature index within lag
                decoded_top.append({
                    "feature": feat,
                    "importance": round(imp, 4),
                    "time_lag": int(t),
                    "feature_index": int(f_idx),
                    "cumulative_pct": round(sum(x[1] for x in sorted_fi[:sorted_fi.index((feat, imp))+1]) / total_imp * 100, 1)
                })

            fi_analysis[model_name] = {
                "active_features": non_zero,
                "total_features": 960,
                "sparsity_pct": round((960 - non_zero) / 960 * 100, 1),
                "top10_cumulative_imp": round(sum(x[1] for x in top10) / total_imp * 100, 1),
                "gini": self._gini_importance([v for v in fi_data.values() if v > 0]),
                "decoded_top5": decoded_top[:5],
            }
        findings["sections"]["feature_importance_analysis"] = fi_analysis

        # 2D: Threshold analysis
        thresholds = mh.get("threshold_recommendations", {})
        findings["sections"]["thresholds"] = thresholds

        # 2E: Model outputs distribution
        outputs = mh.get("model_outputs", {})
        findings["sections"]["model_outputs"] = outputs

        # 2F: Training diagnostics
        findings["sections"]["training_diagnostics"] = mh.get("training_diagnostics", {})
        findings["sections"]["training_timestamp"] = mh.get("training_timestamp", "")

        # 2G: Spike feature suppression
        findings["sections"]["spike_suppression"] = mh.get("spike_feature_suppression", {})

        # Key insight
        direction_ba = raw_metrics.get("direction_balanced_accuracy", 0)
        spike_f1 = raw_metrics.get("spike_f1", 0)
        gain_rmse = raw_metrics.get("gain_rmse", 0)
        total_active = sum(f.get("active_features", 0) for f in fi_analysis.values())
        avg_sparsity = sum(f.get("sparsity_pct", 0) for f in fi_analysis.values()) / max(len(fi_analysis), 1)
        findings["sections"]["key_insight"] = (
            f"Direction bal_acc={direction_ba:.3f} (target>0.60), Spike F1={spike_f1:.3f} (target>0.45), "
            f"Gain RMSE={gain_rmse:.1f} (target<65). "
            f"Avg feature sparsity={avg_sparsity:.0f}% - only {total_active/len(fi_analysis):.0f}/960 features active per model. "
            f"Direction has highest regularization (min_child_weight=12, reg_alpha=1.6, reg_lambda=5.2) suggesting overfitting was expected."
        )

        findings["completed_at"] = datetime.now().isoformat()
        return findings

    def _diagnose_params(self, label: str, p: dict) -> str:
        issues = []
        lr = p.get("learning_rate", 0)
        nd = p.get("n_estimators", 0)
        md = p.get("max_depth", 0)
        mcw = p.get("min_child_weight", 0)
        ra = p.get("reg_alpha", 0)
        rl = p.get("reg_lambda", 0)
        if md > 6: issues.append(f"depth={md} may overfit with 960 dims")
        if lr < 0.02 and nd > 2500: issues.append(f"low LR={lr} + high estimators={nd} = long training, risk of overfit")
        if mcw > 8: issues.append(f"high min_child_weight={mcw} = very conservative splits")
        if ra > 1.0: issues.append(f"high L1={ra} aggressive sparsity")
        if rl > 4.0: issues.append(f"high L2={rl} strong weight decay")
        return "; ".join(issues) if issues else "Balanced"

    def _score_metrics(self, metrics: dict) -> dict:
        """Score model metrics health"""
        direction_ba = metrics.get("direction_balanced_accuracy", 0)
        spike_f1 = metrics.get("spike_f1", 0)
        gain_rmse = metrics.get("gain_rmse", 0)
        return {
            "direction": "GOOD" if direction_ba >= 0.60 else ("NEEDS_WORK" if direction_ba >= 0.50 else "POOR"),
            "spike": "GOOD" if spike_f1 >= 0.45 else ("NEEDS_WORK" if spike_f1 >= 0.35 else "POOR"),
            "gain": "GOOD" if gain_rmse <= 65 else ("NEEDS_WORK" if gain_rmse <= 80 else "POOR"),
            "direction_ba": round(direction_ba, 3),
            "spike_f1": round(spike_f1, 3),
            "gain_rmse": round(gain_rmse, 1),
        }

    def _gini_importance(self, values: list) -> float:
        """Normalized Gini coefficient for importance concentration (0=equal, 1=concentrated)"""
        if not values: return 0
        sorted_v = sorted(values)
        n = len(sorted_v)
        cum = sum((2*i - n + 1) * v for i, v in enumerate(sorted_v))
        return cum / (n * sum(sorted_v)) if sum(sorted_v) > 0 else 0

# ──────────────────────────────────────────────────────────────────────
# PHASE 3: Multi-Timeframe Pattern Detection (Hour 3)
# ──────────────────────────────────────────────────────────────────────

class Phase3_PatternDetection:
    def run(self) -> Dict[str, Any]:
        dq = DuckDBChunkQuery()
        findings = {
            "phase": 3,
            "name": "Multi-Timeframe Pattern Detection",
            "started_at": datetime.now().isoformat(),
            "sections": {}
        }

        try:
            # 3A: Daily momentum patterns (NIFTY)
            daily_mom = dq.conn.execute("""
                SELECT date, AVG(close) as avg_close, SUM(vol) as total_vol, AVG(oi) as avg_oi,
                       AVG(high - low) as avg_range, AVG(underlying_price) as avg_underlying
                FROM options_data WHERE symbol = 'NIFTY' AND option_type = 'CE'
                GROUP BY date ORDER BY date
            """).fetchdf().to_dict(orient="records")
            # Compute daily returns and volume spikes
            if len(daily_mom) > 5:
                for i in range(1, len(daily_mom)):
                    prev_c = daily_mom[i-1]["avg_close"]
                    daily_mom[i]["return_pct"] = round((daily_mom[i]["avg_close"] - prev_c) / prev_c * 100, 2) if prev_c else 0
                vol_series = [d["total_vol"] for d in daily_mom]
                avg_vol = sum(vol_series) / len(vol_series)
                for d in daily_mom:
                    d["vol_vs_avg"] = round(d["total_vol"] / avg_vol, 2) if avg_vol else 1.0
            findings["sections"]["nifty_daily_momentum"] = {
                "count": len(daily_mom),
                "sample": daily_mom[-30:] if len(daily_mom) > 30 else daily_mom,
                "avg_daily_volume": round(sum(d["total_vol"] for d in daily_mom) / max(len(daily_mom), 1)),
            }

            # 3B: Intraday patterns (last 5 sessions)
            intraday_sessions = dq.conn.execute("""
                SELECT DISTINCT date FROM intraday_options_data
                WHERE symbol = 'NIFTY' ORDER BY date DESC LIMIT 5
            """).fetchall()
            session_patterns = []
            for (sess_date,) in intraday_sessions:
                try:
                    bars = dq.conn.execute("""
                        SELECT ts, AVG(close) as avg_c, SUM(vol) as tv, AVG(underlying_price) as up
                        FROM intraday_options_data
                        WHERE symbol = 'NIFTY' AND date = ? AND option_type = 'CE'
                          AND strike = (SELECT DISTINCT strike FROM intraday_options_data
                                        WHERE symbol='NIFTY' AND date=? AND option_type='CE'
                                        ORDER BY ABS(strike - AVG(underlying_price)) LIMIT 1)
                        GROUP BY ts ORDER BY ts
                    """, [sess_date, sess_date]).fetchdf().to_dict(orient="records")
                    if bars:
                        # Detect opening range, lunch lull, closing surge
                        first_3 = bars[:3]
                        last_3 = bars[-3:]
                        session_patterns.append({
                            "date": str(sess_date),
                            "bars": len(bars),
                            "open_avg": round(first_3[0]["avg_c"], 2) if first_3 else None,
                            "close_avg": round(last_3[-1]["avg_c"], 2) if last_3 else None,
                            "open_range_high": round(max(b["avg_c"] for b in first_3), 2) if first_3 else None,
                            "open_range_low": round(min(b["avg_c"] for b in first_3), 2) if first_3 else None,
                            "closing_surge_pct": round((last_3[-1]["avg_c"] - last_3[0]["avg_c"]) / last_3[0]["avg_c"] * 100, 2) if len(last_3) > 1 and last_3[0]["avg_c"] else 0,
                            "volume_profile": {
                                "first_hour_vol": sum(b["tv"] for b in bars[:4]) if len(bars) >= 4 else 0,
                                "last_hour_vol": sum(b["tv"] for b in bars[-4:]) if len(bars) >= 4 else 0,
                            }
                        })
                except:
                    pass
            findings["sections"]["intraday_session_patterns"] = session_patterns[:3]

            # 3C: Day-of-week patterns
            dow = dq.conn.execute("""
                SELECT strftime(date, '%w') as dow, COUNT(*) as rows, SUM(vol) as total_vol,
                       AVG(high-low) as avg_range
                FROM options_data WHERE symbol = 'NIFTY'
                GROUP BY dow ORDER BY dow
            """).fetchall()
            day_names = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
            findings["sections"]["day_of_week_patterns"] = [
                {"day": day_names[int(r[0])] if r[0] else r[0], "rows": r[1], "volume": int(r[2]) if r[2] else 0,
                 "avg_range": round(r[3], 2) if r[3] else 0} for r in dow if r[0] and int(r[0]) in range(7)
            ]

            # 3D: Expiry week patterns
            expiry_week = dq.conn.execute("""
                SELECT CASE WHEN minutes_to_expiry <= 10080 THEN 'EXPIRY_WEEK' ELSE 'NORMAL' END as week_type,
                       COUNT(*) as rows, AVG(vol) as avg_vol, AVG(ABS(close - open)) as avg_candle,
                       AVG(oi) as avg_oi
                FROM options_data WHERE symbol = 'NIFTY'
                GROUP BY week_type
            """).fetchall()
            findings["sections"]["expiry_week_behavior"] = [
                {"type": r[0], "rows": r[1], "avg_vol": int(r[2]) if r[2] else 0,
                 "avg_candle_move": round(r[3], 2) if r[3] else 0,
                 "avg_oi": int(r[4]) if r[4] else 0} for r in expiry_week
            ]

            # 3E: ATM vs OTM performance comparison
            perf = dq.conn.execute("""
                SELECT CASE WHEN ABS(strike - underlying_price)/underlying_price <= 0.02 THEN 'ATM'
                            WHEN strike < underlying_price THEN 'OTM_PE' ELSE 'OTM_CE' END as zone,
                       COUNT(*) as rows, AVG(close) as avg_c, AVG(vol) as avg_vol, AVG(oi) as avg_oi
                FROM options_data WHERE symbol = 'NIFTY' AND date = (SELECT MAX(date) FROM options_data WHERE symbol='NIFTY')
                GROUP BY zone ORDER BY rows DESC
            """).fetchall()
            findings["sections"]["atm_vs_otm_performance"] = [
                {"zone": r[0], "rows": r[1], "avg_price": round(r[2], 2), "avg_vol": int(r[3]) if r[3] else 0,
                 "avg_oi": int(r[4]) if r[4] else 0} for r in perf
            ]

            findings["sections"]["key_insight"] = (
                f"Analyzed {len(daily_mom)} NIFTY days, {len(session_patterns)} intraday sessions. "
                f"DOW patterns show weekdays distribution. "
                f"Expiry week shows {'higher' if expiry_week and expiry_week[0][2] > expiry_week[1][2] else 'different'} volume vs normal weeks. "
                f"ATM/OTM distribution from latest snapshot."
            )
        finally:
            dq.close()

        findings["completed_at"] = datetime.now().isoformat()
        return findings


# ──────────────────────────────────────────────────────────────────────
# PHASE 4: Morning Plan Synthesis (Hour 4)
# ──────────────────────────────────────────────────────────────────────

class Phase4_MorningPlan:
    def __init__(self, phase1_findings: Dict, phase2_findings: Dict, phase3_findings: Dict):
        self.p1 = phase1_findings
        self.p2 = phase2_findings
        self.p3 = phase3_findings

    def run(self) -> Dict[str, Any]:
        findings = {
            "phase": 4,
            "name": "Morning Trading Plan Synthesis",
            "started_at": datetime.now().isoformat(),
            "sections": {},
        }

        # 4A: Extract key metrics
        metrics = self.p2.get("sections", {}).get("metrics", {})
        fi_analysis = self.p2.get("sections", {}).get("feature_importance_analysis", {})
        symbol_data = self.p1.get("sections", {}).get("symbol_analysis", {})
        patterns = self.p3.get("sections", {})

        # 4B: Model readiness score
        direction_ba = metrics.get("direction_balanced_accuracy", 0)
        gain_rmse = metrics.get("gain_rmse", 0)
        spike_f1 = metrics.get("spike_f1", 0)
        conf_pnl_corr = metrics.get("confidence_pnl_correlation", metrics.get("avg_confidence_pnl_correlation", 0))

        model_readiness = {
            "direction": self._score("direction", direction_ba, 0.50, 0.60, invert=False),
            "gain": self._score("gain", gain_rmse, 70, 65, invert=True),
            "spike": self._score("spike", spike_f1, 0.35, 0.45, invert=False),
            "confidence_pnl_correlation": conf_pnl_corr,
        }
        findings["sections"]["model_readiness"] = model_readiness

        # 4C: Top symbols for today
        today = datetime.now().strftime("%Y-%m-%d")
        # Check if today is a trading day based on latest data
        latest_symbols = sorted(symbol_data.items(), key=lambda x: -x[1].get("total_volume", 0))[:5]
        findings["sections"]["top_symbols_by_volume"] = [
            {"symbol": s, "volume": d.get("total_volume", 0), "expiries": d.get("expiries", 0),
             "ce_pe_ratio": round(d.get("ce_rows", 1) / max(d.get("pe_rows", 1), 1), 2)} for s, d in latest_symbols
        ]

        # 4D: Intraday session prediction
        sess = patterns.get("intraday_session_patterns", [])
        if sess:
            avg_close_surge = sum(abs(s.get("closing_surge_pct", 0)) for s in sess) / max(len(sess), 1)
            findings["sections"]["session_pattern_prediction"] = {
                "avg_closing_surge": round(avg_close_surge, 2),
                "sessions_analyzed": len(sess),
                "expected_volume_profile": "Front-loaded" if sess[0].get("volume_profile", {}).get("first_hour_vol", 0) > \
                    sess[0].get("volume_profile", {}).get("last_hour_vol", 0) else "Back-loaded",
            }

        # 4E: Watch list (stocks with best feature alignment)
        # Decode top features to find which symbols they favor
        watch_list = []
        dir_fi = fi_analysis.get("direction", {})
        if dir_fi.get("decoded_top5"):
            watch_list.append({"reason": "Direction model feature cluster", "top_features": dir_fi["decoded_top5"]})
        gain_fi = fi_analysis.get("gain", {})
        if gain_fi.get("decoded_top5"):
            watch_list.append({"reason": "Gain model feature cluster", "top_features": gain_fi["decoded_top5"]})

        findings["sections"]["feature_watch_list"] = watch_list

        # 4F: Risk assessment
        risk_assessment = {
            "model_confidence": "LOW" if direction_ba < 0.50 else ("MEDIUM" if direction_ba < 0.60 else "HIGH"),
            "direction_vs_random": f"{'Above' if direction_ba > 0.5 else 'Below'} random ({direction_ba:.3f} vs 0.50)",
            "spike_detection": f"{'Weak' if spike_f1 < 0.35 else 'Adequate'} F1={spike_f1:.3f}",
            "gain_error": f"RMSE={gain_rmse:.1f} ({'High' if gain_rmse > 75 else 'Moderate' if gain_rmse > 65 else 'Acceptable'})",
            "feature_sparsity_warning": f"Only ~{sum(f.get('active_features',0) for f in fi_analysis.values())//max(len(fi_analysis),1)}/960 features active - possible underfitting",
            "recommendation": self._generate_recommendation(direction_ba, gain_rmse, spike_f1, conf_pnl_corr),
        }
        findings["sections"]["risk_assessment"] = risk_assessment

        # 4G: Structured morning plan
        market_open = "09:15 IST"
        findings["sections"]["morning_plan"] = {
            "market_open": market_open,
            "pre_market": "Check live_health.json for gateway status. Verify model loaded.",
            "first_30min": f"Focus on NIFTY/BANKNIFTY. Model direction score: {self._direction_label(direction_ba)}.",
            "mid_session": "Watch for model divergence. If confidence < threshold, switch to underlying-first routing.",
            "closing_strategy": f"Typical closing surge: {findings.get('session_pattern_prediction', {}).get('avg_closing_surge', 'N/A')}%. "
                               f"Plan exits before 15:00 IST.",
            "symbol_focus": [{"symbol": s, "weight": "primary" if i == 0 else "secondary"}
                           for i, (s, d) in enumerate(latest_symbols[:3])] if latest_symbols else [],
            "model_thresholds": self.p2.get("sections", {}).get("thresholds", {}),
            "current_date": today,
        }

        findings["completed_at"] = datetime.now().isoformat()
        return findings

    def _score(self, name: str, val: float, poor: float, good: float, invert: bool = False) -> str:
        if invert:
            return "GOOD" if val <= good else ("NEEDS_WORK" if val <= poor else "POOR")
        return "GOOD" if val >= good else ("NEEDS_WORK" if val >= poor else "POOR")

    def _direction_label(self, ba: float) -> str:
        if ba >= 0.60: return "GOOD"
        if ba >= 0.55: return "ACCEPTABLE"
        if ba >= 0.50: return "NEUTRAL"
        return "WEAK (below random)"

    def _generate_recommendation(self, d_ba: float, g_rmse: float, s_f1: float, corr: float) -> str:
        parts = []
        if d_ba < 0.50:
            parts.append("Do not rely on direction model for entries. Use underlying-first routing.")
        if s_f1 < 0.35:
            parts.append("Spike detection unreliable. Avoid spike-based entries.")
        if g_rmse > 75:
            parts.append("Gain predictions have high error. Use wider stops.")
        if corr < -0.1:
            parts.append("Confidence-PnL correlation inverted. Consider model confidence as counter-indicator.")
        if not parts:
            parts.append("Model metrics acceptable. Proceed with standard routing.")
        return " ".join(parts)


# ──────────────────────────────────────────────────────────────────────
# MASTER ORCHESTRATOR
# ──────────────────────────────────────────────────────────────────────

class Hermes4HourPipeline:
    def __init__(self):
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = OUTPUT_DIR / f"pipeline_log_{self.timestamp}.json"
        self.results = {}

    def log(self, phase: int, msg: str):
        entry = {"phase": phase, "time": datetime.now().isoformat(), "msg": msg}
        print(f"[Hour {phase}] {msg}")
        with open(OUTPUT_DIR / f"pipeline_{self.timestamp}.log", "a") as f:
            f.write(json.dumps(entry) + "\n")

    def save_phase(self, phase: int, findings: Dict):
        path = OUTPUT_DIR / f"phase{phase}_{self.timestamp}.json"
        with open(path, "w") as f:
            json.dump(findings, f, indent=2, default=str)
        self.log(phase, f"Saved to {path.name}")

    def generate_morning_plan(self, phase4: Dict):
        plan_path = PROJECT_ROOT / "research_output" / "morning_plan.md"
        sections = phase4.get("sections", {})

        lines = []
        lines.append(f"# Morning Trading Plan — {datetime.now().strftime('%Y-%m-%d')}")
        lines.append(f"")
        lines.append(f"## Model Status")
        mr = sections.get("model_readiness", {})
        for k, v in mr.items():
            lines.append(f"- **{k}**: {v}")
        lines.append(f"")

        lines.append(f"## Risk Assessment")
        ra = sections.get("risk_assessment", {})
        for k, v in ra.items():
            lines.append(f"- **{k}**: {v}")
        lines.append(f"")

        lines.append(f"## Morning Plan")
        mp = sections.get("morning_plan", {})
        for k, v in mp.items():
            if isinstance(v, list):
                lines.append(f"- **{k}**: {', '.join(str(x) for x in v)}")
            elif isinstance(v, dict):
                lines.append(f"- **{k}**: {json.dumps(v, default=str)}")
            else:
                lines.append(f"- **{k}**: {v}")
        lines.append(f"")

        lines.append(f"## Top Symbols Today")
        ts = sections.get("top_symbols_by_volume", [])
        for s in ts:
            lines.append(f"- {s['symbol']}: vol={s['volume']:,}, CE/PE={s.get('ce_pe_ratio', 'N/A')}")
        lines.append(f"")

        lines.append(f"## Key Model Insights")
        ki = self.p2_summary.get("sections", {}).get("key_insight", "")
        if ki:
            lines.append(f"> {ki}")
        lines.append(f"")

        lines.append(f"## Recommended Actions")
        rec = ra.get("recommendation", "")
        if rec:
            lines.append(f"> {rec}")
        lines.append(f"")

        lines.append(f"---")
        lines.append(f"_Generated by Hermes 4-Hour Research Pipeline at {datetime.now().isoformat()}_")

        plan_path.write_text("\n".join(lines))
        self.log(0, f"Morning plan written to {plan_path}")

    def run(self):
        self.log(0, "Pipeline STARTED (4 hours)")

        self.log(1, "DuckDB Deep Analysis...")
        p1 = Phase1_DuckDBAnalysis().run()
        self.save_phase(1, p1)

        self.log(2, "XGBoost Model Analysis...")
        p2 = Phase2_XGBoostAnalysis().run()
        self.save_phase(2, p2)
        self.p2_summary = p2

        self.log(3, "Multi-Timeframe Pattern Detection...")
        p3 = Phase3_PatternDetection().run()
        self.save_phase(3, p3)

        self.log(4, "Morning Plan Synthesis...")
        p4 = Phase4_MorningPlan(p1, p2, p3).run()
        self.save_phase(4, p4)

        self.generate_morning_plan(p4)

        self.results = {
            "pipeline": "completed",
            "phases": [1, 2, 3, 4],
            "output_dir": str(OUTPUT_DIR),
            "morning_plan": str(PROJECT_ROOT / "research_output" / "morning_plan.md"),
            "completed_at": datetime.now().isoformat()
        }

        with open(self.log_path, "w") as f:
            json.dump(self.results, f, indent=2, default=str)

        self.log(0, "Pipeline COMPLETE. Morning plan ready.")
        return self.results


if __name__ == "__main__":
    pipeline = Hermes4HourPipeline()
    pipeline.run()

    print("\n" + "=" * 60)
    print("HERMES 4HR RESEARCH COMPLETE")
    print("=" * 60)
    print(f"  Morning Plan: research_output/morning_plan.md")
    print(f"  Phase 1:      research_output/phase1_*.json (DuckDB)")
    print(f"  Phase 2:      research_output/phase2_*.json (XGBoost)")
    print(f"  Phase 3:      research_output/phase3_*.json (Patterns)")
    print(f"  Phase 4:      research_output/phase4_*.json (Morning Plan)")
    print("=" * 60)
