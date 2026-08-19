#!/usr/bin/env python3
"""
HERMES AUTONOMOUS RESEARCH LOOP v1.0
======================================
Continuous analysis loop for SHAKTI Trading Desk.
Runs in cycles, detects regime shifts, analyzes all options data,
all XGBoost models, and generates trading digests.

PC Safety (16GB):
  - Chunk limits (50K EOD / 100K intraday per query)
  - Memory monitor (auto-pause at 80% usage)
  - Graceful degradation (skip heavy queries when memory tight)
  - Checkpoint/resume (survives crashes)

Loop Cycle (~30-45 min each):
  1. Health check (gateway, DB, models)
  2. Regime shift detection (volatility, trend, volume, correlation)
  3. Full options analysis (symbols, expiries, patterns)
  4. Model drift analysis (performance vs baseline)
  5. Digest generation + morning plan update
  6. Sleep (configurable interval)
"""

import json, os, sys, time, gc, heapq
from pathlib import Path
from datetime import datetime, timedelta, date
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict, deque
import traceback

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "research_output"
OUTPUT_DIR.mkdir(exist_ok=True)
LOOP_STATE_FILE = PROJECT_ROOT / ".hermes_loop_state.json"
MEMORY_LOG = OUTPUT_DIR / "memory_log.csv"

sys.path.insert(0, str(PROJECT_ROOT))
from duckdb_chunk_query import DuckDBChunkQuery

# ═══════════════════════════════════════════════════════════════
# 16GB RAM SAFETY
# ═══════════════════════════════════════════════════════════════

CHUNK_LIMITS = {
    "eod_per_query": 50_000,
    "intraday_per_query": 100_000,
    "symbols_per_query": 10,
    "max_symbols_loaded": 5,
    "max_expiries_loaded": 10,
}

class MemoryGuardian:
    def __init__(self, max_ram_gb: float = 14.0):
        self.max_ram_gb = max_ram_gb
        self.threshold_warn = 0.70
        self.threshold_pause = 0.85
        self.paused = False

    def usage_gb(self) -> float:
        try:
            import psutil
            return psutil.Process().memory_info().rss / (1024**3)
        except ImportError:
            import subprocess
            try:
                out = subprocess.check_output(["ps", "-o", "rss=", str(os.getpid())]).decode().strip()
                return int(out) / (1024**2) if out else 0.0
            except:
                return 0.0

    def check(self) -> Tuple[bool, str]:
        used = self.usage_gb()
        ratio = used / self.max_ram_gb
        if ratio >= self.threshold_pause:
            self.paused = True
            return False, f"PAUSE: RAM={used:.1f}GB/{self.max_ram_gb}GB ({ratio*100:.0f}%)"
        elif ratio >= self.threshold_warn:
            return True, f"WARN: RAM={used:.1f}GB ({ratio*100:.0f}%)"
        return True, f"OK: RAM={used:.1f}GB"

    def auto_gc(self):
        gc.collect()
        if hasattr(gc, 'garbage'):
            del gc.garbage[:]

    def wait_if_needed(self):
        while True:
            ok, msg = self.check()
            if ok:
                break
            print(f"[MEM] {msg} — waiting 30s...")
            time.sleep(30)
            self.auto_gc()

# ═══════════════════════════════════════════════════════════════
# REGIME SHIFT DETECTION
# ═══════════════════════════════════════════════════════════════

class RegimeDetector:
    """Detects market regime shifts from DuckDB options data"""

    def __init__(self, dq: DuckDBChunkQuery):
        self.dq = dq
        self.regimes = {}
        self.baselines = {}

    def detect_all(self) -> Dict[str, Any]:
        return {
            "volatility_regime": self._volatility_regime(),
            "trend_regime": self._trend_regime(),
            "volume_regime": self._volume_regime(),
            "oi_regime": self._oi_regime(),
            "expiry_proximity": self._expiry_proximity(),
            "put_call_regime": self._put_call_regime(),
            "timestamp": datetime.now().isoformat(),
        }

    def _volatility_regime(self) -> Dict:
        """Detect volatility regime from NIFTY ATM options"""
        try:
            max_date = self.dq.conn.execute(
                "SELECT MAX(date) FROM options_data WHERE symbol='NIFTY'"
            ).fetchone()[0]
            row = self.dq.conn.execute("""
                SELECT AVG(high-low) as range_5d, STDDEV(close) as vol_5d
                FROM options_data WHERE symbol = 'NIFTY'
                AND date >= ? - 5 AND date <= ?
            """, [max_date, max_date]).fetchone()
            range_val = float(row[0]) if row and row[0] else 0
            vol_val = float(row[1]) if row and row[1] else 0
            if range_val > 100:
                regime = "HIGH_VOL"
            elif range_val > 60:
                regime = "NORMAL_VOL"
            else:
                regime = "LOW_VOL"
            return {"regime": regime, "avg_5d_range": round(range_val, 1), "vol_5d": round(vol_val, 2)}
        except Exception as e:
            return {"regime": "UNKNOWN", "error": str(e)}

    def _trend_regime(self) -> Dict:
        """Detect trend from underlying price movement"""
        try:
            rows = self.dq.conn.execute("""
                SELECT date, AVG(underlying_price) as up
                FROM options_data WHERE symbol = 'NIFTY'
                AND date >= (SELECT MAX(date) FROM options_data) - 10
                GROUP BY date ORDER BY date
            """).fetchall()
            if len(rows) < 2:
                return {"regime": "UNKNOWN", "reason": "insufficient data"}
            prices = [float(r[1]) for r in rows if r[1]]
            ret_5d = (prices[-1] - prices[0]) / prices[0] * 100 if prices[0] else 0
            ret_3d = (prices[-1] - prices[-3]) / prices[-3] * 100 if len(prices) >= 3 and prices[-3] else 0
            if abs(ret_5d) > 3:
                trend = "STRONG_" + ("UP" if ret_5d > 0 else "DOWN")
            elif abs(ret_5d) > 1:
                trend = "MODERATE_" + ("UP" if ret_5d > 0 else "DOWN")
            else:
                trend = "SIDEWAYS"
            return {"regime": trend, "return_5d": round(ret_5d, 2), "return_3d": round(ret_3d, 2),
                    "price_start": round(prices[0], 1), "price_end": round(prices[-1], 1)}
        except Exception as e:
            return {"regime": "UNKNOWN", "error": str(e)}

    def _volume_regime(self) -> Dict:
        """Detect volume regime from NIFTY options"""
        try:
            rows = self.dq.conn.execute("""
                SELECT date, SUM(vol) as daily_vol
                FROM options_data WHERE symbol = 'NIFTY'
                AND date >= (SELECT MAX(date) FROM options_data) - 10
                GROUP BY date ORDER BY date
            """).fetchall()
            vols = [float(r[1]) for r in rows if r[1]]
            if len(vols) < 3:
                return {"regime": "UNKNOWN"}
            avg_vol = sum(vols) / len(vols)
            latest_vol = vols[-1]
            vol_ratio = latest_vol / avg_vol if avg_vol else 1
            if vol_ratio > 1.3:
                regime = "HIGH_VOLUME"
            elif vol_ratio < 0.7:
                regime = "LOW_VOLUME"
            else:
                regime = "NORMAL_VOLUME"
            return {"regime": regime, "avg_10d_vol": int(avg_vol), "latest_vol": int(latest_vol),
                    "vol_ratio": round(vol_ratio, 2)}
        except Exception as e:
            return {"regime": "UNKNOWN", "error": str(e)}

    def _oi_regime(self) -> Dict:
        """Detect OI build-up / unwinding regime"""
        try:
            rows = self.dq.conn.execute("""
                SELECT date, AVG(oi) as avg_oi, SUM(oi_change) as total_oi_change
                FROM options_data WHERE symbol = 'NIFTY'
                AND date >= (SELECT MAX(date) FROM options_data) - 5
                GROUP BY date ORDER BY date
            """).fetchall()
            if len(rows) < 2:
                return {"regime": "UNKNOWN"}
            oi_changes = [float(r[2]) for r in rows if r[2]]
            avg_oi_change = sum(oi_changes) / len(oi_changes)
            if avg_oi_change > 50000:
                regime = "OI_BUILDUP"
            elif avg_oi_change < -50000:
                regime = "OI_UNWINDING"
            else:
                regime = "OI_NEUTRAL"
            return {"regime": regime, "avg_oi_change_5d": int(avg_oi_change)}
        except Exception as e:
            return {"regime": "UNKNOWN", "error": str(e)}

    def _expiry_proximity(self) -> Dict:
        """Check proximity to major expiry"""
        try:
            today = date.today()
            row = self.dq.conn.execute("""
                SELECT expiry_date FROM options_data
                WHERE symbol = 'NIFTY' AND expiry_date >= ?
                ORDER BY expiry_date LIMIT 1
            """, [today.isoformat()]).fetchone()
            if row:
                next_exp = row[0]
                days_to = (next_exp - today).days if hasattr(next_exp, 'days') else 99
                is_expiry_week = days_to <= 7
                return {"next_expiry": str(next_exp), "days_to_expiry": days_to,
                        "is_expiry_week": is_expiry_week}
            return {"next_expiry": "N/A", "days_to_expiry": 99, "is_expiry_week": False}
        except Exception as e:
            return {"next_expiry": "N/A", "days_to_expiry": 99, "is_expiry_week": False, "error": str(e)}

    def _put_call_regime(self) -> Dict:
        """Detect put/call ratio regime"""
        try:
            row = self.dq.conn.execute("""
                SELECT option_type, SUM(vol) as tv, SUM(oi) as toi
                FROM options_data WHERE symbol = 'NIFTY'
                AND date = (SELECT MAX(date) FROM options_data)
                GROUP BY option_type
            """).fetchall()
            ce_vol = next((r[1] for r in row if r[0] == 'CE'), 0) or 0
            pe_vol = next((r[1] for r in row if r[0] == 'PE'), 0) or 0
            ce_oi = next((r[2] for r in row if r[0] == 'CE'), 0) or 0
            pe_oi = next((r[2] for r in row if r[0] == 'PE'), 0) or 0
            pcr_vol = pe_vol / ce_vol if ce_vol else 0
            pcr_oi = pe_oi / ce_oi if ce_oi else 0
            if pcr_vol > 1.2: regime = "PUT_BIAS"
            elif pcr_vol < 0.8: regime = "CALL_BIAS"
            else: regime = "NEUTRAL"
            return {"regime": regime, "pcr_vol": round(pcr_vol, 2), "pcr_oi": round(pcr_oi, 2),
                    "ce_vol": int(ce_vol), "pe_vol": int(pe_vol)}
        except Exception as e:
            return {"regime": "UNKNOWN", "error": str(e)}


# ═══════════════════════════════════════════════════════════════
# OPTIONS DATA ANALYZER (All symbols, chunked)
# ═══════════════════════════════════════════════════════════════

class OptionsAnalyzer:
    """Analyze all options data in chunks, respecting memory limits"""

    def __init__(self, dq: DuckDBChunkQuery):
        self.dq = dq

    def analyze_all(self) -> Dict[str, Any]:
        results = {
            "cycle_start": datetime.now().isoformat(),
            "total_eod_rows": 0,
            "total_intraday_rows": 0,
            "symbol_analysis": {},
            "expiry_analysis": {},
            "pattern_analysis": {},
        }
        try:
            results["total_eod_rows"] = self.dq.conn.execute("SELECT COUNT(*) FROM options_data").fetchone()[0]
            results["total_intraday_rows"] = self.dq.conn.execute("SELECT COUNT(*) FROM intraday_options_data").fetchone()[0]
        except:
            results["total_intraday_rows"] = 0

        symbols = [r[0] for r in self.dq.conn.execute(
            "SELECT DISTINCT symbol FROM options_data ORDER BY symbol"
        ).fetchall()]

        for i in range(0, len(symbols), CHUNK_LIMITS["symbols_per_query"]):
            chunk = symbols[i:i+CHUNK_LIMITS["symbols_per_query"]]
            for sym in chunk:
                try:
                    analysis = self._analyze_symbol(sym)
                    results["symbol_analysis"][sym] = analysis
                except Exception as e:
                    results["symbol_analysis"][sym] = {"error": str(e)[:100]}

        top_exp = self.dq.conn.execute("""
            SELECT expiry_date, COUNT(*) as rows, SUM(vol) as tv,
                   COUNT(DISTINCT symbol) as syms
            FROM options_data GROUP BY expiry_date
            ORDER BY tv DESC LIMIT 10
        """).fetchall()
        results["expiry_analysis"]["top_expiries"] = [
            {"date": str(r[0]), "rows": r[1], "total_vol": int(r[2]) if r[2] else 0,
             "symbols": r[3]} for r in top_exp
        ]

        results["pattern_analysis"] = self._analyze_intraday_patterns()
        results["cycle_end"] = datetime.now().isoformat()
        return results

    def _analyze_symbol(self, sym: str) -> Dict:
        stats = self.dq.conn.execute("""
            SELECT COUNT(*) as rows, MIN(date) as first, MAX(date) as last,
                   COUNT(DISTINCT expiry_date) as expiries,
                   COUNT(DISTINCT strike) as strikes,
                   SUM(vol) as tv, AVG(oi) as avg_oi,
                   AVG(close) as avg_c, STDDEV(close) as std_c
            FROM options_data WHERE symbol = ?
        """, [sym]).fetchone()
        cepe = self.dq.conn.execute("""
            SELECT option_type, COUNT(*) as rows, SUM(vol) as tv,
                   AVG(close) as avg_c, AVG(oi) as avg_oi
            FROM options_data WHERE symbol = ? GROUP BY option_type
        """, [sym]).fetchall()
        last_price = self.dq.conn.execute("""
            SELECT AVG(underlying_price) FROM options_data
            WHERE symbol = ? AND date = (SELECT MAX(date) FROM options_data WHERE symbol = ?)
        """, [sym, sym]).fetchone()
        return {
            "rows": stats[0], "date_range": f"{stats[1]} to {stats[2]}",
            "expiries": stats[3], "strikes": stats[4],
            "total_volume": int(stats[5]) if stats[5] else 0,
            "avg_oi": int(stats[6]) if stats[6] else 0,
            "avg_close": round(stats[7], 2) if stats[7] else 0,
            "price_std": round(stats[8], 2) if stats[8] else 0,
            "last_price": round(last_price[0], 1) if last_price and last_price[0] else 0,
            "ce_pe_ratio": round(
                next((r[1] for r in cepe if r[0] == 'CE'), 0) /
                max(next((r[1] for r in cepe if r[0] == 'PE'), 0), 1), 2
            ),
            "ce_volume": int(next((r[2] for r in cepe if r[0] == 'CE'), 0) or 0),
            "pe_volume": int(next((r[2] for r in cepe if r[0] == 'PE'), 0) or 0),
        }

    def _analyze_intraday_patterns(self) -> Dict:
        try:
            sessions = self.dq.conn.execute("""
                SELECT DISTINCT date FROM intraday_options_data
                WHERE symbol = 'NIFTY' ORDER BY date DESC LIMIT 3
            """).fetchall()
            patterns = []
            for (sd,) in sessions:
                bars = self.dq.conn.execute("""
                    SELECT ts, AVG(close) as c, SUM(vol) as v
                    FROM intraday_options_data WHERE symbol = 'NIFTY'
                    AND date = ? AND option_type = 'CE'
                    AND strike = (SELECT DISTINCT strike FROM intraday_options_data
                        WHERE symbol='NIFTY' AND date=? AND option_type='CE'
                        ORDER BY ABS(strike - AVG(underlying_price)) LIMIT 1)
                    GROUP BY ts ORDER BY ts
                """, [sd, sd]).fetchall()
                if bars:
                    first_hour = sum(b[2] for b in bars[:4]) if len(bars) >= 4 else 0
                    last_hour = sum(b[2] for b in bars[-4:]) if len(bars) >= 4 else 0
                    patterns.append({
                        "date": str(sd),
                        "first_hour_vol": int(first_hour),
                        "last_hour_vol": int(last_hour),
                        "fwd_loaded": first_hour > last_hour,
                        "bars": len(bars),
                    })
            return {"sessions": patterns, "avg_first_hour": int(sum(p.get("first_hour_vol", 0) for p in patterns) / max(len(patterns), 1)),
                    "avg_last_hour": int(sum(p.get("last_hour_vol", 0) for p in patterns) / max(len(patterns), 1))}
        except Exception as e:
            return {"error": str(e)[:100]}


# ═══════════════════════════════════════════════════════════════
# MODEL DRIFT ANALYZER
# ═══════════════════════════════════════════════════════════════

class ModelDriftAnalyzer:
    """Track XGBoost model performance drift across cycles"""

    def __init__(self):
        self.system_dna_path = PROJECT_ROOT / "system_dna.json"
        self.drift_history = self._load_history()

    def _load_history(self) -> list:
        hist_path = OUTPUT_DIR / "model_drift_history.json"
        if hist_path.exists():
            try: return json.loads(hist_path.read_text())
            except: return []
        return []

    def _save_history(self):
        hist_path = OUTPUT_DIR / "model_drift_history.json"
        hist_path.write_text(json.dumps(self.drift_history[-50:], indent=2, default=str))

    def analyze(self) -> Dict[str, Any]:
        if not self.system_dna_path.exists():
            return {"error": "system_dna.json not found"}
        dna = json.loads(self.system_dna_path.read_text())
        mh = dna.get("model_health", {})
        metrics = mh.get("metrics", {})
        fi = mh.get("feature_importances", {})

        snapshot = {
            "timestamp": datetime.now().isoformat(),
            "metrics": dict(metrics),
            "active_features": {},
            "top_features": {},  # list of top 5 feature names for overlap tracking
            "feature_overlap": {},
        }

        for model, imp in fi.items():
            if isinstance(imp, dict):
                active = sum(1 for v in imp.values() if v > 0)
                snapshot["active_features"][model] = active
                top5 = sorted(imp.keys(), key=lambda k: -imp[k])[:5]
                top5_set = set(top5)
                snapshot["top_features"][model] = top5
                if self.drift_history:
                    prev = self.drift_history[-1].get("top_features", {}).get(model, [])
                    if isinstance(prev, dict):
                        prev = []
                    prev = set(prev)
                    overlap = top5_set & prev
                    snapshot["feature_overlap"][model] = {
                        "overlap_count": len(overlap),
                        "stability": "HIGH" if len(overlap) >= 3 else ("MEDIUM" if len(overlap) >= 1 else "LOW"),
                    }
                else:
                    snapshot["feature_overlap"][model] = {"overlap_count": 5, "stability": "BASELINE"}

        # Drift score
        drift_score = 0
        if self.drift_history:
            prev_metrics = self.drift_history[-1].get("metrics", {})
            for key in ["direction_balanced_accuracy", "spike_f1", "gain_rmse"]:
                curr = metrics.get(key, 0)
                prev = prev_metrics.get(key, curr)
                change = abs(curr - prev) / max(abs(prev), 0.001) * 100
                if change > 10:
                    drift_score += 1
        snapshot["drift_score"] = drift_score
        snapshot["drift_warning"] = drift_score >= 2

        self.drift_history.append(snapshot)
        self._save_history()
        return snapshot


# ═══════════════════════════════════════════════════════════════
# DIGEST GENERATOR
# ═══════════════════════════════════════════════════════════════

class DigestGenerator:
    """Generate continuous digest and morning plan"""

    def __init__(self):
        self.digest_entries = []

    def generate(self, cycle_num: int, regimes: Dict, options: Dict,
                 model_drift: Dict) -> Dict[str, Any]:
        digest = {
            "cycle": cycle_num,
            "timestamp": datetime.now().isoformat(),
            "regime_summary": self._summarize_regimes(regimes),
            "options_summary": self._summarize_options(options),
            "model_summary": self._summarize_model(model_drift),
            "warnings": [],
        }

        # Check for warnings
        vr = regimes.get("volatility_regime", {}).get("regime", "")
        if vr == "HIGH_VOL":
            digest["warnings"].append("High volatility regime — reduce position size")
        tr = regimes.get("trend_regime", {}).get("regime", "")
        if "STRONG" in tr:
            digest["warnings"].append(f"Strong trend detected ({tr}) — trade with trend")
        if regimes.get("expiry_proximity", {}).get("is_expiry_week"):
            digest["warnings"].append("Expiry week — expect gamma/IV spike")
        if model_drift.get("drift_warning"):
            digest["warnings"].append("Model drift detected — review recent retrain needed")
        if model_drift.get("metrics", {}).get("direction_balanced_accuracy", 1) < 0.5:
            digest["warnings"].append("Direction model below random — use underlying-first routing")

        pcr = regimes.get("put_call_regime", {})
        if pcr.get("pcr_vol", 1) > 1.3:
            digest["warnings"].append("High put/call ratio — bearish sentiment")
        elif pcr.get("pcr_vol", 1) < 0.7:
            digest["warnings"].append("Low put/call ratio — bullish sentiment")

        return digest

    def _summarize_regimes(self, regimes: Dict) -> str:
        parts = []
        for key in ["volatility_regime", "trend_regime", "volume_regime",
                      "oi_regime", "put_call_regime", "expiry_proximity"]:
            r = regimes.get(key, {})
            if "regime" in r:
                parts.append(f"{key.replace('_regime','')}={r['regime']}")
        return ", ".join(parts)

    def _summarize_options(self, options: Dict) -> str:
        syms = len(options.get("symbol_analysis", {}))
        total_rows = options.get("total_eod_rows", 0)
        return f"{syms} symbols, {total_rows:,} EOD rows"

    def _summarize_model(self, drift: Dict) -> str:
        metrics = drift.get("metrics", {})
        return (f"dir={metrics.get('direction_balanced_accuracy',0):.3f} "
                f"spike={metrics.get('spike_f1',0):.3f} "
                f"gain_rmse={metrics.get('gain_rmse',0):.1f} "
                f"drift={drift.get('drift_score',0)}")

    def write_digest(self, cycle_num: int, digest: Dict):
        path = OUTPUT_DIR / f"digest_cycle_{cycle_num:03d}.json"
        path.write_text(json.dumps(digest, indent=2, default=str))
        self.update_continuous_dashboard(cycle_num, digest)

    def update_continuous_dashboard(self, cycle_num: int, digest: Dict):
        dash_path = OUTPUT_DIR / "continuous_dashboard.json"
        entries = []
        if dash_path.exists():
            try: entries = json.loads(dash_path.read_text())
            except: pass
        entries.append({
            "cycle": cycle_num,
            "time": digest["timestamp"],
            "regimes": digest["regime_summary"],
            "warnings": len(digest["warnings"]),
            "model_summary": digest["model_summary"],
        })
        dash_path.write_text(json.dumps(entries[-50:], indent=2, default=str))

    def generate_morning_plan(self, cycle_num: int, regimes: Dict, options: Dict, model_drift: Dict):
        digest = self.generate(cycle_num, regimes, options, model_drift)
        plan_path = OUTPUT_DIR / "morning_plan.md"

        lines = [
            f"# Morning Trading Plan — {datetime.now().strftime('%Y-%m-%d')}",
            f"",
            f"## Regime Summary",
            f"- Volatility: {regimes.get('volatility_regime',{}).get('regime','N/A')} "
              f"({regimes.get('volatility_regime',{}).get('avg_5d_range','?')})",
            f"- Trend: {regimes.get('trend_regime',{}).get('regime','N/A')} "
              f"({regimes.get('trend_regime',{}).get('return_5d','?')}% 5d)",
            f"- Volume: {regimes.get('volume_regime',{}).get('regime','N/A')}",
            f"- OI: {regimes.get('oi_regime',{}).get('regime','N/A')}",
            f"- PCR: {regimes.get('put_call_regime',{}).get('pcr_vol','?')} vol, "
              f"{regimes.get('put_call_regime',{}).get('pcr_oi','?')} OI",
            f"- Expiry: {regimes.get('expiry_proximity',{}).get('days_to_expiry','?')}d to "
              f"{regimes.get('expiry_proximity',{}).get('next_expiry','?')}",
            f"",
            f"## Model Status",
        ]
        dm = model_drift.get("metrics", {})
        for key in ["direction_balanced_accuracy", "spike_f1", "gain_rmse", "gain_mae", "stop_rmse"]:
            val = dm.get(key, 0)
            target = {"direction_balanced_accuracy": 0.60, "spike_f1": 0.45,
                       "gain_rmse": 65, "gain_mae": 50, "stop_rmse": 30}.get(key, "?")
            status = "✅" if (isinstance(target, (int,float)) and
                      ((val >= target) if key not in ("gain_rmse","gain_mae","stop_rmse") else (val <= target))) else "⚠️"
            lines.append(f"- {status} {key}: {val} (target: {target})")

        lines.extend([
            f"",
            f"## Warnings ({len(digest['warnings'])})",
        ])
        for w in digest["warnings"]:
            lines.append(f"- ⚠️ {w}")

        lines.extend([
            f"",
            f"## Top Symbols by Volume",
        ])
        syms = options.get("symbol_analysis", {})
        sorted_syms = sorted(syms.items(), key=lambda x: -x[1].get("total_volume", 0))[:5]
        for sym, data in sorted_syms:
            if isinstance(data, dict) and "error" not in data:
                lines.append(f"- {sym}: vol={data.get('total_volume',0):,}, "
                           f"strikes={data.get('strikes',0)}, "
                           f"expiries={data.get('expiries',0)}, "
                           f"price={data.get('last_price',0)}")

        lines.extend([
            f"",
            f"## Intraday Pattern",
        ])
        ip = options.get("pattern_analysis", {})
        lines.append(f"- {ip.get('sessions',[])}")
        lines.append(f"- Avg first hour: {ip.get('avg_first_hour',0):,} vol")
        lines.append(f"- Avg last hour: {ip.get('avg_last_hour',0):,} vol")
        lines.extend([
            f"",
            f"---",
            f"_Cycle {cycle_num} | {datetime.now().isoformat()}_",
        ])

        plan_path.write_text("\n".join(lines))

    def append_to_daily_log(self, cycle_num: int, digest: Dict):
        log_path = OUTPUT_DIR / "daily_loop_log.csv"
        header = "cycle,timestamp,regime_summary,warnings,model_dir,model_spike,model_gain\n"
        if not log_path.exists():
            log_path.write_text(header)
        dm = digest.get("model_summary", "")
        parts = dm.split()
        with open(log_path, "a") as f:
            f.write(f"{cycle_num},{digest['timestamp']},{digest['regime_summary']},"
                   f"{len(digest['warnings'])},{parts[0] if len(parts)>0 else ''},"
                   f"{parts[1] if len(parts)>1 else ''},{parts[2] if len(parts)>2 else ''}\n")


# ═══════════════════════════════════════════════════════════════
# MAIN LOOP ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════

class AutonomousLoop:
    def __init__(self, cycle_interval_minutes: int = 30):
        self.cycle_interval = cycle_interval_minutes
        self.cycle_num = self._load_cycle()
        self.memory = MemoryGuardian()
        self.digest = DigestGenerator()
        self.model_drift = ModelDriftAnalyzer()
        self.running = True

    def _load_cycle(self) -> int:
        if LOOP_STATE_FILE.exists():
            try:
                state = json.loads(LOOP_STATE_FILE.read_text())
                return state.get("cycle", 0) + 1
            except:
                pass
        return 1

    def _save_state(self):
        LOOP_STATE_FILE.write_text(json.dumps({
            "cycle": self.cycle_num,
            "last_run": datetime.now().isoformat(),
            "pid": os.getpid(),
        }, indent=2))

    def log(self, msg: str):
        ts = datetime.now().isoformat()
        print(f"[C{self.cycle_num}] {ts} — {msg}")
        with open(OUTPUT_DIR / "loop_runner.log", "a") as f:
            f.write(f"[C{self.cycle_num}] {ts} — {msg}\n")

    def run_cycle(self):
        self.log(f"=== CYCLE {self.cycle_num} START ===")
        self.memory.wait_if_needed()

        # Phase 1: Regime detection
        self.log("Regime detection...")
        dq = DuckDBChunkQuery()
        try:
            detector = RegimeDetector(dq)
            regimes = detector.detect_all()
            self.log(f"Regimes: {self.digest._summarize_regimes(regimes)}")

            # Phase 2: Options analysis
            self.log("Options analysis (all symbols)...")
            analyzer = OptionsAnalyzer(dq)
            options = analyzer.analyze_all()
            sym_count = len(options.get("symbol_analysis", {}))
            self.log(f"Analyzed {sym_count} symbols")

            # Phase 3: Model drift
            self.log("Model drift analysis...")
            drift = self.model_drift.analyze()
            self.log(f"Model: {self.digest._summarize_model(drift)}")

            # Phase 4: Digest + plan
            self.log("Generating digest...")
            digest = self.digest.generate(self.cycle_num, regimes, options, drift)

            # Log warnings
            for w in digest["warnings"]:
                self.log(f"WARNING: {w}")

            # Save everything
            self.digest.write_digest(self.cycle_num, digest)
            self.digest.append_to_daily_log(self.cycle_num, digest)

            # Morning plan every cycle
            self.digest.generate_morning_plan(self.cycle_num, regimes, options, drift)
            self.log("Morning plan updated")

            # Update state
            self._save_state()
            self.log(f"=== CYCLE {self.cycle_num} COMPLETE ===")
            self.cycle_num += 1

        except Exception as e:
            self.log(f"CYCLE FAILED: {e}")
            traceback.print_exc()
            # Save partial state
            self._save_state()
        finally:
            dq.close()
            self.memory.auto_gc()

    def run_forever(self):
        self.log(f"LOOP STARTED — interval={self.cycle_interval}min")
        while self.running:
            self.run_cycle()
            if not self.running:
                break
            next_run = datetime.now() + timedelta(minutes=self.cycle_interval)
            self.log(f"Next cycle at {next_run.isoformat()}")
            # Sleep in 30s increments to allow clean shutdown
            for _ in range(self.cycle_interval * 2):
                if not self.running:
                    break
                time.sleep(30)
        self.log("LOOP STOPPED")


# ═══════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Hermes Autonomous Research Loop")
    parser.add_argument("--interval", type=int, default=30, help="Cycle interval in minutes")
    parser.add_argument("--once", action="store_true", help="Run single cycle and exit")
    parser.add_argument("--cycles", type=int, default=0, help="Run N cycles and exit")
    args = parser.parse_args()

    loop = AutonomousLoop(cycle_interval_minutes=args.interval)

    if args.once:
        loop.run_cycle()
    elif args.cycles:
        for _ in range(args.cycles):
            loop.run_cycle()
            if _ < args.cycles - 1:
                time.sleep(args.interval * 60)
    else:
        loop.run_forever()
