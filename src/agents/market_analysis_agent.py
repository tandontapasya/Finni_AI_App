# src/agents/market_analysis_agent.py
import time
import json
import requests
from typing import Dict, Any, Optional, Tuple

from src.core.config import CONFIG
from src.core.logger import logger
from src.agents.base_agent import BaseAgent
from src.core.langgraph_runner import run_via_langgraph  # LangGraph runner
from src.core.prompts import MARKET_ANALYSIS_SYSTEM_PROMPT

# === Configurable defaults (override in config.yaml) ===
_ALPHA_BASE = CONFIG.get("alpha_vantage", {}).get("base_url", "https://www.alphavantage.co/query")
_API_KEY = CONFIG.get("alpha_vantage", {}).get("api_key")
_CACHE_TTL = CONFIG.get("alpha_vantage", {}).get("cache_ttl_seconds", 30 * 60)  # 30 minutes default
_MAX_RETRIES = CONFIG.get("alpha_vantage", {}).get("retries", 3)
_BACKOFF_BASE = CONFIG.get("alpha_vantage", {}).get("backoff_base", 1.0)

# In-memory cache for alpha_vantage responses: { symbol: (timestamp_unix, parsed_time_series_dict) }
_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}

# === Utilities ===
def _now_ts() -> float:
    return time.time()

def _is_cache_valid(symbol: str) -> bool:
    entry = _CACHE.get(symbol.upper())
    if not entry:
        return False
    ts, _ = entry
    return (_now_ts() - ts) < _CACHE_TTL

def _get_cached(symbol: str) -> Optional[Dict[str, Any]]:
    if _is_cache_valid(symbol):
        return _CACHE[symbol.upper()][1]
    return None

def _set_cache(symbol: str, data: Dict[str, Any]) -> None:
    _CACHE[symbol.upper()] = (_now_ts(), data)

def _http_get_with_retries(url: str, params: Dict[str, str], retries: int = _MAX_RETRIES, backoff_base: float = _BACKOFF_BASE):
    attempt = 0
    while attempt < retries:
        attempt += 1
        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            return resp
        except requests.RequestException as e:
            wait = backoff_base * (2 ** (attempt - 1))
            logger.warning("[MARKET] AlphaVantage request error attempt %d/%d: %s — sleeping %.1fs", attempt, retries, e, wait)
            time.sleep(wait)
    raise RuntimeError("Alpha Vantage HTTP requests failed after retries.")

# === Alpha Vantage fetching & parsing ===
def _fetch_alpha_time_series_daily(symbol: str, outputsize: str = "compact") -> Optional[Dict[str, Any]]:
    """
    Calls Alpha Vantage TIME_SERIES_DAILY and returns
    a dict mapping date -> {open, high, low, close, volume} for available dates.
    """
    if not _API_KEY:
        logger.error("[MARKET] Alpha Vantage API key not configured (alpha_vantage.api_key).")
        logger.info("[MARKET] Market analysis input: %s", symbol)
        return None

    params = {
        "function": "TIME_SERIES_DAILY",
        "symbol": symbol,
        "outputsize": outputsize,
        "apikey": _API_KEY,
    }

    try:
        resp = _http_get_with_retries(_ALPHA_BASE, params)
        data = resp.json()
    except Exception as e:
        logger.exception("[MARKET] Error fetching Alpha Vantage data for %s: %s", symbol, e)
        return None

    if not isinstance(data, dict):
        logger.error("[MARKET] Unexpected Alpha Vantage response shape for %s", symbol)
        return None

    ts = data.get("Time Series (Daily)")
    if not ts:
        # log helpful diagnostic info
        if "Note" in data:
            logger.warning("[MARKET] Alpha Vantage note (rate-limit or throttling): %s", data.get("Note"))
        if "Error Message" in data:
            logger.warning("[MARKET] Alpha Vantage error message: %s", data.get("Error Message"))
        return None

    parsed = {}
    for date_str, vals in ts.items():
        try:
            parsed[date_str] = {
                "open": float(vals.get("1. open")),
                "high": float(vals.get("2. high")),
                "low": float(vals.get("3. low")),
                "close": float(vals.get("4. close")),
                "volume": int(vals.get("5. volume"))
            }
        except Exception:
            # skip malformed entries
            continue

    if not parsed:
        return None

    parsed_sorted = dict(sorted(parsed.items(), key=lambda kv: kv[0]))
    return parsed_sorted

# === Metric computations ===
def _compute_metrics_from_timeseries(ts_dict: Dict[str, Any], lookback_days: int = 60) -> Dict[str, Any]:
    out = {
        "current_price": None,
        "change_1d": None,
        "change_7d": None,
        "sma_20": None,
        "sma_50": None,
        "annualized_volatility": None,
        "price_series": []  # List of (date, close) tuples for charting
    }

    dates = list(ts_dict.keys())
    if not dates:
        return out

    recent_dates = dates[-max(lookback_days, 1):]
    closes = [ts_dict[d]["close"] for d in recent_dates if "close" in ts_dict[d]]

    # Add price series for charting (date, close)
    out["price_series"] = [(d, ts_dict[d]["close"]) for d in recent_dates if "close" in ts_dict[d]]

    if not closes:
        return out

    out["current_price"] = float(closes[-1])

    if len(closes) >= 2 and closes[-2] != 0:
        out["change_1d"] = (closes[-1] - closes[-2]) / closes[-2] * 100.0

    if len(closes) >= 8 and closes[-8] != 0:
        out["change_7d"] = (closes[-1] - closes[-8]) / closes[-8] * 100.0

    if len(closes) >= 20:
        out["sma_20"] = sum(closes[-20:]) / 20.0
    if len(closes) >= 50:
        out["sma_50"] = sum(closes[-50:]) / 50.0

    if len(closes) >= 2:
        returns = []
        for i in range(1, len(closes)):
            prev = closes[i - 1]
            if prev != 0:
                returns.append((closes[i] - prev) / prev)
        if returns:
            import statistics
            std_daily = statistics.pstdev(returns) if len(returns) >= 1 else 0.0
            out["annualized_volatility"] = std_daily * (252 ** 0.5)

    return out

def _heuristic_trend(metrics: Dict[str, Any]) -> str:
    p = metrics.get("current_price")
    sma20 = metrics.get("sma_20")
    sma50 = metrics.get("sma_50")
    try:
        if p is None:
            return "uncertain"
        if sma20 is not None and sma50 is not None:
            if p > sma20 and sma20 > sma50:
                return "uptrend"
            if p < sma20 and sma20 < sma50:
                return "downtrend"
            return "sideways"
        if sma20 is not None:
            return "uptrend" if p > sma20 else "downtrend"
        return "uncertain"
    except Exception:
        return "uncertain"

def _heuristic_volatility(metrics: Dict[str, Any]) -> str:
    v = metrics.get("annualized_volatility")
    if v is None:
        return "unknown"
    if v < 0.2:
        return "low"
    if v < 0.5:
        return "medium"
    return "high"

# === JSON parsing helper (BaseAgent provides _safe_json_load; this is fallback for module-level calls) ===
def _safe_json_load(text: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(text)
    except Exception:
        try:
            start = text.rfind("{")
            end = text.rfind("}") + 1
            if start != -1 and end != -1 and end > start:
                return json.loads(text[start:end])
        except Exception:
            pass
    return None

# === Public Agent ===
class MarketAnalysisAgent(BaseAgent):
    def __init__(self):
        # market agent does not use RAG
        super().__init__(use_rag=False)
        self.alpha_base = _ALPHA_BASE
        self.api_key = _API_KEY
        self.llm_model = CONFIG.get("llm", {}).get("model", self.llm_model)
        self.max_tokens = CONFIG.get("llm", {}).get("max_tokens", self.max_tokens)
        self.temperature = CONFIG.get("llm", {}).get("temperature", self.temperature)

    def system_prompt(self) -> str:
        return MARKET_ANALYSIS_SYSTEM_PROMPT

    def extract_profile_updates(self, llm_output: Dict[str, Any]) -> Dict[str, Any]:
        updates = {}
        if "learning_recommendations" in llm_output:
            updates["learned_topics"] = llm_output["learning_recommendations"]
        if "key_insights" in llm_output:
            updates["known_terms"] = llm_output["key_insights"]
        return updates

    # override run to perform pre-LLM market data fetch, then call LLM via BaseAgent machinery
    def run(self, query: str, ctx, user_profile) -> dict:
        symbol = (query or "").strip().upper()
        # try to extract ticker if query contains extra words
        if " " in symbol:
            toks = symbol.split()
            symbol = None
            for t in toks:
                t2 = t.strip().upper().strip(",")
                if t2.isalpha() and 1 <= len(t2) <= 5:
                    symbol = t2
                    break
            if not symbol:
                return {"error": True, "summary": "Please provide a ticker symbol (e.g., AAPL)."}
        if not symbol:
            return {"error": True, "summary": "Please provide a ticker symbol (e.g., AAPL)."}

        # fetch data (with cache)
        ts = _get_cached(symbol)
        if ts is None:
            ts = _fetch_alpha_time_series_daily(symbol, outputsize="compact")
            if ts:
                _set_cache(symbol, ts)
        if not ts:
            ts = _fetch_alpha_time_series_daily(symbol, outputsize="full")
            if ts:
                _set_cache(symbol, ts)
        if not ts:
            logger.error("[MARKET] Unable to fetch market data for %s.", symbol)
            return self._fallback_response(query, [f"Alpha Vantage ({symbol})"])

        # compute metrics using last 'days' (default 60)
        all_dates = list(ts.keys())
        if not all_dates:
            return self._fallback_response(query, [f"Alpha Vantage ({symbol})"])
        lookback = min(len(all_dates), 60)
        recent_dates = all_dates[-lookback:]
        ts_recent = {d: ts[d] for d in recent_dates}
        metrics = _compute_metrics_from_timeseries(ts_recent, lookback_days=lookback)
        trend = _heuristic_trend(metrics)
        volatility = _heuristic_volatility(metrics)
        available = sum(1 for v in metrics.values() if v is not None)
        confidence = min(1.0, max(0.2, available / len(metrics)))

        # Use LangGraph workflow for LLM orchestration
        try:
            from src.workflow.graphs.market_analysis_graph import run_market_analysis_graph
            llm_raw = run_market_analysis_graph(
                ticker=symbol,
                metrics=metrics,
                trend=trend,
                volatility=volatility,
                ctx=ctx,
                user_profile=user_profile,
                system_prompt=self.system_prompt(),
                model=self.llm_model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            parsed = self._safe_json_load(llm_raw) or _safe_json_load(llm_raw)
            if parsed and isinstance(parsed, dict):
                parsed.setdefault("disclaimer", "Educational only — not financial, tax, or legal advice.")
                parsed.setdefault("confidence", confidence)
                # Always ensure price_series is present in key_metrics
                if "key_metrics" not in parsed or not isinstance(parsed["key_metrics"], dict):
                    parsed["key_metrics"] = metrics
                else:
                    # Merge price_series into key_metrics if missing
                    if "price_series" not in parsed["key_metrics"] and "price_series" in metrics:
                        parsed["key_metrics"]["price_series"] = metrics["price_series"]
                parsed.setdefault("trend", trend)
                parsed.setdefault("volatility", volatility)
                parsed["sources"] = [f"Alpha Vantage ({symbol})"]
                ctx.add_turn(query, parsed.get("answer", parsed.get("summary", "")))
                profile_updates = self.extract_profile_updates(parsed)
                user_profile.update(profile_updates)
                return parsed
            # fallback: return local computed summary
            logger.warning("[MARKET] LLM returned invalid JSON for %s; returning local summary.", symbol)
            logger.info("[MARKET] LLM output: %s", llm_raw)
            local_summary = (
                f"{symbol}: Current price {metrics.get('current_price')}. "
                f"1d change: {round(metrics.get('change_1d', 0.0), 3) if metrics.get('change_1d') is not None else 'N/A'}%. "
                f"7d change: {round(metrics.get('change_7d', 0.0), 3) if metrics.get('change_7d') is not None else 'N/A'}%."
            )
            fallback = {
                "answer": local_summary,
                "trend": trend,
                "volatility": volatility,
                "key_metrics": metrics,
                "disclaimer": "Educational only — not financial, tax, or legal advice.",
                "confidence": confidence,
                "sources": [f"Alpha Vantage ({symbol})"]
            }
            ctx.add_turn(query, fallback["answer"])
            return fallback
        except Exception as e:
            logger.exception("[MARKET] Market analysis LLM or pipeline error for %s: %s", symbol, e)
            return self._fallback_response(query, [f"Alpha Vantage ({symbol})"])
