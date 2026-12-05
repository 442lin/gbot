"""
Модуль 5: binance_bot.py — Оркестратор живой торговли 1h Dual-Engine (Iter 112 Final — C4).

Архитектурные улучшения после рефакторинга:
  - Чистый оркестратор поверх strategy_core, state_store, telegram_notifier и binance_gateway.
  - Единый потокобезопасный метод _close_position_locked() для обоих путей выхода (WS @bookTicker
    и 60с REST) — полностью устранено дублирование и гонки двойного закрытия.
  - Атомарные транзакции BUY/SELL (orders + trade_meta + pair_cooldowns с альт-парой) в SQLite WAL.
  - Честное логирование реального Potential VolCap risk_cap и AltBreadth_EMA50 (и учет AltBreadth
    в статическом режиме сайзинга).
  - Мгновенная синхронизация WebSocket-подписок при любом закрытии/удалении позиции (включая пыль).
  - 100% обратная совместимость с watchdog.py: TradingBot() не создает потоков и не трогает БД в __init__,
    get_account_balances() возвращает [(asset, usdt_value), ...] по убыванию, clog обновляется каждые 60с.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
from datetime import datetime, timezone
import gc
import os
import sys
import threading
import time
import numpy as np

try:
    from memory_profiler import memory_usage
except Exception:
    def memory_usage():
        return [0.0]

import binance_config as _bcfg
from binance_config import (
    BAR_WAIT_LIMIT,
    BNB_THRESHOLD,
    FEE,
    FIAT,
    FLOWS,
    GAP_THRESHOLD,
    MIN_LOOP_TIME,
    POINTS_TO_EXIT,
    QUOTE,
    TIMEFRAME3,
    USD_ORDER_SIZE,
    USE_OPEN_CANDLES,
    chat_id,
    clog,
    mlog,
    spot,
    tkey,
    tlog,
)

from binance_gateway import (
    BinanceGateway,
    BookTickerExitStream,
    TRANSIENT_NET_ERRORS,
    calc_avg_rate,
    get_rate_limit_retry_after,
    is_timeout_error,
    is_transient_net_error,
)
from state_store import StateStore
from strategy_core import (
    DEFAULT_STRATEGY_CONFIG,
    adjust_to_step,
    atr_1d,
    build_strategy_config,
    calc_alt_breadth_scale,
    calc_bocpd_scale,
    calc_mfdfa_dh2_scale,
    calc_vol_time_ent_scale,
    calc_zbns_scale,
    calc_engine_a_alloc,
    calc_alt_pair,
    calc_engine_b_potential_score,
    calc_engine_b_volcap_alloc,
    calc_engine_b_volcap_details,
    compute_balance_trading_plan,
    compute_hourly_market_breadth,
    compute_live_hourly_bocpd,
    compute_med_7d_1h_pre,
    ema_1d,
    evaluate_btc_1h_series,
    evaluate_pair_1h_dual_series,
    evaluate_position_exit_a_step,
    causal_hilbert_freq_ratio,
    compute_t1_vwap_5m_series,
    compute_jump_z_bns_5m,
    compute_mfdfa_dh2_5m,
    compute_vol_time_entropy_5m,
    evaluate_b_bruss_5m_exit,
    evaluate_b_t1_vwap_5m_exit,
    evaluate_position_exit_b_step,
    format_strategy_tags,
    is_bocpd_veto,
    is_mfdfa_veto,
    is_zbns_veto,
    is_symbol_permitted,
    parse_delisted_symbols,
    parse_futures_perp_map,
    resample_ohlcv_from_5m,
    resolve_engine_b_cooldown_sec,
    resolve_futures_perp_symbol,
    rolling_max_incl_1d,
    rolling_median_1d,
    rolling_min_incl_1d,
    rolling_skew_1d,
    rolling_sum_1d,
    rsi_1d,
    split_symbol,
)
from telegram_notifier import TelegramNotifier


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TIMEFRAME6 = getattr(_bcfg, "TIMEFRAME6", "1h")


def _resolve_local_path(path_value, default_filename):
    raw = str(path_value or default_filename).strip()
    if os.path.isabs(raw):
        return raw
    return os.path.join(BASE_DIR, raw)
CACHE_UPDATE = int(getattr(_bcfg, "CACHE_UPDATE", 600))
_TF_SEC_MAP = {
    "1m": 60.0,
    "3m": 180.0,
    "5m": 300.0,
    "15m": 900.0,
    "30m": 1800.0,
    "1h": 3600.0,
    "2h": 7200.0,
    "4h": 14400.0,
}

# Глобальный валидированный конфиг (экспортируется для совместимости с внешними скриптами)
DUAL_ENGINE_CONFIG = build_strategy_config(getattr(_bcfg, "DUAL_ENGINE_OVERRIDES", None))

_DEFAULT_NOTIFIER = None
_DEFAULT_NOTIFIER_LOCK = threading.Lock()


def _get_default_notifier():
    global _DEFAULT_NOTIFIER
    with _DEFAULT_NOTIFIER_LOCK:
        if _DEFAULT_NOTIFIER is None:
            token = str(tkey or getattr(_bcfg, "API_TOKEN", "") or "").strip()
            target_chat = chat_id if chat_id not in (None, "", 0) else getattr(_bcfg, "user_id", 0)
            _DEFAULT_NOTIFIER = TelegramNotifier(
                token=token,
                chat_id=target_chat,
                proxy_file=getattr(_bcfg, "file5", ""),
                enabled=True,
                logger=mlog,
            )
        return _DEFAULT_NOTIFIER


def send(text, chat_id_override=None, token_override=None, proxy_file=None, max_attempts=240, wave_size=30, timeout=(2.5, 4.5)):
    """Совместимая функция синхронной отправки уведомления в Telegram через TelegramNotifier."""
    return _get_default_notifier().send(
        text=text,
        chat_id_override=chat_id_override,
        token_override=token_override,
        proxy_file=proxy_file,
        max_attempts=max_attempts,
        wave_size=wave_size,
        timeout=timeout,
    )


class TradingBot:
    """
    Оркестратор 1h Dual-Engine (Engine A + Engine B) с мгновенными WS-выходами.
    Конструктор строго ленивый (0 потоков и 0 записи на диск) — безопасно для watchdog.py.
    """

    # --- Совместимые статические прокси к strategy_core (для старых исследовательских скриптов) ---
    ema_1d = staticmethod(ema_1d)
    atr_1d = staticmethod(atr_1d)
    rsi_1d = staticmethod(rsi_1d)
    rolling_median_1d = staticmethod(rolling_median_1d)
    compute_med_7d_1h_pre = staticmethod(compute_med_7d_1h_pre)
    rolling_sum_1d = staticmethod(rolling_sum_1d)
    rolling_max_incl_1d = staticmethod(rolling_max_incl_1d)
    rolling_min_incl_1d = staticmethod(rolling_min_incl_1d)
    rolling_skew_1d = staticmethod(rolling_skew_1d)
    resample_ohlcv_from_5m = staticmethod(resample_ohlcv_from_5m)
    evaluate_btc_1h_series = staticmethod(evaluate_btc_1h_series)
    evaluate_pair_1h_dual_series = staticmethod(evaluate_pair_1h_dual_series)
    evaluate_position_exit_a_step = staticmethod(evaluate_position_exit_a_step)
    evaluate_position_exit_b_step = staticmethod(evaluate_position_exit_b_step)
    causal_hilbert_freq_ratio = staticmethod(causal_hilbert_freq_ratio)
    compute_t1_vwap_5m_series = staticmethod(compute_t1_vwap_5m_series)
    evaluate_b_bruss_5m_exit = staticmethod(evaluate_b_bruss_5m_exit)
    evaluate_b_t1_vwap_5m_exit = staticmethod(evaluate_b_t1_vwap_5m_exit)
    calc_engine_b_potential_score = staticmethod(calc_engine_b_potential_score)
    calc_alt_breadth_scale = staticmethod(calc_alt_breadth_scale)
    calc_bocpd_scale = staticmethod(calc_bocpd_scale)
    compute_live_hourly_bocpd = staticmethod(compute_live_hourly_bocpd)
    is_bocpd_veto = staticmethod(is_bocpd_veto)
    compute_jump_z_bns_5m = staticmethod(compute_jump_z_bns_5m)
    is_zbns_veto = staticmethod(is_zbns_veto)
    calc_zbns_scale = staticmethod(calc_zbns_scale)
    calc_engine_a_alloc = staticmethod(calc_engine_a_alloc)
    calc_engine_b_volcap_alloc = staticmethod(calc_engine_b_volcap_alloc)
    compute_balance_trading_plan = staticmethod(compute_balance_trading_plan)
    calc_alt_pair = staticmethod(calc_alt_pair)
    is_symbol_permitted = staticmethod(is_symbol_permitted)
    parse_delisted_symbols = staticmethod(parse_delisted_symbols)
    parse_futures_perp_map = staticmethod(parse_futures_perp_map)
    resolve_futures_perp_symbol = staticmethod(resolve_futures_perp_symbol)

    def __init__(
        self,
        init_telegram=True,
        spot_client=None,
        gateway=None,
        store=None,
        notifier=None,
        ws_stream=None,
        cfg=None,
        db_path="binance.db",
    ):
        self.cfg = build_strategy_config(cfg) if cfg is not None else dict(DUAL_ENGINE_CONFIG)
        self.init_telegram = bool(init_telegram)
        self.chat_id = chat_id if chat_id not in (None, "", 0) else getattr(_bcfg, "user_id", 0)

        self.gateway = gateway if gateway is not None else BinanceGateway(
            spot_client=spot_client if spot_client is not None else spot,
            cache_ttl_sec=CACHE_UPDATE,
            recv_window=60000,
            mlog=mlog,
            tlog=tlog,
        )
        self.store = store if store is not None else StateStore(
            db_path=db_path,
            json_snapshot_path=self.cfg.get("STATE_FILE", "active_trades_state.json"),
            logger=mlog,
        )
        token = str(tkey or getattr(_bcfg, "API_TOKEN", "") or "").strip()
        self.notifier = notifier if notifier is not None else TelegramNotifier(
            token=token,
            chat_id=self.chat_id,
            proxy_file=getattr(_bcfg, "file5", ""),
            enabled=self.init_telegram,
            logger=mlog,
        )
        self.ws_exit_mgr = ws_stream if ws_stream is not None else BookTickerExitStream(
            on_tick_cb=self._on_ws_book_ticker,
            logger=mlog,
        )

        # Состояние рантайма и блокировки
        self.state_lock = threading.RLock()
        self.order_lock = threading.RLock()
        self.natr_avg = 0.0
        self.n_pairs = 0
        self.n_orders = 0
        self.d_price = 0.0
        self.btc_up = False
        self.btc_dn = False
        self.no_btc = False
        self.no_usdt = False
        self.no_bnb = False
        self.n_btc = [0.5]
        self.hour_edge = False

        self.account_perms_cache = set()
        self.last_free_usdt = 0.0
        self.last_free_btc_usdt = 0.0
        self.last_min_cash_usdt = float(self.cfg.get("MIN_ORDER_USDT", 6.0))
        self.last_min_cash_btc_usdt = float(self.cfg.get("MIN_ORDER_USDT", 6.0))
        self._last_logged_plan_sig = None
        self.balance_fetch_ok = False
        self.last_scanned_1h_open_ms = 0
        snap_path = getattr(self.store, "json_snapshot_path", None) or self.cfg.get("STATE_FILE", "active_trades_state.json")
        self._last_scan_ms_path = f"{_resolve_local_path(snap_path, 'active_trades_state.json')}.last_scan_ms" if snap_path else ""
        self._last_scan_ms_loaded = False

        # Инфраструктура сопровождения позиций через WebSocket @bookTicker
        self._exit_1h_cache = {}
        self._t1_vwap_5m_last_checked_ts = {}
        self._btc_5m_cache = None  # (last_ot_ms, dict)
        self._exit_1h_refreshing = set()
        self._ws_positions = {}
        self._ws_closing_orders = set()
        self._ws_last_eval_ts = {}
        self._ws_btcusdt_bid = 0.0
        self._ws_wake_event = threading.Event()

    # =====================================================================
    # ПЕРСИСТЕНТНОСТЬ LAST_SCANNED_1H_OPEN_MS (ЗАЩИТА ОТ ДУБЛЯ ПОСЛЕ РЕСТАРТА)
    # =====================================================================

    def _load_last_scanned_1h_ms(self):
        self._last_scan_ms_loaded = True
        path = str(getattr(self, "_last_scan_ms_path", "") or "").strip()
        if not path or not os.path.exists(path):
            return int(self.last_scanned_1h_open_ms)
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read().strip()
            if raw:
                val = int(float(raw))
                if val > self.last_scanned_1h_open_ms:
                    self.last_scanned_1h_open_ms = val
        except Exception as exc:
            mlog.debug("Skip loading last_scanned_1h_open_ms from '%s': %s", path, exc)
        return int(self.last_scanned_1h_open_ms)

    def _save_last_scanned_1h_ms(self, ts_ms):
        path = str(getattr(self, "_last_scan_ms_path", "") or "").strip()
        if not path:
            return
        try:
            parent = os.path.dirname(os.path.abspath(path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp = f"{path}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(f"{int(ts_ms)}\n")
            os.replace(tmp, path)
        except Exception as exc:
            mlog.debug("Skip saving last_scanned_1h_open_ms to '%s': %s", path, exc)

    def _set_last_scanned_1h_ms(self, ts_ms):
        ts_int = int(ts_ms)
        self.last_scanned_1h_open_ms = ts_int
        self._save_last_scanned_1h_ms(ts_int)

    # =====================================================================
    # СОВМЕСТИМЫЕ ПУБЛИЧНЫЕ МЕТОДЫ (включая контракт watchdog.py)
    # =====================================================================

    def get_account_balances(self, retries=3):
        """Контракт watchdog.py: возвращает [(asset, usdt_value), ...] по убыванию без побочных эффектов."""
        return self.gateway.get_account_balances(retries=retries)

    def send(self, message):
        return self.notifier.send(message, chat_id_override=self.chat_id)

    def _send_trade_telegram(self, message):
        if self.init_telegram:
            self.notifier.enqueue(str(message), chat_id_override=self.chat_id)

    def stop(self):
        """Корректно останавливает фоновые потоки WebSocket и Telegram."""
        try:
            self.ws_exit_mgr.stop()
        except Exception:
            pass
        try:
            self.notifier.stop()
        except Exception:
            pass

    def handle_exception(self, exc):
        retry_after = get_rate_limit_retry_after(exc)
        if retry_after is not None:
            mlog.warning("Превышен лимит веса запросов (429). Засыпаю на %d сек.", retry_after)
            time.sleep(retry_after)
            return
        if hasattr(exc, "error_message") or hasattr(exc, "message"):
            err_msg = str(getattr(exc, "error_message", getattr(exc, "message", "")))
            if "Timestamp for this request is outside of the recvWindow" in err_msg:
                mlog.warning("Ошибка recvWindow. Попытка синхронизации времени...")
                if os.name == "nt":
                    os.system("w32tm /resync")
                time.sleep(5)
            elif "Invalid API-key, IP, or permissions" in err_msg:
                mlog.error("%s | Current IP: %s", err_msg, self.gateway.get_public_ip())
                time.sleep(600)
            else:
                mlog.error("Binance Error: %s", err_msg)
                time.sleep(600)
        elif is_timeout_error(exc):
            mlog.warning("Тайм-аут при обращении к API Binance (%s): %s. Повтор через 30 сек.", type(exc).__name__, exc)
            time.sleep(30)
        elif is_transient_net_error(exc):
            mlog.warning("Сетевая ошибка (%s): %s. Повтор через 60 сек.", type(exc).__name__, exc)
            time.sleep(60)
        else:
            mlog.exception("Unhandled exception: %s.", type(exc).__name__)
            time.sleep(60)

    # =====================================================================
    # 1H-КОНТЕКСТ ВЫХОДОВ И ЕДИНАЯ ОЦЕНКА ПОЗИЦИИ (WS + 60С REST)
    # =====================================================================

    def _build_exit_1h_context(self, k1h):
        cfg = self.cfg
        atr1h_arr = atr_1d(k1h["highs"], k1h["lows"], k1h["closes"], 14)
        ema20_arr = ema_1d(k1h["closes"], 20)
        med_vol48_arr = rolling_median_1d(k1h["volume"], 48, min_periods=12)
        cur_atr_1h = float(atr1h_arr[-1]) if np.isfinite(atr1h_arr[-1]) else 0.0
        cur_ema20_1h = float(ema20_arr[-1]) if np.isfinite(ema20_arr[-1]) else 0.0
        last_1h_open_ms = int(k1h["open_times"][-1])

        last_o = float(k1h["opens"][-1])
        last_h = float(k1h["highs"][-1])
        last_l = float(k1h["lows"][-1])
        last_c = float(k1h["closes"][-1])
        last_uw = (last_h - max(last_o, last_c)) / max(last_h - last_l, 1e-12)
        last_vr = float(k1h["volume"][-1]) / max(float(med_vol48_arr[-1]), 1e-12)
        last_bar_is_climax = bool(
            last_uw >= float(cfg.get("B_CLIMAX_UPPER_WICK", 0.45))
            or (last_c < last_o and last_vr >= float(cfg.get("B_CLIMAX_BEAR_VOL_RATIO", 2.00)))
        )
        return {
            "cur_atr_1h": cur_atr_1h,
            "cur_ema20_1h": cur_ema20_1h,
            "last_1h_open_ms": last_1h_open_ms,
            "last_bar_is_climax": last_bar_is_climax,
            "open_times": k1h["open_times"],
            "atr1h_arr": atr1h_arr,
            "fetched_ts": time.time(),
        }

    def _get_exit_1h_context(self, pair, force_refresh=False, allow_network=True):
        """
        Возвращает кэш закрытых 1h-индикаторов позиции (ATR14, EMA20, Climax).
        В WS hot-path (allow_network=False) работает строго из RAM с неблокирующим фоновым обновлением.
        """
        pair_u = str(pair).upper()
        now_ts = time.time()
        expected_closed_1h_ms = (int(now_ts // 3600) - 1) * 3_600_000
        ttl_sec = max(30.0, float(self.cfg.get("WS_1H_CACHE_TTL_SEC", 180.0)))

        with self.state_lock:
            cached = self._exit_1h_cache.get(pair_u)
            is_fresh = (
                cached is not None
                and not force_refresh
                and (now_ts - float(cached.get("fetched_ts", 0.0))) < ttl_sec
                and int(cached.get("last_1h_open_ms", 0)) >= expected_closed_1h_ms
            )
            if is_fresh:
                return cached
            if not allow_network:
                if pair_u not in self._exit_1h_refreshing:
                    self._exit_1h_refreshing.add(pair_u)
                    threading.Thread(
                        target=self._bg_refresh_exit_1h_context,
                        args=(pair_u,),
                        name=f"ws-1h-ref-{pair_u}",
                        daemon=True,
                    ).start()
                return cached

        try:
            k1h = self.gateway.fetch_closed_1h_klines(pair_u, interval=TIMEFRAME6, limit=120)
        except TRANSIENT_NET_ERRORS as net_err:
            mlog.warning("%-15s Сетевой тайм-аут при загрузке 1h свечей (exit check): %s", pair_u, net_err)
            return cached
        except Exception as exc:
            mlog.error("%-15s Break get 1h KLINES (exit check): %s", pair_u, exc)
            return cached
        if k1h is None:
            return cached

        ctx = self._build_exit_1h_context(k1h)
        with self.state_lock:
            self._exit_1h_cache[pair_u] = ctx
        return ctx

    def _bg_refresh_exit_1h_context(self, pair_u):
        try:
            self._get_exit_1h_context(pair_u, force_refresh=True, allow_network=True)
        finally:
            with self.state_lock:
                self._exit_1h_refreshing.discard(pair_u)

    def _fetch_closed_5m_klines(self, pair, limit=20):
        """Загружает строго закрытые 5m-свечи Binance Spot (0% look-ahead по формирующейся свече)."""
        pair_u = str(pair).upper()
        req_n = max(16, int(limit))
        if hasattr(self.gateway, "fetch_closed_5m_klines"):
            return self.gateway.fetch_closed_5m_klines(pair_u, limit=req_n)
        client = getattr(self.gateway, "spot", None) or getattr(self.gateway, "client", None) or spot
        if client is None:
            return None
        try:
            raw = client.klines(symbol=pair_u, interval=TIMEFRAME3, limit=req_n + 2)
        except TRANSIENT_NET_ERRORS as net_err:
            mlog.warning("%-15s Сетевой тайм-аут при загрузке 5m свечей (B_T1_BLOWOFF): %s", pair_u, net_err)
            return None
        except Exception as exc:
            mlog.warning("%-15s Ошибка загрузки 5m свечей (B_T1_BLOWOFF): %s", pair_u, exc)
            return None
        if not raw:
            return None
        now_ms = int(time.time() * 1000)
        rows = []
        for row in raw:
            if not isinstance(row, (list, tuple)) or len(row) < 8:
                continue
            ot = int(row[0])
            if ot + 300_000 <= now_ms - 1000:
                rows.append((ot, float(row[2]), float(row[3]), float(row[4]), float(row[5]), float(row[7])))
        if not rows:
            return None
        rows.sort(key=lambda x: x[0])
        dedup = {}
        for ot, hi, lo, cl, vol, qvol in rows:
            dedup[ot] = (hi, lo, cl, vol, qvol)
        ots = sorted(dedup.keys())[-req_n:]
        return {
            "open_times": np.array(ots, dtype=np.int64),
            "highs": np.array([dedup[t][0] for t in ots], dtype=np.float64),
            "lows": np.array([dedup[t][1] for t in ots], dtype=np.float64),
            "closes": np.array([dedup[t][2] for t in ots], dtype=np.float64),
            "volume": np.array([dedup[t][3] for t in ots], dtype=np.float64),
            "quote_vol": np.array([dedup[t][4] for t in ots], dtype=np.float64),
        }

    def _fetch_signal_closed_5m_klines(self, pair, expected_1h_open_ms, limit=76):
        """Загружает закрытые 5m-свечи Binance Spot строго до закрытия сигнального часа (0% look-ahead)."""
        req_n = max(16, int(limit))
        k5 = self._fetch_closed_5m_klines(pair, limit=req_n + 4)
        if not k5 or len(k5.get("open_times", ())) == 0:
            return None
        max_5m_open_ms = int(expected_1h_open_ms) + 3_300_000
        ot = np.asarray(k5["open_times"], dtype=np.int64)
        mask = ot <= max_5m_open_ms
        if not np.any(mask):
            return None
        return {k: np.asarray(v)[mask][-req_n:] for k, v in k5.items()}

    def _recover_missing_trade_meta(self, pair_u, b_price, bid_price, b_created, ctx_1h):
        """Аварийное восстановление метаданных для ордера, найденного в БД без записи в trade_meta."""
        buy_ms = int(float(b_created) * 1000.0)
        ot_arr = ctx_1h.get("open_times")
        atr_arr = ctx_1h.get("atr1h_arr")
        cur_atr_1h = float(ctx_1h["cur_atr_1h"])
        if ot_arr is not None and atr_arr is not None and len(ot_arr) > 0:
            pos_arr = np.flatnonzero(ot_arr <= buy_ms)
            idx_e = int(pos_arr[-1]) if len(pos_arr) > 0 else len(atr_arr) - 1
            rec_atr = float(atr_arr[idx_e]) if np.isfinite(atr_arr[idx_e]) and atr_arr[idx_e] > 0 else cur_atr_1h
            rec_1h_ms = int(ot_arr[idx_e])
        else:
            rec_atr = cur_atr_1h
            rec_1h_ms = int(ctx_1h["last_1h_open_ms"])

        entry_atr_1h = rec_atr if (np.isfinite(rec_atr) and rec_atr > 0.0) else float(b_price * 0.025)
        mlog.warning(
            "%-15s Метаданные не найдены в SQLite trade_meta — аварийное восстановление как ENG-A (ATR1h=%.6g).",
            pair_u,
            entry_atr_1h,
        )
        meta = {
            "engine": "A",
            "entry_atr_1h": entry_atr_1h,
            "entry_1h_open_ms": rec_1h_ms,
            "fill_ts": float(b_created),
            "max_price": max(float(b_price), float(bid_price)),
            "min_price": min(float(b_price), float(bid_price)),
            "stop_price": float(b_price - float(self.cfg["SL_ATR_1H_MULT"]) * entry_atr_1h),
            "be_locked": False,
            "trail_active": False,
            "climax_armed": False,
        }
        return self.store.upsert_trade_meta(pair_u, meta)

    def _evaluate_open_position_tick(self, pair, bid_price, b_price, b_created, p_change, ctx_1h, from_ws=False, log_status=True):
        """Единая точка оценки выхода для Engine A и Engine B (вызывается из 60с цикла и WS)."""
        pair_u = str(pair).upper()
        if self.gateway.is_pair_restricted(pair_u) or b_price <= 0.0 or bid_price <= 0.0 or ctx_1h is None:
            return 0, ""

        cfg = self.cfg
        cur_atr_1h = float(ctx_1h["cur_atr_1h"])
        cur_ema20_1h = float(ctx_1h["cur_ema20_1h"])
        last_1h_open_ms = int(ctx_1h["last_1h_open_ms"])
        last_bar_is_climax = bool(ctx_1h["last_bar_is_climax"])
        save_interval = max(1.0, float(cfg.get("WS_STATE_SAVE_INTERVAL_SEC", 5.0)))

        meta = self.store.get_trade_meta(pair_u)
        if meta is None:
            meta = self._recover_missing_trade_meta(pair_u, b_price, bid_price, b_created, ctx_1h)

        engine = str(meta.get("engine", "A")).upper()
        eff_buy_ts = float(meta.get("fill_ts", b_created))
        entry_1h_ms = int(meta.get("entry_1h_open_ms", 0))
        entry_atr_1h = float(meta.get("entry_atr_1h", 0.0))
        if entry_atr_1h <= 0.0:
            entry_atr_1h = cur_atr_1h if cur_atr_1h > 0.0 else float(b_price * 0.025)
            meta["entry_atr_1h"] = entry_atr_1h
            self.store.upsert_trade_meta(pair_u, meta)

        prev_max_price = float(meta.get("max_price", b_price))
        max_price = max(prev_max_price, float(bid_price))
        min_price = min(float(meta.get("min_price", b_price)), float(bid_price))
        sl_def_m = float(cfg["B_SL_ATR_1H_MULT"]) if engine == "B" else float(cfg["SL_ATR_1H_MULT"])
        state_stop = float(meta.get("stop_price", b_price - sl_def_m * entry_atr_1h))
        state_be = bool(meta.get("be_locked", False))
        state_trail = bool(meta.get("trail_active", False))
        state_climax = bool(meta.get("climax_armed", False))

        hold_hours = max(0.0, (time.time() - eff_buy_ts) / 3600.0)

        if engine == "B":
            post_entry_bar = (last_1h_open_ms > entry_1h_ms) if entry_1h_ms > 0 else (hold_hours >= 1.0)
            sell_signal, exit_code, exit_details, _, new_stop, new_peak, new_be, new_trail, new_climax = evaluate_position_exit_b_step(
                entry_price=float(b_price),
                current_bid=float(bid_price),
                entry_atr_1h=entry_atr_1h,
                cur_atr_1h=cur_atr_1h,
                hold_hours=hold_hours,
                state_stop_price=state_stop,
                state_peak_price=prev_max_price,
                state_be_locked=state_be,
                state_trail_active=state_trail,
                fee_pct=float(FEE),
                slip_in=0.0008,
                bar_open=float(bid_price),
                bar_low=float(bid_price),
                bar_high=float(bid_price),
                cfg=cfg,
                is_climax_1h=bool(post_entry_bar and last_bar_is_climax),
                state_climax_armed=state_climax,
                return_climax=True,
            )
            merged = self.store.merge_trade_meta_tick(
                pair_u,
                new_stop=new_stop,
                new_peak=max(new_peak, max_price),
                new_min=min_price,
                new_be=new_be,
                new_trail=new_trail,
                new_climax=new_climax,
                from_ws=from_ws,
                save_interval_sec=save_interval,
            )
        else:
            sell_signal, exit_code, exit_details, _, new_stop, new_peak, new_be = evaluate_position_exit_a_step(
                entry_price=float(b_price),
                current_bid=float(bid_price),
                entry_atr_1h=entry_atr_1h,
                ema20_1h_closed=cur_ema20_1h,
                hold_hours=hold_hours,
                state_stop_price=state_stop,
                state_peak_price=prev_max_price,
                state_be_locked=state_be,
                fee_pct=float(FEE),
                slip_in=0.0008,
                bar_open=float(bid_price),
                bar_low=float(bid_price),
                bar_high=float(bid_price),
                cfg=cfg,
            )
            a_be_exact = float(b_price) * (1.0 + float(FEE) / 100.0 + 2.0 * 0.0008)
            a_be_floor = a_be_exact + max(0.0, float(cfg.get("A_LATE_BE_FLOOR_R", 0.15))) * float(cfg["SL_ATR_1H_MULT"]) * entry_atr_1h
            new_a_trail = bool(
                state_trail
                or (
                    bool(new_be)
                    and bool(cfg.get("A_POST_BE_TRAIL_ENABLE", True))
                    and float(new_stop) > a_be_floor + 1e-12
                )
            )
            merged = self.store.merge_trade_meta_tick(
                pair_u,
                new_stop=new_stop,
                new_peak=max(new_peak, max_price),
                new_min=min_price,
                new_be=new_be,
                new_trail=new_a_trail,
                from_ws=from_ws,
                save_interval_sec=save_interval,
            )

        final_meta = merged["meta"] if merged else meta
        eff_peak_px = max(float(final_meta["max_price"]), max_price)
        if (
            engine == "B"
            and not sell_signal
            and not from_ws
            and bool(cfg.get("B_T1_VWAP_ENABLE", True))
            and hold_hours >= float(cfg.get("B_T1_VWAP_OBS_HOURS", 0.166)) - 1e-9
        ):
            sl_mult_b = float(cfg.get("B_SL_ATR_1H_MULT", 2.30))
            unit_risk_pct = max(100.0 * sl_mult_b * entry_atr_1h / max(float(b_price), 1e-12), float(FEE) * 1.5)
            fric_pct = float(FEE) + 200.0 * 0.0008
            cur_net_est = 100.0 * (float(bid_price) - float(b_price)) / max(float(b_price), 1e-12) - fric_pct
            mfe_r_est = max(0.0, 100.0 * (eff_peak_px - float(b_price)) / max(float(b_price), 1e-12) - fric_pct) / max(unit_risk_pct, 1e-8)
            if cur_net_est > 0.0 and mfe_r_est >= float(cfg.get("B_T1_VWAP_MIN_MFE_R", 4.00)):
                t1_win = int(cfg.get("B_T1_VWAP_WIN_5M", 24))
                t1_atr_p = int(cfg.get("B_T1_VWAP_ATR_PERIOD", 14))
                req_5m = max(96, t1_win + t1_atr_p + 24)
                k5 = self._fetch_closed_5m_klines(pair_u, limit=req_5m)
                if k5 is not None and len(k5["closes"]) >= max(t1_win + 1, t1_atr_p + 1) and "lows" in k5 and "volume" in k5 and "quote_vol" in k5:
                    last_5m_ot = int(k5["open_times"][-1])
                    with self.state_lock:
                        prev_chk_ot = int(self._t1_vwap_5m_last_checked_ts.get(pair_u, 0))
                    if last_5m_ot > prev_chk_ot and (last_5m_ot + 300_000) > int(eff_buy_ts * 1000.0):
                        with self.state_lock:
                            self._t1_vwap_5m_last_checked_ts[pair_u] = last_5m_ot
                            btc_cached = self._btc_5m_cache
                        if btc_cached is not None and int(btc_cached[0]) >= last_5m_ot:
                            btc_k5 = btc_cached[1]
                        else:
                            btc_k5 = self._fetch_closed_5m_klines("BTCUSDT", limit=req_5m)
                            if btc_k5 is not None and len(btc_k5["open_times"]) > 0:
                                with self.state_lock:
                                    self._btc_5m_cache = (int(btc_k5["open_times"][-1]), btc_k5)
                        if btc_k5 is not None and len(btc_k5["closes"]) > 1:
                            rs24_arr, vw24_arr = compute_t1_vwap_5m_series(
                                k5["open_times"], k5["highs"], k5["lows"], k5["closes"],
                                k5["volume"], k5["quote_vol"],
                                btc_k5["open_times"], btc_k5["closes"],
                                win_n=t1_win, atr_period=t1_atr_p,
                            )
                            t1_hit, t1_rs24, t1_vwz, t1_mfe_r = evaluate_b_t1_vwap_5m_exit(
                                entry_price=float(b_price),
                                cur_peak=max(eff_peak_px, float(k5["highs"][-1])),
                                bar_close_5m=float(k5["closes"][-1]),
                                entry_atr_1h=entry_atr_1h,
                                hold_hours=hold_hours,
                                rs_btc_24_atr=rs24_arr[-1],
                                vwap_24_z=vw24_arr[-1],
                                fee_pct=float(FEE),
                                slip_in=0.0008,
                                cfg=cfg,
                            )
                            if t1_hit:
                                sell_signal = True
                                exit_code = "B_T1_BLOWOFF"
                                exit_details = (
                                    f"RS24={t1_rs24:.2f}>={float(cfg.get('B_T1_VWAP_RS_BTC_24_MIN', 5.80)):.1f} "
                                    f"VWAPz={t1_vwz:.2f}>={float(cfg.get('B_T1_VWAP_24_Z_MIN', 3.00)):.1f} MFE={t1_mfe_r:.2f}R"
                                )

        p_hi = 100.0 * (eff_peak_px / b_price - 1.0) - float(FEE)
        p_lo = 100.0 * (min(float(final_meta["min_price"]), min_price) / b_price - 1.0) - float(FEE)

        if log_status:
            if engine == "B":
                reason = f"--SELL.--EXIT.[{exit_code}:{exit_details}]" if sell_signal else f"({exit_details})"
                clog.info(
                    "[ENG-B] %s %+6.2f%% (%+5.1f/%+5.1f%%) Hold=%4.1fh ATR1h=%.2f%% %s",
                    pair_u.rjust(13),
                    p_change,
                    p_hi,
                    p_lo,
                    hold_hours,
                    entry_atr_1h / max(b_price, 1e-12) * 100.0,
                    reason,
                )
            else:
                cap_lvl = b_price + float(cfg["TP_ATR_1H_CAP"]) * entry_atr_1h
                if bool(cfg.get("A_KEEP_EMA20_TP", False)) and cur_ema20_1h > b_price * (1.0 + float(cfg["MIN_TP_NET_BUFFER_PCT"]) / 100.0):
                    tp_lvl = min(cur_ema20_1h, cap_lvl)
                else:
                    tp_lvl = cap_lvl
                a_tag = "[TR]" if final_meta.get("trail_active") else ("[BE]" if final_meta.get("be_locked") else "")
                reason = f"--SELL.--EXIT.[{exit_code}:{exit_details}]" if sell_signal else a_tag
                clog.info(
                    "[ENG-A] %s %+6.2f%% (%+5.1f/%+5.1f%%) Hold=%4.1fh ATR1h=%.2f%% SL=%.6g TP=%.6g %s",
                    pair_u.rjust(13),
                    p_change,
                    p_hi,
                    p_lo,
                    hold_hours,
                    entry_atr_1h / max(b_price, 1e-12) * 100.0,
                    float(final_meta["stop_price"]),
                    tp_lvl,
                    reason,
                )
        elif from_ws and merged and merged["flag_flip"]:
            if engine == "B":
                clog.info(
                    "[WS-STATE][ENG-B] %s %+6.2f%% | BE=%s TRAIL=%s CLIMAX=%s SL=%.6g",
                    pair_u.rjust(13),
                    p_change,
                    final_meta["be_locked"],
                    final_meta["trail_active"],
                    final_meta["climax_armed"],
                    float(final_meta["stop_price"]),
                )
            else:
                clog.info(
                    "[WS-STATE][ENG-A] %s %+6.2f%% | BE=%s TRAIL=%s SL=%.6g",
                    pair_u.rjust(13),
                    p_change,
                    final_meta["be_locked"],
                    final_meta.get("trail_active", False),
                    float(final_meta["stop_price"]),
                )

        if sell_signal:
            decision = min(-1, int(POINTS_TO_EXIT))
            message = f"% ({p_hi:+.1f}/{p_lo:+.1f}) Hold: {hold_hours:.1f}h --SELL.--EXIT.[{exit_code}:{exit_details}]"
            return decision, message
        return 0, ""

    def calc_decision(self, pair, bid_price, b_price=0.0, b_created=0.0, p_change=0.0):
        """Ежеминутная оценка открытой позиции (REST-путь)."""
        if self.gateway.is_pair_restricted(pair) or b_price <= 0.0:
            return 0, ""
        ctx_1h = self._get_exit_1h_context(pair, force_refresh=False, allow_network=True)
        if ctx_1h is None:
            return 0, ""
        return self._evaluate_open_position_tick(
            pair=pair,
            bid_price=float(bid_price),
            b_price=float(b_price),
            b_created=float(b_created),
            p_change=float(p_change),
            ctx_1h=ctx_1h,
            from_ws=False,
            log_status=True,
        )

    # =====================================================================
    # WEBSOCKET @bookTicker: ПОДПИСКИ И МГНОВЕННАЯ РЕАКЦИЯ НА ТИК
    # =====================================================================

    def _push_ws_subscriptions_from_map(self):
        """Немедленно синхронизирует BookTickerExitStream с текущим self._ws_positions (фикс Бага #6)."""
        if not bool(self.cfg.get("WS_EXIT_ENABLE", True)):
            self.ws_exit_mgr.sync_symbols([])
            return
        with self.state_lock:
            syms = set(self._ws_positions.keys())
        if any(s.endswith("BTC") for s in syms):
            syms.add("BTCUSDT")
        self.ws_exit_mgr.sync_symbols(syms)

    def _sync_ws_exit_subscriptions(self, btcusdt=0.0):
        """Синхронизирует WebSocket-подписки со списком верифицированных открытых позиций из SQLite."""
        if not bool(self.cfg.get("WS_EXIT_ENABLE", True)):
            self.ws_exit_mgr.sync_symbols([])
            return
        if btcusdt and float(btcusdt) > 0.0:
            self._ws_btcusdt_bid = float(btcusdt)
        try:
            open_orders = self.store.get_open_orders()
        except Exception as db_err:
            mlog.debug("[WS-EXIT] Не удалось прочитать open_orders для синхронизации подписок: %s", db_err)
            return

        new_pos_map = {}
        for oid, fld in open_orders.items():
            if fld["order_type"] != "buy" or not fld["buy_verified"]:
                continue
            sym_u = str(fld["order_pair"]).upper()
            b_px = float(fld["buy_price"])
            if b_px <= 0.0:
                continue
            new_pos_map[sym_u] = {
                "order_id": str(oid),
                "pair": sym_u,
                "buy_price": b_px,
                "buy_created": float(fld["buy_created"]),
            }

        for sym_u in list(new_pos_map.keys()):
            with self.state_lock:
                has_ctx = sym_u in self._exit_1h_cache
            if not has_ctx:
                self._get_exit_1h_context(sym_u, force_refresh=False, allow_network=True)

        with self.state_lock:
            self._ws_positions = new_pos_map
            for stale_sym in list(self._exit_1h_cache.keys()):
                if stale_sym not in new_pos_map:
                    self._exit_1h_cache.pop(stale_sym, None)
                    self._ws_last_eval_ts.pop(stale_sym, None)
                    self._t1_vwap_5m_last_checked_ts.pop(stale_sym, None)

        self._push_ws_subscriptions_from_map()

    def _on_ws_book_ticker(self, symbol, bid_price, _ask_price):
        """Hot-path обработчик тика @bookTicker (строго в RAM, 0 блокирующих REST-запросов)."""
        sym_u = str(symbol).upper()
        if sym_u == "BTCUSDT":
            if bid_price > 0.0:
                self._ws_btcusdt_bid = float(bid_price)
            return
        if not bool(self.cfg.get("WS_EXIT_ENABLE", True)):
            return

        now_ts = time.time()
        throttle = max(0.05, float(self.cfg.get("WS_EXIT_THROTTLE_SEC", 0.25)))
        with self.state_lock:
            pos = self._ws_positions.get(sym_u)
            if pos is None:
                return
            oid = pos["order_id"]
            if oid in self._ws_closing_orders:
                return
            if (now_ts - float(self._ws_last_eval_ts.get(sym_u, 0.0))) < throttle:
                return
            self._ws_last_eval_ts[sym_u] = now_ts
            pos_snap = dict(pos)

        ctx_1h = self._get_exit_1h_context(sym_u, force_refresh=False, allow_network=False)
        if ctx_1h is None:
            return

        buy_price = float(pos_snap["buy_price"])
        if buy_price <= 0.0:
            return
        price_change = 100.0 * (float(bid_price) / buy_price - 1.0) - float(FEE)
        decision, message = self._evaluate_open_position_tick(
            pair=sym_u,
            bid_price=float(bid_price),
            b_price=buy_price,
            b_created=float(pos_snap["buy_created"]),
            p_change=price_change,
            ctx_1h=ctx_1h,
            from_ws=True,
            log_status=False,
        )
        if decision < 0 and decision <= POINTS_TO_EXIT:
            with self.state_lock:
                if oid in self._ws_closing_orders:
                    return
                self._ws_closing_orders.add(oid)
            threading.Thread(
                target=self._execute_instant_ws_sell,
                args=(pos_snap, float(bid_price), float(price_change), str(message)),
                name=f"ws-sell-{sym_u}",
                daemon=True,
            ).start()

    # =====================================================================
    # ЕДИНОЕ ЗАКРЫТИЕ ПОЗИЦИИ (ЛИКВИДАЦИЯ ДУБЛЯ МЕЖДУ WS И 60С REST)
    # =====================================================================

    def _close_position_locked(
        self,
        order_id,
        orig_pair,
        buy_price,
        trigger_bid,
        price_change,
        message,
        btcusdt,
        source="REST",
        got_qty_override=None,
        spot_free_cache=None,
        account_balances=None,
    ):
        """
        Единый атомарный путь закрытия позиции для WS и REST (устраняет Баги #1, #6 и #8):
          - Работает строго под self.order_lock + перепроверка статуса ордера в SQLite.
          - Обрабатывает нулевой баланс, пылевой остаток (<50% min_notional), опциональный кросс-выход,
            создание MARKET SELL, атомарную фиксацию в SQLite WAL (включая alt-pair cooldown!),
            обновление no_usdt/no_btc, уведомление Telegram и мгновенную синхронизацию WS-подписок.
        Возвращает: "SOLD" | "REMOVED" | "ALREADY_CLOSED" | "SKIPPED".
        """
        cfg = self.cfg
        orig_u = str(orig_pair).upper()
        exec_sym = orig_u
        tag_prefix = "[WS-EXIT] " if source == "WS" else ""

        with self.order_lock:
            open_now = self.store.get_open_orders()
            fld = open_now.get(str(order_id))
            if fld is None or fld["order_type"] != "buy":
                return "ALREADY_CLOSED"
            if source == "WS" and not fld["buy_verified"]:
                return "ALREADY_CLOSED"

            eff_buy_price = float(fld["buy_price"]) if float(fld["buy_price"]) > 0.0 else float(buy_price)
            base_sym, quote_sym = split_symbol(orig_u)
            if quote_sym == "BTC":
                if btcusdt <= 0.0:
                    return "SKIPPED"
                ch_rate, ex_rate = 1.0 / btcusdt, btcusdt
            elif quote_sym == "USDT":
                ch_rate, ex_rate = btcusdt, 1.0
            else:
                return "SKIPPED"

            if got_qty_override is not None:
                got_qty = float(got_qty_override)
            elif spot_free_cache is not None:
                got_qty = float(spot_free_cache.get(base_sym, 0.0))
            else:
                got_qty = self.gateway.get_free_balance(base_sym)

            if got_qty <= 0.0:
                tlog.info("%s%-15s No balance for %s, order %s removed from DB.", tag_prefix, orig_u, base_sym, order_id)
                self.store.remove_order_and_meta(order_id, orig_u)
                with self.state_lock:
                    self._ws_positions.pop(orig_u, None)
                    self._t1_vwap_5m_last_checked_ts.pop(orig_u, None)
                self._push_ws_subscriptions_from_map()
                self._ws_wake_event.set()
                return "REMOVED"

            pair_changed = False
            alt_rate = 0.0
            eff_price_change = float(price_change)
            if cfg.get("ALLOW_CROSS_QUOTE_EXIT", False) and (cfg.get("AUTO_BALANCE_MODE", True) or not cfg.get("USDT_ONLY", True)):
                alt_sym = calc_alt_pair(orig_u)
                if alt_sym:
                    try:
                        alt_rate, _ = self.gateway.get_book_ticker(alt_sym)
                    except Exception:
                        alt_rate = 0.0
                if alt_rate > 0.0 and eff_buy_price > 0.0:
                    alt_p_change = 100.0 * (alt_rate * ch_rate / eff_buy_price - 1.0) - float(FEE)
                    if alt_p_change > eff_price_change:
                        tlog.info("%s>>> Арбитражный выход выгоднее! Смена пары %s -> %s", tag_prefix, orig_u, alt_sym)
                        eff_price_change = alt_p_change
                        exec_sym = alt_sym
                        pair_changed = True

            precision, step_size, min_notional, pair_q, _, _, _ = self.gateway.pair_limits(exec_sym)
            if pair_changed:
                final_bid_price = alt_rate
            elif source == "WS":
                final_bid_price = float(trigger_bid)
            else:
                try:
                    final_bid_price, _ = self.gateway.get_book_ticker(exec_sym)
                except Exception:
                    final_bid_price = float(trigger_bid)

            sell_qty = adjust_to_step(got_qty, step_size)
            got_notional = float(final_bid_price * sell_qty)
            if sell_qty <= 0.0 or got_notional < min_notional:
                if sell_qty <= 0.0 or got_notional < min_notional * 0.50:
                    tlog.warning(
                        "%s%-15s Пылевой остаток ниже 50%% лимита (%f < %f %s). Удаляем ордер из БД.",
                        tag_prefix,
                        exec_sym,
                        got_notional,
                        min_notional,
                        pair_q,
                    )
                    self.store.remove_order_and_meta(order_id, orig_u, exec_sym)
                    with self.state_lock:
                        self._ws_positions.pop(orig_u, None)
                        self._t1_vwap_5m_last_checked_ts.pop(orig_u, None)
                    self._push_ws_subscriptions_from_map()
                    self._ws_wake_event.set()
                    return "REMOVED"
                tlog.warning(
                    "%s%-15s Объем продажи временно ниже лимита (%f < %f %s). Пропуск.",
                    tag_prefix,
                    exec_sym,
                    got_notional,
                    min_notional,
                    pair_q,
                )
                return "SKIPPED"

            new_order, avg_rate = self.gateway.make_order(exec_sym, "SELL", "MARKET", sell_qty, precision, step_size)
            if not (new_order and "orderId" in new_order):
                return "SKIPPED"

            if spot_free_cache is not None:
                spot_free_cache[base_sym] = max(0.0, spot_free_cache.get(base_sym, 0.0) - sell_qty)

            sell_exec_qty = float(new_order.get("executedQty", 0.0))
            is_sell_filled = (new_order.get("status") == "FILLED" and sell_exec_qty > 0.0 and avg_rate > 0.0)
            sell_fill_price = avg_rate if avg_rate > 0.0 else final_bid_price
            db_sell_price = (sell_fill_price * ch_rate) if pair_changed else sell_fill_price
            realized_pct = (
                100.0 * (db_sell_price / eff_buy_price - 1.0) - float(FEE)
                if (db_sell_price > 0.0 and eff_buy_price > 0.0)
                else eff_price_change
            )

            recorded, meta_closed = self.store.record_sell_order_atomic(
                buy_order_id=order_id,
                sell_order_id=new_order["orderId"],
                orig_pair=orig_u,
                exec_pair=exec_sym,
                sell_qty=sell_qty,
                db_sell_price=db_sell_price,
                is_sell_filled=is_sell_filled,
                realized_pct=realized_pct,
                cooldown_a_sec=float(cfg.get("COOLDOWN_SEC", 3600.0)),
                cooldown_b_sec=resolve_engine_b_cooldown_sec(message, cfg=cfg),
            )
            if not recorded:
                return "ALREADY_CLOSED"

            with self.state_lock:
                self._ws_positions.pop(orig_u, None)
                self._t1_vwap_5m_last_checked_ts.pop(orig_u, None)
            self._push_ws_subscriptions_from_map()

            eng_closed = str(meta_closed.get("engine", "A")).upper()
            exec_notional = float(sell_fill_price * sell_qty) if sell_fill_price > 0.0 else got_notional
            sell_usdt = float(exec_notional if exec_sym.endswith("USDT") else exec_notional * btcusdt)
            est_pnl_usdt = (
                float(ex_rate * sell_qty * ((db_sell_price - eff_buy_price) - (float(FEE) / 100.0) * db_sell_price))
                if (db_sell_price > 0.0 and eff_buy_price > 0.0)
                else 0.0
            )
            sell_icon = "✅" if realized_pct >= 0.0 else "🔴"
            ws_lbl = "⚡SELL [WS|" if source == "WS" else "SELL ["
            tg_sell_msg = (
                f"{sell_icon} {ws_lbl}ENG-{eng_closed}] {exec_sym} ({realized_pct:+.2f}% | {est_pnl_usdt:+.2f}$)\n"
                f"Вход: {eff_buy_price:.6g} -> Выход: {db_sell_price:.6g} | Сумма: ${sell_usdt:.2f}\n"
                f"{message.lstrip('% ').strip()}"
            )
            self._send_trade_telegram(tg_sell_msg)
            log_pfx = f"[WS-EXIT][ENG-{eng_closed}]" if source == "WS" else f"[ENG-{eng_closed}]"
            tlog.info("%s %-15s Profit=%+6.2f%s", log_pfx, exec_sym, realized_pct, message)

            if exec_sym.endswith("BTC"):
                if account_balances is not None:
                    account_balances[base_sym] = max(0.0, account_balances.get(base_sym, 0.0) - exec_notional * btcusdt)
                    account_balances["BTC"] = account_balances.get("BTC", 0.0) + exec_notional * btcusdt
                reset_thr_btc = self.last_min_cash_btc_usdt if cfg.get("DYNAMIC_EQUITY_SIZING", True) else float(USD_ORDER_SIZE)
                if exec_notional * btcusdt >= reset_thr_btc or (account_balances is not None and account_balances.get("BTC", 0.0) >= reset_thr_btc):
                    self.no_btc = False
            elif exec_sym.endswith("USDT"):
                if account_balances is not None:
                    account_balances[base_sym] = max(0.0, account_balances.get(base_sym, 0.0) - exec_notional)
                    account_balances["USDT"] = account_balances.get("USDT", 0.0) + exec_notional
                reset_thr = self.last_min_cash_usdt if cfg.get("DYNAMIC_EQUITY_SIZING", True) else float(USD_ORDER_SIZE)
                if exec_notional >= reset_thr or (account_balances is not None and account_balances.get("USDT", 0.0) >= reset_thr):
                    self.no_usdt = False

            if source == "WS":
                self._ws_wake_event.set()
            return "SOLD"

    def _execute_instant_ws_sell(self, pos_snap, trigger_bid, trigger_p_change, message):
        """Фоновая обертка WS-закрытия поверх единого _close_position_locked()."""
        order_id = pos_snap["order_id"]
        orig_sym = str(pos_snap["pair"]).upper()
        btcusdt = float(self._ws_btcusdt_bid)
        if btcusdt <= 0.0:
            try:
                btcusdt, _ = self.gateway.get_book_ticker("BTCUSDT")
                self._ws_btcusdt_bid = btcusdt
            except Exception:
                btcusdt = 0.0
        try:
            self._close_position_locked(
                order_id=order_id,
                orig_pair=orig_sym,
                buy_price=float(pos_snap["buy_price"]),
                trigger_bid=float(trigger_bid),
                price_change=float(trigger_p_change),
                message=str(message),
                btcusdt=btcusdt,
                source="WS",
            )
        except TRANSIENT_NET_ERRORS as net_err:
            mlog.warning("[WS-EXIT] Сетевой тайм-аут при закрытии %s (подхватит 60с REST): %s", orig_sym, net_err)
        except Exception as exc:
            mlog.error("[WS-EXIT] Ошибка закрытия %s (подхватит 60с REST): %s", orig_sym, exc, exc_info=True)
        finally:
            with self.state_lock:
                self._ws_closing_orders.discard(order_id)

    # =====================================================================
    # ПОКУПКА КАНДИДАТА, ПОПОЛНЕНИЕ BNB И ЧАСОВОЙ СКАНЕР A + B
    # =====================================================================

    def _execute_buy_candidate(
        self,
        cand,
        engine_tag,
        btcusdt,
        total_equity_usdt=0.0,
        btc_bull_regime=True,
        alloc_pct_override=None,
        min_cash_usdt_override=None,
        alt_breadth_ema50=None,
        os_pct=None,
        bocpd_cp_prob=None,
    ):
        """
        Исполняет покупку 100% слота в выбранном валютном пуле (USDT или BTC).
        Атомарно фиксирует BUY-ордер + trade_meta внутри order_lock (устраняет Баги #2 и #5).
        """
        pair_name = str(cand["pair"]).upper()
        cfg = self.cfg
        try:
            precision, step_size, min_notional, pair_q, _, price_precision, tick_size = self.gateway.pair_limits(pair_name)
            auto_mode = bool(cfg.get("AUTO_BALANCE_MODE", True))
            btc_allowed = bool(cfg.get("ALLOW_BTC_QUOTE_TRADING", True)) if auto_mode else (not bool(cfg.get("USDT_ONLY", True)))
            if pair_q not in ("USDT", "BTC"):
                return False
            if pair_q == "BTC" and not btc_allowed:
                return False
            if (pair_q == "USDT" and self.no_usdt) or (pair_q == "BTC" and self.no_btc):
                return False

            bid_price, ask_price = self.gateway.get_book_ticker(pair_name)
            if bid_price <= 0.0 or ask_price <= 0.0:
                return False
            spread_pct = (ask_price - bid_price) / bid_price * 100.0
            if spread_pct > float(cfg["MAX_ORDERBOOK_SPREAD_PCT"]):
                tlog.info("%-15s Пропуск входа [%s]: широкий спред %.2f%% > %.2f%%", pair_name, engine_tag, spread_pct, cfg["MAX_ORDERBOOK_SPREAD_PCT"])
                return False

            with self.order_lock:
                raw_free_q = self.gateway.get_free_balance(pair_q)
                btc_reserve = max(0.0, float(cfg.get("BTC_RESERVE_BTC", 0.0))) if pair_q == "BTC" else 0.0
                free_q_balance = max(0.0, raw_free_q - btc_reserve)

                bear_scale = float(cfg.get("B_BTC_BEAR_SCALE", 1.00)) if (engine_tag == "B" and not btc_bull_regime) else 1.0
                alt_br_scale = calc_alt_breadth_scale(alt_breadth_ema50, cfg=cfg) if engine_tag == "B" else 1.0
                bocpd_scale = calc_bocpd_scale(bocpd_cp_prob, cfg=cfg) if engine_tag == "B" else 1.0
                min_ord_usdt = float(cfg.get("MIN_ORDER_USDT", 6.0))
                if min_cash_usdt_override is not None and float(min_cash_usdt_override) > 0.0:
                    min_usdt_floor = float(min_cash_usdt_override)
                else:
                    min_usdt_floor = max(min_ord_usdt, float(total_equity_usdt) * float(cfg.get("MIN_ALLOC_EQUITY_PCT", 0.05)))

                alloc_pct = 0.0
                vc_details = None
                if cfg.get("DYNAMIC_EQUITY_SIZING", True) and total_equity_usdt > 0.0:
                    base_alloc = (
                        float(alloc_pct_override)
                        if (alloc_pct_override is not None and float(alloc_pct_override) > 0.0)
                        else (float(cfg["B_ALLOC_PCT"]) if engine_tag == "B" else float(cfg["A_ALLOC_PCT"]))
                    )
                    if engine_tag == "B":
                        vc_details = calc_engine_b_volcap_details(
                            base_alloc_pct=base_alloc,
                            natr1h_pct=cand.get("natr1h_pct", 0.0),
                            cfg=cfg,
                            btc_bull_regime=btc_bull_regime,
                            vol_regime_6h=cand.get("vol_regime_6h", None),
                            ret6h_atr=cand.get("ret6h_atr", None),
                            tb_share_6h=cand.get("tb_share_6h", None),
                            funding_rate_pct=cand.get("funding_rate_pct", None),
                            alt_breadth_ema50=alt_breadth_ema50,
                            bocpd_cp_prob=bocpd_cp_prob,
                            vol_time_ent=cand.get("vol_time_ent", None),
                            mf_dh2=cand.get("mf_dh2", None),
                            jump_zbns=cand.get("jump_zbns", None),
                        )
                        alloc_pct = float(vc_details["alloc_pct"])
                    else:
                        w_os = calc_engine_a_alloc(base_alloc_pct=base_alloc, os_pct=os_pct, cfg=cfg)
                        if base_alloc > float(cfg["A_ALLOC_PCT"]) + 1e-9:
                            alloc_pct = min(1.0, max(w_os, base_alloc))
                        else:
                            alloc_pct = w_os

                    target_usdt = float(total_equity_usdt) * alloc_pct
                    target_q = target_usdt if pair_q == "USDT" else (target_usdt / max(btcusdt, 1e-8))
                    min_q_floor = min_usdt_floor if pair_q == "USDT" else (min_usdt_floor / max(btcusdt, 1e-8))
                    eff_min_q = max(min_notional * 1.02, min_q_floor)
                    spend_sum = min(free_q_balance * 0.995, target_q)
                    if spend_sum < eff_min_q:
                        if free_q_balance * 0.995 < min_q_floor:
                            with self.state_lock:
                                if pair_q == "USDT":
                                    self.no_usdt = True
                                else:
                                    self.no_btc = True
                        tlog.info(
                            "%-15s Пропуск [%s]: сумма %.6g < порога %.6g %s (alloc=%.1f%%, NATR1h=%.2f%%, free=%.6g, poolEq=$%.2f)",
                            pair_name,
                            engine_tag,
                            spend_sum,
                            eff_min_q,
                            pair_q,
                            alloc_pct * 100.0,
                            float(cand.get("natr1h_pct", 0.0)),
                            free_q_balance,
                            total_equity_usdt,
                        )
                        return False
                else:
                    # Статический режим: учитываем и bear_scale, и alt_breadth_scale (фикс Бага #5)
                    base_q = USD_ORDER_SIZE if pair_q == "USDT" else (USD_ORDER_SIZE / max(btcusdt, 1e-8))
                    spend_sum = base_q * bear_scale * alt_br_scale
                    if spend_sum < min_notional:
                        tlog.warning("%-15s Сумма заказа (%s) меньше min_notional (%s). Пропуск.", pair_name, spend_sum, min_notional)
                        return False
                    if free_q_balance < spend_sum:
                        with self.state_lock:
                            if pair_q == "USDT":
                                self.no_usdt = True
                            else:
                                self.no_btc = True
                        tlog.warning("%-15s Недостаточно баланса %s. Требуется: %s, Есть: %s", pair_name, pair_q, spend_sum, free_q_balance)
                        return False

                my_amount = spend_sum / ask_price
                if my_amount <= 0.0:
                    return False

                gap = 100.0 * (ask_price / bid_price - 1.0)
                if gap < GAP_THRESHOLD:
                    new_order, avg_rate = self.gateway.make_order(pair_name, "BUY", "MARKET", my_amount, precision, step_size)
                else:
                    tlog.info("%-15s Gap=%3.1f%% (%s/%s) Try to create limit order", pair_name, gap, ask_price, bid_price)
                    new_order, avg_rate = self.gateway.make_order(
                        pair_name,
                        "BUY",
                        "LIMIT",
                        my_amount,
                        precision,
                        step_size,
                        price_precision=price_precision,
                        tick_size=tick_size,
                    )
                if not (new_order and "orderId" in new_order):
                    return False

                rem_q = free_q_balance - spend_sum
                rem_floor = min_usdt_floor if (cfg.get("DYNAMIC_EQUITY_SIZING", True) and total_equity_usdt > 0.0) else float(USD_ORDER_SIZE)
                if (rem_q if pair_q == "USDT" else rem_q * btcusdt) < rem_floor:
                    with self.state_lock:
                        if pair_q == "USDT":
                            self.no_usdt = True
                        else:
                            self.no_btc = True

                exec_qty_raw = float(new_order.get("executedQty", 0.0))
                is_immediately_filled = (new_order.get("status") == "FILLED" and exec_qty_raw > 0.0 and avg_rate > 0.0)
                recorded_qty = exec_qty_raw if is_immediately_filled else adjust_to_step(my_amount, step_size)
                init_order_price = avg_rate if avg_rate > 0.0 else (bid_price if gap >= GAP_THRESHOLD else ask_price)
                sl_mult = float(cfg["B_SL_ATR_1H_MULT"]) if engine_tag == "B" else float(cfg["SL_ATR_1H_MULT"])
                init_stop = float(init_order_price - sl_mult * float(cand["atr1h"]))

                meta_dict = {
                    "engine": engine_tag,
                    "entry_atr_1h": float(cand["atr1h"]),
                    "entry_1h_open_ms": int(cand.get("entry_1h_open_ms", 0)),
                    "fill_ts": time.time(),
                    "max_price": float(init_order_price),
                    "min_price": float(init_order_price),
                    "stop_price": init_stop,
                    "be_locked": False,
                    "trail_active": False,
                    "climax_armed": False,
                }
                self.store.record_buy_order_atomic(
                    pair=pair_name,
                    order_id=new_order["orderId"],
                    amount=recorded_qty,
                    init_price=init_order_price,
                    meta_dict=meta_dict,
                    is_immediately_filled=is_immediately_filled,
                    avg_rate=avg_rate,
                )

            order_usdt = float(spend_sum if pair_q == "USDT" else spend_sum * btcusdt)
            sl_pct = (init_order_price - init_stop) / max(init_order_price, 1e-12) * 100.0
            quote_sfx = f" ({spend_sum:.6f} BTC)" if pair_q == "BTC" else ""

            if engine_tag == "A":
                a_tp_cap_mult = float(cfg.get("TP_ATR_1H_CAP", 7.00))
                a_tp_cap_px = init_order_price + a_tp_cap_mult * float(cand["atr1h"])
                a_tp_disp = (
                    min(float(cand["ema20_1h"]), a_tp_cap_px)
                    if bool(cfg.get("A_KEEP_EMA20_TP", False))
                    else a_tp_cap_px
                )
                a_tp_lbl = "EMA20" if bool(cfg.get("A_KEEP_EMA20_TP", False)) else f"TP_Cap(+{a_tp_cap_mult:.1f}ATR)"
                tlog.info(
                    "%-15s ++BUY.++ENTER.[ENG-A:CASCADE] Price=%.6g | Upside=%.2f%% (%.2fATR) | NATR1h=%.2f%% | RSI4=%.1f | SL=%.6g | %s=%.6g (EMA20=%.6g)",
                    pair_name,
                    init_order_price,
                    cand["dev_pct"],
                    cand["dev_atr"],
                    cand["natr1h_pct"],
                    cand["rsi4_1h"],
                    init_stop,
                    a_tp_lbl,
                    a_tp_disp,
                    cand["ema20_1h"],
                )
                tg_buy_msg = (
                    f"🟢 BUY [ENG-A: CASCADE | {pair_q}] {pair_name}\n"
                    f"Цена: {init_order_price:.6g} {pair_q} | Сумма: ${order_usdt:.2f}{quote_sfx} (Qty: {recorded_qty:.6g})\n"
                    f"SL: {init_stop:.6g} (-{sl_pct:.2f}%) | {a_tp_lbl}: {a_tp_disp:.6g} (EMA20: {cand['ema20_1h']:.6g})\n"
                    f"Upside: {cand['dev_pct']:.1f}% | RSI4: {cand['rsi4_1h']:.1f} | NATR1h: {cand['natr1h_pct']:.2f}%"
                )
            else:
                reg_lbl = "BULL:1.0x" if btc_bull_regime else f"BEAR:{bear_scale:.2f}x"
                if vc_details is not None and vc_details["risk_cap_eff"] > 0.0:
                    pot_s = f",Pot={vc_details['potential_score']:.2f}" if vc_details["potential_score"] is not None else ""
                    alloc_lbl = f"Alloc={alloc_pct*100.0:.1f}%(RC={vc_details['risk_cap_eff']:.2f}%{pot_s})"
                else:
                    alloc_lbl = f"Alloc={alloc_pct*100.0:.1f}%"
                ab_sfx = (
                    f" | AltBr50={float(alt_breadth_ema50):.1f}%(x{alt_br_scale:.2f})"
                    if (alt_breadth_ema50 is not None and np.isfinite(alt_breadth_ema50))
                    else ""
                )
                if bocpd_cp_prob is not None and np.isfinite(bocpd_cp_prob) and str(cfg.get("B_BOCPD_MODE", "off")).lower() not in ("off", "none", "false", "0"):
                    ab_sfx += f" | BOCPD={float(bocpd_cp_prob):.3f}(x{bocpd_scale:.2f})"
                ve_val_log = cand.get("vol_time_ent", None)
                if ve_val_log is not None and np.isfinite(ve_val_log) and str(cfg.get("B_VOL_ENT_MODE", "off")).lower() not in ("off", "none", "false", "0"):
                    ve_sc_log = float(vc_details["vol_ent_scale"]) if (vc_details is not None and "vol_ent_scale" in vc_details) else calc_vol_time_ent_scale(ve_val_log, cfg=cfg)
                    ab_sfx += f" | VolEnt={float(ve_val_log):.3f}(x{ve_sc_log:.2f})"
                mf_val_log = cand.get("mf_dh2", None)
                if mf_val_log is not None and np.isfinite(mf_val_log) and str(cfg.get("B_MFDFA_MODE", "off")).lower() not in ("off", "none", "false", "0"):
                    mf_sc_log = float(vc_details["mfdfa_scale"]) if (vc_details is not None and "mfdfa_scale" in vc_details) else calc_mfdfa_dh2_scale(mf_val_log, cfg=cfg)
                    ab_sfx += f" | MFDFA={float(mf_val_log):.3f}(x{mf_sc_log:.2f})"
                zb_val_log = cand.get("jump_zbns", None)
                if zb_val_log is not None and np.isfinite(zb_val_log) and str(cfg.get("B_ZBNS_MODE", "off")).lower() not in ("off", "none", "false", "0"):
                    zb_sc_log = float(vc_details["zbns_scale"]) if (vc_details is not None and "zbns_scale" in vc_details) else calc_zbns_scale(zb_val_log, cfg=cfg)
                    ab_sfx += f" | ZBNS={float(zb_val_log):.2f}(x{zb_sc_log:.2f})"
                fr_val = cand.get("funding_rate_pct", np.nan)
                fr_sfx = f" | FR={float(fr_val):+.4f}%" if (fr_val is not None and np.isfinite(fr_val)) else ""
                tlog.info(
                    "%-15s ++BUY.++ENTER.[ENG-B:SPOT_ACCUM %s] Price=%.6g | %s%s | Ret6h=%+.1f%% | VolReg=%.1fx | TB6h=%.1f%% | NATR1h=%.2f%% | SL=%.6g%s",
                    pair_name,
                    reg_lbl,
                    init_order_price,
                    alloc_lbl,
                    ab_sfx,
                    cand["ret6h"],
                    cand["vol_regime_6h"],
                    cand["tb_share_6h"] * 100.0,
                    cand["natr1h_pct"],
                    init_stop,
                    fr_sfx,
                )
                tg_buy_msg = (
                    f"🟢 BUY [ENG-B: SPOT_ACCUM {reg_lbl} | {pair_q}] {pair_name}\n"
                    f"Цена: {init_order_price:.6g} {pair_q} | Сумма: ${order_usdt:.2f}{quote_sfx} ({alloc_lbl}, Qty: {recorded_qty:.6g})\n"
                    f"SL: {init_stop:.6g} (-{sl_pct:.2f}%){ab_sfx}\n"
                    f"Ret6h: {cand['ret6h']:+.1f}% | VolReg: {cand['vol_regime_6h']:.1f}x | TB6h: {cand['tb_share_6h']*100.0:.0f}% | NATR1h: {cand['natr1h_pct']:.2f}%{fr_sfx}"
                )
            self._send_trade_telegram(tg_buy_msg)
            return True
        except TRANSIENT_NET_ERRORS as net_err:
            mlog.warning("%-15s Сетевой тайм-аут при входе [%s]: %s", pair_name, engine_tag, net_err)
            return False
        except Exception as exc:
            mlog.error("%-15s Error executing %s buy: %s", pair_name, engine_tag, exc, exc_info=True)
            return False

    def _buy_bnb_if_low(self, btcusdt):
        if not self.no_bnb:
            return None, 0.0
        candidates = []
        if not self.no_usdt and float(self.last_free_usdt) > 0.0:
            candidates.append(("BNBUSDT", "USDT", float(self.last_free_usdt)))
        if not self.no_btc and float(self.last_free_btc_usdt) > 0.0 and btcusdt > 0.0:
            candidates.append(("BNBBTC", "BTC", float(self.last_free_btc_usdt)))
        for pair_name, quote_sym, avail_usdt in candidates:
            try:
                precision, step_size, min_notional, _, _, _, _ = self.gateway.pair_limits(pair_name)
                min_not_usdt = float(min_notional) if quote_sym == "USDT" else float(min_notional) * float(btcusdt)
                eff_min_usdt = max(min_not_usdt * 1.15, 5.5)
                target_bnb_usdt = max(eff_min_usdt, float(BNB_THRESHOLD) * 5.0)
                if float(USD_ORDER_SIZE) >= eff_min_usdt:
                    target_bnb_usdt = min(target_bnb_usdt, float(USD_ORDER_SIZE))
                spend_usdt = min(avail_usdt * 0.99, target_bnb_usdt)
                if spend_usdt < eff_min_usdt:
                    continue
                _, ask_price = self.gateway.get_book_ticker(pair_name)
                if ask_price <= 0.0:
                    continue
                spend_q = spend_usdt if quote_sym == "USDT" else (spend_usdt / float(btcusdt))
                my_amount = spend_q / ask_price
                if my_amount <= 0.0:
                    continue
                with self.order_lock:
                    if not self.no_bnb:
                        return None, 0.0
                    new_order, _ = self.gateway.make_order(pair_name, "BUY", "MARKET", my_amount, precision, step_size)
                    if new_order and "orderId" in new_order:
                        with self.state_lock:
                            self.no_bnb = False
                        tlog.info("Low BNB balance replenished via %s ($%.2f).", pair_name, spend_usdt)
                        return quote_sym, float(spend_usdt)
            except Exception as exc:
                mlog.warning("Failed auto-replenishing BNB via %s: %s", pair_name, exc)
        return None, 0.0

    def _scan_single_pair_1h(self, pair, btcusdt, expected_1h_open_ms):
        """Загружает 200 закрытых 1h-свечей пары и рассчитывает метрики Engine A + Engine B."""
        cfg = self.cfg
        try:
            k1h = self.gateway.fetch_closed_1h_klines(pair, interval=TIMEFRAME6, limit=cfg["SCAN_1H_LIMIT"])
            if k1h is None or len(k1h["closes"]) < 50:
                return None
            if int(k1h["open_times"][-1]) != int(expected_1h_open_ms):
                return None

            vol_mult = btcusdt if str(pair).upper().endswith("BTC") else 1.0
            qv_usdt = k1h["quote_vol"] * vol_mult
            med24_usdt = float(np.median(qv_usdt[-24:]))
            last_1h_usdt = float(qv_usdt[-1])
            min_1h_vol = float(cfg["MIN_1H_USDT_VOL"])
            is_liquid_a = bool(
                med24_usdt >= min_1h_vol
                or last_1h_usdt >= min_1h_vol * float(cfg["MIN_1H_AWAKENING_MULT"])
            )

            med7d_pre_arr = compute_med_7d_1h_pre(qv_usdt, window=168, min_periods=24, lag=6)
            med_7d_1h_pre = float(med7d_pre_arr[-1]) if len(med7d_pre_arr) else 0.0

            st = evaluate_pair_1h_dual_series(
                k1h["opens"], k1h["highs"], k1h["lows"], k1h["closes"],
                k1h["volume"], qv_usdt, k1h["taker_buy"], cfg=cfg,
            )
            is_liquid_b = bool(st["is_liquid_b"][-1])
            if not (is_liquid_a or is_liquid_b) and cfg.get("B_LIQ_RANK_MAX", None) is None:
                return None

            med24_1h_arr = rolling_median_1d(qv_usdt, 24, min_periods=12)
            is_liq_a_arr = (med24_1h_arr >= min_1h_vol) | (qv_usdt >= min_1h_vol * float(cfg["MIN_1H_AWAKENING_MULT"]))
            is_usdt_pair = str(pair).upper().endswith("USDT")

            out_rec = {
                "pair": str(pair).upper(),
                "is_liquid_a": is_liquid_a,
                "is_liquid_b": is_liquid_b,
                "has_ema50_1h": bool(st["has_ema50_1h"][-1]),
                "above_ema50_1h": bool(st["above_ema50_1h"][-1]),
                "med_7d_1h_pre": med_7d_1h_pre,
                "is_oversold_a": bool(is_liquid_a and st["is_oversold_a"][-1]),
                "is_buyback_a": bool(is_liquid_a and st["is_buyback_a"][-1]),
                "is_accum_b": bool(st["is_accum_b"][-1]),
                "atr1h": float(st["atr1h"][-1]),
                "natr1h_pct": float(st["natr1h_pct"][-1]),
                "ema20_1h": float(st["ema20_1h"][-1]),
                "rsi4_1h": float(st["rsi4_1h"][-1]),
                "dev_atr": float(st["dev_atr_1h"][-1]),
                "dev_pct": float(st["dev_pct_1h"][-1]),
                "tb_share_6h": float(st["tb_share_6h"][-1]),
                "vol_regime_6h": float(st["vol_regime_6h"][-1]),
                "ret6h": float(st["ret6h"][-1]),
                "ret6h_atr": float(st["ret6h_atr"][-1]),
                "b_rank_score": float(st["b_rank_score"][-1]),
                "entry_1h_open_ms": int(expected_1h_open_ms),
            }
            if is_usdt_pair:
                out_rec["_1h_open_times"] = k1h["open_times"]
                out_rec["_1h_closes"] = k1h["closes"]
                out_rec["_1h_qv_usdt"] = qv_usdt
                out_rec["_1h_has_ema50"] = st["has_ema50_1h"]
                out_rec["_1h_above_ema50"] = st["above_ema50_1h"]
                out_rec["_1h_is_liq_ab"] = is_liq_a_arr | st["is_liquid_b"]
            return out_rec
        except Exception as exc:
            mlog.debug("%-15s Skip 1h dual scan: %s", pair, exc)
            return None

    def run_hourly_dual_scan(self, executor, all_pairs, running_pairs, btcusdt, total_equity_usdt=0.0, balance_plan=None):
        """Единый часовой срез рынка (выполняется 1 раз после закрытия каждой 1h свечи BTC)."""
        cfg = self.cfg
        try:
            btc_1h = self.gateway.fetch_closed_1h_klines("BTCUSDT", interval=TIMEFRAME6, limit=cfg["SCAN_1H_LIMIT"])
        except TRANSIENT_NET_ERRORS as net_err:
            mlog.warning("[1H DUAL] Сетевой тайм-аут при загрузке 1h BTCUSDT: %s", net_err)
            return
        if btc_1h is None:
            return

        closed_1h_open_ms = int(btc_1h["open_times"][-1])
        btc_ok_a_arr, not_cr_arr, stab_arr, bull_arr, ret_arr, lw_arr = evaluate_btc_1h_series(
            btc_1h["opens"], btc_1h["highs"], btc_1h["lows"], btc_1h["closes"], cfg=cfg
        )
        btc_ok_a = bool(btc_ok_a_arr[-1])
        btc_not_crash = bool(not_cr_arr[-1])
        btc_bull_now = bool(bull_arr[-1])
        btc_ret_now = float(ret_arr[-1])
        btc_lw_now = float(lw_arr[-1])
        self.btc_up = btc_ret_now > 0.0
        self.btc_dn = btc_ret_now < 0.0
        lo_60, hi_60 = float(np.min(btc_1h["lows"])), float(np.max(btc_1h["highs"]))
        self.n_btc = [(float(btc_1h["closes"][-1]) - lo_60) / max(hi_60 - lo_60, 1e-8)]

        if not self._last_scan_ms_loaded:
            self._load_last_scanned_1h_ms()
        if closed_1h_open_ms <= self.last_scanned_1h_open_ms:
            return
        ts_label = datetime.fromtimestamp(closed_1h_open_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:00 UTC")
        if not self.balance_fetch_ok:
            clog.warning("[1H DUAL %s] Баланс еще не получен (сбой API). Повторная попытка на следующем цикле.", ts_label)
            return

        prev_scanned_ms = self.last_scanned_1h_open_ms
        self._set_last_scanned_1h_ms(closed_1h_open_ms)
        bar_age_sec = time.time() - (closed_1h_open_ms + 3_600_000) / 1000.0
        if bar_age_sec > 360.0:
            clog.info("[1H DUAL %s] Пропуск устаревшей свечи после старта (прошло %.0fс > 360с). Ждем закрытия часа.", ts_label, bar_age_sec)
            return

        if balance_plan is None:
            balance_plan = compute_balance_trading_plan(
                free_usdt=self.last_free_usdt,
                free_btc_usdt=self.last_free_btc_usdt,
                open_usdt_val=max(0.0, total_equity_usdt - self.last_free_usdt),
                open_btc_val=0.0,
                running_pairs=running_pairs,
                active_trade_meta=self.store.get_all_trade_meta(),
                cfg=cfg,
                default_slot_usdt=float(USD_ORDER_SIZE),
            )

        pools = {q: dict(p) for q, p in balance_plan["pools"].items()}
        mode = balance_plan["mode"]
        if self.no_usdt:
            pools["USDT"]["has_cash"] = False
        if self.no_btc:
            pools["BTC"]["has_cash"] = False

        max_slots = int(balance_plan["total_max_slots"])
        open_slots = int(balance_plan["total_open_slots"])
        free_slots_a_avail = sum(p["free_a_slots"] for p in pools.values() if p["active"] and p["has_cash"])
        free_slots_b_avail = sum(p["free_b_slots"] for p in pools.values() if p["active"] and p["has_cash"])
        free_slots_avail = sum(p["free_slots"] for p in pools.values() if p["active"] and p["has_cash"])
        open_b_slots = sum(p["open_b_slots"] for p in pools.values())
        max_b_slots = sum(p["max_b_slots"] for p in pools.values())

        if not btc_not_crash:
            clog.info("[1H DUAL %s] BTC_CRASH (ret=%+.2f%% <= %.1f%%) | Скан заблокирован | Mode=%s Slots=%d/%d", ts_label, btc_ret_now, float(cfg["BTC_MAX_DROP_1H_PCT"]), mode, open_slots, max_slots)
            return
        if mode == "EXIT_ONLY" or free_slots_avail <= 0 or (self.no_usdt and self.no_btc):
            pu, pb = pools["USDT"], pools["BTC"]
            clog.info(
                "[1H DUAL %s] Нет свободных слотов/баланса (Mode=%s | USDT:%s %d/%d free=$%.2f/min=$%.2f | BTC:%s %d/%d free=$%.2f/min=$%.2f). Скан пропущен.",
                ts_label, mode,
                pu["profile"], pu["open_slots"], pu["max_slots"], pu["free_usdt"], pu["min_cash_usdt"],
                pb["profile"], pb["open_slots"], pb["max_slots"], pb["free_usdt"], pb["min_cash_usdt"],
            )
            return

        can_run_a = bool(cfg.get("ENABLE_ENGINE_A", True)) and btc_ok_a and free_slots_a_avail > 0
        can_run_b = bool(cfg.get("ENABLE_ENGINE_B", True)) and free_slots_b_avail > 0
        if not (can_run_a or can_run_b):
            clog.info("[1H DUAL %s] BTC_NO_STAB (ret=%+.2f%%, lw=%.2f) и слоты B заняты (%d/%d, Mode=%s). Скан пропущен.", ts_label, btc_ret_now, btc_lw_now, open_b_slots, max_b_slots, mode)
            return

        scan_pairs = list(all_pairs)
        b_liq_rank_max = cfg.get("B_LIQ_RANK_MAX", None)
        try:
            vol24_map = self.gateway.get_ticker_24hr_quote_volumes()
            pre_floor = float(cfg["PREFILTER_24H_USDT_VOL"])
            filtered = [p for p in scan_pairs if vol24_map.get(p, 0.0) * (btcusdt if p.endswith("BTC") else 1.0) >= pre_floor]
            min_rank_pool = max(20, int(int(b_liq_rank_max) * 1.5)) if b_liq_rank_max is not None else 20
            if len(filtered) >= min_rank_pool:
                scan_pairs = filtered
            elif b_liq_rank_max is not None and len(scan_pairs) > min_rank_pool:
                ranked_24 = sorted(scan_pairs, key=lambda p: -(vol24_map.get(p, 0.0) * (btcusdt if p.endswith("BTC") else 1.0)))
                scan_pairs = ranked_24[: max(min_rank_pool, int(int(b_liq_rank_max) * 1.6))]
        except Exception as exc:
            mlog.debug("ticker_24hr prefilter skipped: %s", exc)

        futures = [executor.submit(self._scan_single_pair_1h, pair, btcusdt, closed_1h_open_ms) for pair in scan_pairs]
        results = []
        for fut in as_completed(futures):
            try:
                res = fut.result()
                if res is not None:
                    results.append(res)
            except Exception as exc:
                mlog.debug("Error in 1h dual scan thread: %s", exc)

        if scan_pairs and not results:
            cur_age = time.time() - (closed_1h_open_ms + 3_600_000) / 1000.0
            if cur_age < 300.0:
                self._set_last_scanned_1h_ms(prev_scanned_ms)
            clog.warning("[1H DUAL %s] Не получено ни одной пары из %d (сетевой сбой). Повтор на следующем цикле.", ts_label, len(scan_pairs))
            return

        mkt = compute_hourly_market_breadth(results)
        rank_by_base = mkt["rank_by_base"]
        for r in results:
            b_sym, _ = split_symbol(r["pair"])
            r["liq_rank_7d_pre"] = int(rank_by_base.get(b_sym, 9999))

        self.n_pairs = int(mkt["active_count"])
        if self.n_pairs > 0:
            self.natr_avg = float(mkt["avg_natr1h_pct"])

        alt_breadth_ema50 = float(mkt["alt_breadth_ema50"])
        alt_br_scale_now = calc_alt_breadth_scale(alt_breadth_ema50, cfg=cfg)
        bocpd_mode_now = str(cfg.get("B_BOCPD_MODE", "off")).lower()
        bocpd_cp_now = np.nan
        bocpd_scale_now = 1.0
        bocpd_veto_now = False
        if bocpd_mode_now not in ("off", "none", "false", "0"):
            bocpd_info = compute_live_hourly_bocpd(results, btc_1h["open_times"], cfg=cfg)
            bocpd_cp_now = bocpd_info["bocpd_cp_prob"]
            bocpd_scale_now = calc_bocpd_scale(bocpd_cp_now, cfg=cfg)
            bocpd_veto_now = is_bocpd_veto(bocpd_cp_now, cfg=cfg)
        bocpd_disp = (
            f" | BOCPD={bocpd_cp_now:.3f}({'VETO' if bocpd_veto_now else f'x{bocpd_scale_now:.2f}'})"
            if (bocpd_mode_now not in ("off", "none", "false", "0") and np.isfinite(bocpd_cp_now))
            else (f" | BOCPD=n/a(x1.00)" if bocpd_mode_now not in ("off", "none", "false", "0") else "")
        )
        cands_a = [r for r in results if r["is_liquid_a"] and r["is_buyback_a"]]
        cands_b = [r for r in results if r["is_accum_b"]]

        clog.info(
            "[1H DUAL %s] Mode=%s | BTC(%+.2f%%, stab=%s, e50=%s) | AltBr50=%.1f%%(x%.2f)%s | LiqA=%d OS=%d(%.1f%%) BB=%d/%d | AccB=%d | Free=%d/%d (FreeB=%d/%d)",
            ts_label,
            mode,
            btc_ret_now,
            bool(stab_arr[-1]),
            "BULL" if btc_bull_now else f"BEAR({float(cfg.get('B_BTC_BEAR_SCALE', 1.00)):.2f}x)",
            alt_breadth_ema50,
            alt_br_scale_now,
            bocpd_disp,
            mkt["active_liq_a"],
            mkt["oversold_cnt"],
            mkt["oversold_share"],
            mkt["buyback_unique_cnt"],
            int(cfg["MIN_BUYBACK_SIGNALS"]),
            len(cands_b),
            free_slots_avail,
            max_slots,
            free_slots_b_avail,
            max_b_slots,
        )

        blocked = set()
        for rp in running_pairs:
            rp_u = str(rp).upper()
            blocked.add(rp_u)
            alt_rp = calc_alt_pair(rp_u)
            if alt_rp:
                blocked.add(alt_rp)
        now_ts = time.time()

        # --- ПРИОРИТЕТ 1: ENGINE A (C6_BUYBACK5_BTC v2) ---
        if (
            can_run_a
            and mkt["oversold_share"] >= float(cfg["MIN_BREADTH_PCT"])
            and mkt["oversold_cnt"] >= int(cfg["MIN_BREADTH_COUNT"])
            and mkt["buyback_unique_cnt"] >= int(cfg["MIN_BUYBACK_SIGNALS"])
        ):
            elig_a = [
                c for c in cands_a
                if c["pair"] not in blocked and not self.store.is_on_cooldown(c["pair"], now_ts=now_ts)
            ]
            rk = str(cfg.get("RANK_BY", "dev_pct"))
            rk = rk if rk in ("dev_pct", "natr1h_pct", "dev_atr") else "dev_pct"
            elig_a.sort(key=lambda r: (-float(r.get(rk, 0.0)), 0 if r["pair"].endswith("USDT") else 1, r["pair"]))
            tlog.info(
                ">>> [ENG-A CASCADE %s]: OS=%.1f%%(%d) BB=%d | Top=%s",
                ts_label,
                mkt["oversold_share"],
                mkt["oversold_cnt"],
                mkt["buyback_unique_cnt"],
                [f"{c['pair']}(up={c['dev_pct']:.1f}%)" for c in elig_a[: max(1, free_slots_a_avail)]],
            )
            for cand in elig_a:
                p_u = cand["pair"]
                if p_u in blocked:
                    continue
                _, q = split_symbol(p_u)
                pool = pools.get(q)
                if not pool or not pool["active"] or not pool["has_cash"]:
                    continue
                if pool["free_slots"] <= 0 or pool["free_a_slots"] <= 0:
                    continue
                if (q == "USDT" and self.no_usdt) or (q == "BTC" and self.no_btc):
                    pool["has_cash"] = False
                    continue
                if self._execute_buy_candidate(
                    cand,
                    "A",
                    btcusdt,
                    total_equity_usdt=pool["equity_usdt"],
                    alloc_pct_override=pool["a_alloc_pct"],
                    min_cash_usdt_override=pool["min_cash_usdt"],
                    os_pct=mkt["oversold_share"],
                ):
                    pool["free_slots"] -= 1
                    pool["free_a_slots"] -= 1
                    pool["free_b_slots"] = min(pool["free_b_slots"], pool["free_slots"])
                    blocked.add(p_u)
                    alt_p = calc_alt_pair(p_u)
                    if alt_p:
                        blocked.add(alt_p)

        # --- ПРИОРИТЕТ 2: ENGINE B (P3_SPOT_ACCUM_RUNNER) ---
        free_slots_b_now = sum(
            min(p["free_slots"], p["free_b_slots"])
            for p in pools.values()
            if p["active"] and p["has_cash"] and not ((p["quote"] == "USDT" and self.no_usdt) or (p["quote"] == "BTC" and self.no_btc))
        )
        if can_run_b and free_slots_b_now > 0 and cands_b and bocpd_veto_now:
            tlog.info(
                ">>> [ENG-B SPOT_ACCUM %s]: BOCPD VETO (CP=%.3f > %.2f) — пропущено %d кандидатов Engine B",
                ts_label,
                float(bocpd_cp_now),
                float(cfg.get("B_BOCPD_THR", 0.08)),
                len(cands_b),
            )
        elif can_run_b and free_slots_b_now > 0 and cands_b:
            elig_b = [
                c for c in cands_b
                if c["pair"] not in blocked and not self.store.is_on_cooldown(c["pair"], now_ts=now_ts)
            ]
            elig_b.sort(key=lambda r: (-float(r.get("b_rank_score", 0.0)), 0 if r["pair"].endswith("USDT") else 1, r["pair"]))
            if elig_b:
                tlog.info(
                    ">>> [ENG-B SPOT_ACCUM %s]: Cands=%d | FreeB=%d | Top=%s",
                    ts_label,
                    len(elig_b),
                    free_slots_b_now,
                    [f"{c['pair']}(vr={c['vol_regime_6h']:.1f}x,tb={c['tb_share_6h']*100:.0f}%)" for c in elig_b[: max(1, free_slots_b_now)]],
                )
            for cand in elig_b:
                p_u = cand["pair"]
                if p_u in blocked:
                    continue
                _, q = split_symbol(p_u)
                pool = pools.get(q)
                if not pool or not pool["active"] or not pool["has_cash"]:
                    continue
                if pool["free_slots"] <= 0 or pool["free_b_slots"] <= 0:
                    continue
                if (q == "USDT" and self.no_usdt) or (q == "BTC" and self.no_btc):
                    pool["has_cash"] = False
                    continue

                if b_liq_rank_max is not None:
                    rk_7d = int(cand.get("liq_rank_7d_pre", 9999))
                    if rk_7d > int(b_liq_rank_max):
                        tlog.info("%-15s Пропуск входа [ENG-B]: ранг 7д ликвидности #%d > Top-%d", p_u, rk_7d, int(b_liq_rank_max))
                        continue

                req_perp = bool(cfg.get("B_REQUIRE_FUTURES_PERP", False))
                min_fr_pct = cfg.get("B_MIN_FUNDING_RATE_PCT", None)
                max_fr_pct = cfg.get("B_MAX_FUNDING_RATE_PCT", None)
                if req_perp:
                    perp_map = self.gateway.get_futures_perp_map()
                    if not perp_map:
                        tlog.warning("%-15s Пропуск входа [ENG-B]: не удалось загрузить список USDT-M Perpetual (fail-closed)", p_u)
                        continue
                    if not resolve_futures_perp_symbol(p_u, perp_map):
                        tlog.info("%-15s Пропуск входа [ENG-B]: нет активного USDT-M Perpetual (Perp-Only)", p_u)
                        continue

                if max_fr_pct is not None or min_fr_pct is not None:
                    fr_pct = self.gateway.fetch_funding_rate_pct(p_u, expected_1h_open_ms=closed_1h_open_ms)
                    if np.isfinite(fr_pct):
                        cand["funding_rate_pct"] = float(fr_pct)
                        if max_fr_pct is not None and fr_pct > float(max_fr_pct):
                            tlog.info("%-15s Пропуск входа [ENG-B]: перегретый funding %+.4f%% > %+.4f%%", p_u, fr_pct, float(max_fr_pct))
                            continue
                        if min_fr_pct is not None and fr_pct < float(min_fr_pct):
                            tlog.info("%-15s Пропуск входа [ENG-B]: глубоко отриц. funding %+.4f%% < %+.4f%%", p_u, fr_pct, float(min_fr_pct))
                            continue
                    elif req_perp and min_fr_pct is not None:
                        tlog.info("%-15s Пропуск входа [ENG-B]: нет актуального Funding Rate USDT-M Perp (<=9ч, fail-closed)", p_u)
                        continue

                max_skew_15m = cfg.get("B_MAX_SKEW_15M", None)
                if max_skew_15m is not None:
                    try:
                        sk_15 = self.gateway.fetch_closed_15m_skew(p_u, closed_1h_open_ms, window=int(cfg.get("B_SKEW_15M_WINDOW", 36)))
                    except Exception as sk_err:
                        mlog.debug("%-15s Skip 15m skew check: %s", p_u, sk_err)
                        sk_15 = np.nan
                    if np.isfinite(sk_15) and sk_15 > float(max_skew_15m):
                        tlog.info("%-15s Пропуск входа [ENG-B]: высокий skew15m %.2f > %.2f", p_u, sk_15, float(max_skew_15m))
                        continue

                ve_mode_now = str(cfg.get("B_VOL_ENT_MODE", "off")).lower()
                mf_mode_now = str(cfg.get("B_MFDFA_MODE", "off")).lower()
                zb_mode_now = str(cfg.get("B_ZBNS_MODE", "off")).lower()
                ve_on = ve_mode_now not in ("off", "none", "false", "0")
                mf_on = mf_mode_now not in ("off", "none", "false", "0")
                zb_on = zb_mode_now not in ("off", "none", "false", "0")
                if ve_on or mf_on or zb_on:
                    ve_win = int(cfg.get("B_VOL_ENT_WIN_5M", 72))
                    mf_win = int(cfg.get("B_MFDFA_WIN_5M", 144))
                    zb_win = int(cfg.get("B_ZBNS_WIN_5M", 144))
                    req_5m_lim = max(
                        ve_win if ve_on else 0,
                        (mf_win + 1) if mf_on else 0,
                        (zb_win + 1) if zb_on else 0,
                    ) + 4
                    try:
                        k5_sig = self._fetch_signal_closed_5m_klines(p_u, expected_1h_open_ms=closed_1h_open_ms, limit=req_5m_lim)
                    except Exception as sig5_err:
                        mlog.debug("%-15s Skip 5m VolTimeEnt/MF-DFA/Z_BNS check: %s", p_u, sig5_err)
                        k5_sig = None
                    if k5_sig is not None:
                        if ve_on and len(k5_sig.get("quote_vol", ())) >= ve_win:
                            ve_val = compute_vol_time_entropy_5m(k5_sig["quote_vol"], win_bars=ve_win)
                            if np.isfinite(ve_val):
                                cand["vol_time_ent"] = round(float(ve_val), 4)
                        if mf_on and len(k5_sig.get("closes", ())) >= mf_win + 1:
                            mf_val = compute_mfdfa_dh2_5m(k5_sig["closes"], win_bars=mf_win)
                            if np.isfinite(mf_val):
                                cand["mf_dh2"] = round(float(mf_val), 4)
                                if is_mfdfa_veto(cand["mf_dh2"], cfg=cfg):
                                    tlog.info(
                                        "%-15s Пропуск входа [ENG-B]: MF-DFA veto dh2=%.3f > %.2f",
                                        p_u, cand["mf_dh2"], float(cfg.get("B_MFDFA_THR", 0.60)),
                                    )
                                    continue
                        if zb_on and len(k5_sig.get("closes", ())) >= zb_win + 1:
                            zb_val = compute_jump_z_bns_5m(k5_sig["closes"], win_bars=zb_win)
                            if np.isfinite(zb_val):
                                cand["jump_zbns"] = round(float(zb_val), 4)
                                if is_zbns_veto(cand["jump_zbns"], cfg=cfg):
                                    tlog.info(
                                        "%-15s Пропуск входа [ENG-B]: Jump Z_BNS veto z=%.2f > %.2f",
                                        p_u, cand["jump_zbns"], float(cfg.get("B_ZBNS_THR", 3.00)),
                                    )
                                    continue

                if self._execute_buy_candidate(
                    cand,
                    "B",
                    btcusdt,
                    total_equity_usdt=pool["equity_usdt"],
                    btc_bull_regime=btc_bull_now,
                    alloc_pct_override=pool["b_alloc_pct"],
                    min_cash_usdt_override=pool["min_cash_usdt"],
                    alt_breadth_ema50=alt_breadth_ema50,
                    bocpd_cp_prob=bocpd_cp_now,
                ):
                    pool["free_slots"] -= 1
                    pool["free_b_slots"] -= 1
                    pool["open_b_slots"] += 1
                    blocked.add(p_u)
                    alt_p = calc_alt_pair(p_u)
                    if alt_p:
                        blocked.add(alt_p)

    # =====================================================================
    # СОПРОВОЖДЕНИЕ ОТКРЫТЫХ ОРДЕРОВ (60С REST-ПОДСТРАХОВКА)
    # =====================================================================

    def process_orders(self, orders_info, btcusdt, account_balances):
        """Проверяет верификацию лимитных ордеров и сопровождает открытые позиции Engine A/B."""
        cfg = self.cfg
        spot_free_cache = None
        try:
            acc = self.gateway.get_spot_account(retries=2)
            spot_free_cache = {str(b["asset"]).upper(): float(b["free"]) for b in acc.get("balances", [])}
        except TRANSIENT_NET_ERRORS as net_err:
            mlog.warning("Сетевой тайм-аут при предзагрузке балансов в process_orders(): %s", net_err)
        except Exception as acc_err:
            mlog.debug("Предзагрузка балансов в process_orders() пропущена: %s", acc_err)

        for order_id, field in (orders_info or {}).items():
            try:
                orig_pair = str(field["order_pair"]).upper()
                buy_sym, stock_order_data = self.gateway.get_order(orig_pair, order_id, allow_alt_fallback=True)
                order_status = str(stock_order_data.get("status", ""))
                executed_qty_total = float(stock_order_data.get("executedQty", 0.0))
                cummulative_quote_qty = float(stock_order_data.get("cummulativeQuoteQty", 0.0))
                order_update_ms = float(stock_order_data.get("updateTime", 0.0))
                order_fill_ts = (order_update_ms / 1000.0) if order_update_ms > 0.0 else float(field["buy_created"])

                if field["order_type"] == "buy":
                    cur_buy_price = float(field["buy_price"])
                    bid_price, ask_price = self.gateway.get_book_ticker(buy_sym)
                    gap = 100.0 * (ask_price / bid_price - 1.0) if bid_price > 0.0 else 0.0

                    if not field["buy_verified"]:
                        if order_status in ("CANCELED", "EXPIRED", "REJECTED") and executed_qty_total <= 0.0:
                            self.store.remove_order_and_meta(order_id, buy_sym, orig_pair)
                            continue
                        if order_status in ("NEW", "PARTIALLY_FILLED"):
                            bar_wait_sec = _TF_SEC_MAP.get(TIMEFRAME3, 300.0)
                            bars_from_create = round((time.time() - float(field["buy_created"])) / bar_wait_sec)
                            if bars_from_create > BAR_WAIT_LIMIT or gap < GAP_THRESHOLD:
                                try:
                                    cancel_resp = self.gateway.cancel_order(buy_sym, field["order_id"])
                                    executed_qty_total = float(cancel_resp.get("executedQty", executed_qty_total))
                                    cummulative_quote_qty = float(cancel_resp.get("cummulativeQuoteQty", cummulative_quote_qty))
                                    if executed_qty_total > 0.0:
                                        tlog.warning("%-15s Частичное исполнение на %.8f после отмены. Берем в сопровождение.", buy_sym, executed_qty_total)
                                        order_status = "CANCELED"
                                    else:
                                        self.store.remove_order_and_meta(order_id, buy_sym, orig_pair)
                                        continue
                                except Exception as exc:
                                    mlog.warning("Error canceling order %s (%s): %s", order_id, buy_sym, exc)
                                    if "Unknown order" in str(exc):
                                        try:
                                            _, recheck = self.gateway.get_order(buy_sym, field["order_id"], allow_alt_fallback=False)
                                            order_status = str(recheck.get("status", ""))
                                            executed_qty_total = float(recheck.get("executedQty", 0.0))
                                            cummulative_quote_qty = float(recheck.get("cummulativeQuoteQty", 0.0))
                                        except Exception as recheck_err:
                                            mlog.warning("Recheck failed for %s: %s. Retrying next cycle.", buy_sym, recheck_err)
                                            continue
                                        if order_status in ("CANCELED", "EXPIRED", "REJECTED") and executed_qty_total <= 0.0:
                                            self.store.remove_order_and_meta(order_id, buy_sym, orig_pair)
                                            continue
                                    else:
                                        continue
                            else:
                                continue

                        if order_status == "FILLED" or (order_status in ("CANCELED", "EXPIRED") and executed_qty_total > 0.0):
                            order_trades = self.gateway.get_order_trades(field["order_id"], buy_sym)
                            avg_rate = calc_avg_rate(order_trades, tlog)
                            if avg_rate <= 0.0 and executed_qty_total > 0.0 and cummulative_quote_qty > 0.0:
                                avg_rate = cummulative_quote_qty / executed_qty_total
                            if avg_rate <= 0.0:
                                avg_rate = float(field["buy_price"])
                            if avg_rate > 0.0:
                                self.store.verify_buy_order_atomic(
                                    buy_order_id=field["order_id"],
                                    pair=buy_sym,
                                    avg_rate=avg_rate,
                                    bid_price=bid_price,
                                    fill_ts=order_fill_ts,
                                    sl_mult_a=float(cfg["SL_ATR_1H_MULT"]),
                                    sl_mult_b=float(cfg["B_SL_ATR_1H_MULT"]),
                                )
                                cur_buy_price = avg_rate

                    if order_status == "FILLED" or (order_status in ("CANCELED", "EXPIRED") and executed_qty_total > 0.0):
                        base_sym, quote_sym = split_symbol(buy_sym)
                        if quote_sym == "BTC":
                            if btcusdt <= 0.0:
                                continue
                            ex_rate = btcusdt
                        elif quote_sym == "USDT":
                            ex_rate = 1.0
                        else:
                            continue

                        if cur_buy_price <= 0.0:
                            tlog.warning("%-15s Некорректная buy_price=%.8f у ордера %s. Пропуск цикла.", buy_sym, cur_buy_price, order_id)
                            continue
                        buy_created = order_fill_ts if order_fill_ts > float(field["buy_created"]) else float(field["buy_created"])
                        got_qty = (
                            float(spot_free_cache.get(base_sym, 0.0))
                            if spot_free_cache is not None
                            else self.gateway.get_free_balance(base_sym)
                        )
                        if got_qty <= 0.0 and spot_free_cache is not None:
                            # Перепроверяем свежий баланс перед удалением ордера (защита от гонки свежего fill)
                            got_qty = self.gateway.get_free_balance(base_sym)
                        if got_qty <= 0.0:
                            tlog.info("%-15s No balance for %s, order %s is deleted from DB.", buy_sym, base_sym, order_id)
                            self.store.remove_order_and_meta(order_id, buy_sym, orig_pair)
                            with self.state_lock:
                                self._ws_positions.pop(buy_sym, None)
                                self._t1_vwap_5m_last_checked_ts.pop(buy_sym, None)
                            self._push_ws_subscriptions_from_map()
                            continue

                        bid_price, _ = self.gateway.get_book_ticker(buy_sym)
                        if bid_price <= 0.0:
                            continue
                        price_change = 100.0 * (bid_price / cur_buy_price - 1.0) - float(FEE)
                        order_unrealized_pnl = ex_rate * got_qty * ((bid_price - cur_buy_price) - (float(FEE) / 100.0) * bid_price)
                        self.n_orders += 1
                        self.d_price += order_unrealized_pnl

                        decision, message = self.calc_decision(buy_sym, bid_price, cur_buy_price, buy_created, price_change)
                        if decision < 0 and decision <= POINTS_TO_EXIT:
                            res_code = self._close_position_locked(
                                order_id=order_id,
                                orig_pair=buy_sym,
                                buy_price=cur_buy_price,
                                trigger_bid=bid_price,
                                price_change=price_change,
                                message=message,
                                btcusdt=btcusdt,
                                source="REST",
                                got_qty_override=got_qty,
                                spot_free_cache=spot_free_cache,
                                account_balances=account_balances,
                            )
                            if res_code in ("SOLD", "REMOVED", "ALREADY_CLOSED"):
                                self.n_orders = max(0, self.n_orders - 1)
                                self.d_price -= order_unrealized_pnl

                elif field["order_type"] == "sell" and not field["sell_verified"]:
                    order_trades = self.gateway.get_order_trades(field["order_id"], buy_sym)
                    avg_rate = calc_avg_rate(order_trades, tlog)
                    if avg_rate <= 0.0 and executed_qty_total > 0.0 and cummulative_quote_qty > 0.0:
                        avg_rate = cummulative_quote_qty / executed_qty_total
                    if avg_rate > 0.0:
                        if buy_sym != orig_pair and btcusdt > 0.0:
                            if orig_pair.endswith("USDT") and buy_sym.endswith("BTC"):
                                avg_rate *= btcusdt
                            elif orig_pair.endswith("BTC") and buy_sym.endswith("USDT"):
                                avg_rate /= btcusdt
                        self.store.verify_sell_order(field["order_id"], avg_rate)
            except TRANSIENT_NET_ERRORS as net_err:
                mlog.warning("Сетевой тайм-аут при сопровождении ордера %s: %s", order_id, net_err)
            except Exception as exc:
                mlog.error("Error processing order %s: %s", order_id, exc, exc_info=True)

    # =====================================================================
    # ГЛАВНЫЙ ЦИКЛ ЖИВОЙ ТОРГОВЛИ
    # =====================================================================

    def _compute_open_pool_values(self, open_orders, account_balances, valuation_ok, btcusdt):
        open_usdt_val, open_btc_val = 0.0, 0.0
        has_open_usdt, has_open_btc = False, False
        counted_usdt_bases, counted_btc_bases = set(), set()
        for fld in (open_orders or {}).values():
            if fld["order_type"] != "buy":
                continue
            base, quote = split_symbol(fld["order_pair"])
            if quote == "USDT":
                has_open_usdt = True
                if base not in counted_usdt_bases:
                    counted_usdt_bases.add(base)
                    est = float(account_balances.get(base, 0.0))
                    if est <= 0.0 and not valuation_ok:
                        est = float(fld["buy_amount"]) * float(fld["buy_price"])
                    open_usdt_val += est
            elif quote == "BTC":
                has_open_btc = True
                if base not in counted_btc_bases:
                    counted_btc_bases.add(base)
                    est = float(account_balances.get(base, 0.0))
                    if est <= 0.0 and not valuation_ok:
                        est = float(fld["buy_amount"]) * float(fld["buy_price"]) * btcusdt
                    open_btc_val += est
        return open_usdt_val, open_btc_val, has_open_usdt, has_open_btc

    def _log_startup_banner(self):
        cfg = self.cfg
        tags = format_strategy_tags(cfg)
        s_min_disp = max(float(cfg.get("MIN_SLOT_USDT") or USD_ORDER_SIZE), float(cfg.get("MIN_ORDER_USDT", 6.0)))
        ws_disp = (
            "ON(@bookTicker)"
            if (bool(cfg.get("WS_EXIT_ENABLE", True)) and self.ws_exit_mgr.is_available())
            else ("FALLBACK_60S(no websocket-client)" if bool(cfg.get("WS_EXIT_ENABLE", True)) else "OFF")
        )
        mlog.info(
            "* Start trade (Iter 112 Final %s — %s + WS Exits | WS=%s | AutoBal=%s S_min=$%.2f BTC_Quote=%s | "
            "Cap: A<=%d %s(Min1h=$%.0fk) B<=%dx%.0f%% VolCap=%s AltBr50=%s BOCPD=%s VolEnt=%s MFDFA=%s ZBNS=%s | %s LiqRank=%s VolReg=%s Ret6ATR=%s "
            "PerpOnly=%s FR=%s Skew15=%s | SL=%.1fx BE=%.2fR(+%.2fR) Climax=%s Stag=%.0fh A_BE=%s A_Exit=%s "
            "ParTrail=%s(%.1fR/k=%.2f/min=%.2f) T1vw=%s | FEE=%.2f%% Flow=%d Loop=%ds) *",
            tags["profile_label"],
            TIMEFRAME6,
            ws_disp,
            bool(cfg.get("AUTO_BALANCE_MODE", True)),
            s_min_disp,
            bool(cfg.get("ALLOW_BTC_QUOTE_TRADING", True)),
            int(cfg["MAX_A_SLOTS"]),
            tags["a_sizing"],
            float(cfg["MIN_1H_USDT_VOL"]) / 1000.0,
            int(cfg["MAX_B_SLOTS"]),
            float(cfg["B_ALLOC_PCT"]) * 100.0,
            tags["volcap"],
            tags["alt_breadth"],
            tags["bocpd"],
            tags["vol_ent"],
            tags["mfdfa"],
            tags["zbns"],
            tags["b_natr_ret"],
            tags["liq_rank"],
            tags["vol_regime"],
            tags["ret6_atr"],
            tags["perp_only"],
            tags["funding"],
            tags["skew15"],
            float(cfg["B_SL_ATR_1H_MULT"]),
            float(cfg["B_BE_TRIGGER_R"]),
            float(cfg.get("B_BE_FLOOR_R", 0.08)),
            bool(cfg.get("B_CLIMAX_TRAIL_ENABLE", False)),
            float(cfg.get("B_STAG_EXIT_HOURS") or 0.0),
            tags["a_be"],
            tags["a_exit"],
            bool(cfg.get("B_PARABOLIC_TRAIL_ENABLE", False)),
            float(cfg.get("B_TRAIL_PARABOLIC_START_R", 2.50)),
            float(cfg.get("B_TRAIL_PARABOLIC_K", 0.18)),
            float(cfg.get("B_TRAIL_MIN_MULT", 1.15)),
            tags["t1_vwap"],
            float(FEE),
            int(FLOWS),
            int(MIN_LOOP_TIME),
        )
        if USE_OPEN_CANDLES:
            mlog.warning(
                "В binance_config.py задано USE_OPEN_CANDLES=True, но стратегия Iter 112 принудительно использует "
                "строго закрытые %s-свечи (0%% look-ahead). Рекомендуется установить USE_OPEN_CANDLES = False.",
                TIMEFRAME6,
            )

    def run(self):
        cfg = self.cfg
        if os.name == "nt":
            try:
                if ctypes.windll.shell32.IsUserAnAdmin():
                    os.system("w32tm /resync")
                else:
                    ctypes.windll.shell32.ShellExecuteW(None, "runas", "w32tm", "/resync", None, 0)
            except Exception:
                pass

        self.store.initialize()
        self._load_last_scanned_1h_ms()
        self._log_startup_banner()
        volcap_disp = format_strategy_tags(cfg)["volcap"]

        try:
            bnbusdt, _ = self.gateway.get_book_ticker("BNBUSDT")
            if bnbusdt > 0.0:
                self.gateway.clean_dust_assets(bnbusdt, protected_quotes=QUOTE)
        except Exception:
            pass
        self.gateway.get_delisted_symbols(quotes=QUOTE)

        with ThreadPoolExecutor(max_workers=FLOWS) as executor:
            while True:
                try:
                    self.d_price, self.n_orders = 0.0, 0
                    loop_start = time.time()
                    now_utc = datetime.now(timezone.utc)
                    expected_closed_1h_ms = (int(now_utc.timestamp() // 3600) - 1) * 3_600_000
                    self.hour_edge = now_utc.minute in (59, 0)

                    btcusdt, _ = self.gateway.get_book_ticker("BTCUSDT")
                    if btcusdt <= 0.0:
                        raise ValueError(f"Invalid BTCUSDT bidPrice: {btcusdt}")
                    exchange_info = self.gateway.get_exchange_info()

                    # 1. Ежеминутное сопровождение открытых позиций Engine A и Engine B
                    open_orders_before = self.store.get_open_orders()
                    had_open_before = bool(open_orders_before)
                    snap = self.gateway.get_account_snapshot(retries=3)
                    account_balances = dict(snap["usdt_map"])
                    if open_orders_before:
                        self.process_orders(open_orders_before, btcusdt, account_balances)
                    self._sync_ws_exit_subscriptions(btcusdt=btcusdt)

                    # 2. Если были открытые позиции (возможны закрытия) — обновляем снимок аккаунта после process_orders
                    if had_open_before:
                        snap = self.gateway.get_account_snapshot(retries=2)
                        account_balances = dict(snap["usdt_map"])

                    grand_usdt_total = float(snap["grand_total_usdt"])
                    self.balance_fetch_ok = bool(snap["account_ok"] or snap["valuation_ok"])
                    if snap["permissions"]:
                        self.account_perms_cache = set(snap["permissions"])

                    running_pairs = self.store.get_running_pairs()
                    open_orders_after = self.store.get_open_orders()
                    spot_free = snap["free"]
                    spot_locked = snap["locked"]

                    free_usdt = float(spot_free.get("USDT", 0.0)) if snap["account_ok"] else float(account_balances.get("USDT", 0.0))
                    raw_free_btc = (
                        float(spot_free.get("BTC", 0.0))
                        if snap["account_ok"]
                        else (float(account_balances.get("BTC", 0.0)) / max(btcusdt, 1e-8))
                    )
                    btc_reserve_btc = max(0.0, float(cfg.get("BTC_RESERVE_BTC", 0.0)))
                    free_btc_usdt = max(0.0, raw_free_btc - btc_reserve_btc) * btcusdt

                    open_usdt_val, open_btc_val, has_open_usdt, has_open_btc = self._compute_open_pool_values(
                        open_orders_after, account_balances, snap["valuation_ok"], btcusdt
                    )
                    locked_usdt = float(spot_locked.get("USDT", 0.0)) if (has_open_usdt and snap["account_ok"]) else 0.0
                    locked_btc_usdt = float(spot_locked.get("BTC", 0.0)) * btcusdt if (has_open_btc and snap["account_ok"]) else 0.0

                    meta_snap = self.store.get_all_trade_meta()
                    balance_plan = compute_balance_trading_plan(
                        free_usdt=free_usdt,
                        free_btc_usdt=free_btc_usdt,
                        open_usdt_val=open_usdt_val,
                        open_btc_val=open_btc_val,
                        locked_usdt=locked_usdt,
                        locked_btc_usdt=locked_btc_usdt,
                        running_pairs=running_pairs,
                        active_trade_meta=meta_snap,
                        cfg=cfg,
                        default_slot_usdt=float(USD_ORDER_SIZE),
                    )
                    pu = balance_plan["pools"]["USDT"]
                    pb = balance_plan["pools"]["BTC"]
                    bot_equity_usdt = float(balance_plan["total_equity_usdt"])
                    self.last_free_usdt = free_usdt
                    self.last_free_btc_usdt = free_btc_usdt
                    self.last_min_cash_usdt = float(pu["min_cash_usdt"])
                    self.last_min_cash_btc_usdt = float(pb["min_cash_usdt"])

                    plan_sig = (
                        balance_plan["mode"],
                        pu["profile"], pu["max_slots"], pu["a_alloc_pct"], pu["b_alloc_pct"],
                        pb["profile"], pb["max_slots"], pb["a_alloc_pct"], pb["b_alloc_pct"],
                    )
                    if self.balance_fetch_ok and plan_sig != self._last_logged_plan_sig:
                        self._last_logged_plan_sig = plan_sig
                        mlog.info(
                            "[AUTO-MODE] Mode=%s (S_min=$%.2f, VolCap=%s) | "
                            "USDT: Eq=$%.2f Free=$%.2f -> %s (A=%.1f%%x%d, B<=%.0f%%x%d) | "
                            "BTC: Eq=$%.2f Free=$%.2f -> %s (A=%.1f%%x%d, B<=%.0f%%x%d)",
                            balance_plan["mode"], balance_plan["s_min_usdt"], volcap_disp,
                            pu["equity_usdt"], pu["free_usdt"], pu["profile"],
                            pu["a_alloc_pct"] * 100.0, pu["max_a_slots"], pu["b_alloc_pct"] * 100.0, pu["max_b_slots"],
                            pb["equity_usdt"], pb["free_usdt"], pb["profile"],
                            pb["a_alloc_pct"] * 100.0, pb["max_a_slots"], pb["b_alloc_pct"] * 100.0, pb["max_b_slots"],
                        )

                    if self.balance_fetch_ok:
                        self.no_usdt = not (pu["active"] and pu["has_cash"])
                        self.no_btc = not (pb["active"] and pb["has_cash"])
                        if snap["valuation_ok"]:
                            self.no_bnb = float(account_balances.get("BNB", 0.0)) < float(BNB_THRESHOLD)
                        elif snap["account_ok"]:
                            bnb_qty = float(spot_free.get("BNB", 0.0)) + float(spot_locked.get("BNB", 0.0))
                            if bnb_qty <= 0.0:
                                self.no_bnb = True
                            else:
                                try:
                                    bnb_px, _ = self.gateway.get_book_ticker("BNBUSDT")
                                    self.no_bnb = (bnb_qty * bnb_px) < float(BNB_THRESHOLD)
                                except Exception:
                                    self.no_bnb = False
                        else:
                            self.no_bnb = False

                    # 3. Авто-пополнение BNB на комиссии при необходимости
                    bnb_quote_spent, bnb_usdt_spent = self._buy_bnb_if_low(btcusdt)
                    if bnb_quote_spent and bnb_usdt_spent > 0.0:
                        if bnb_quote_spent == "USDT":
                            free_usdt = max(0.0, free_usdt - bnb_usdt_spent)
                        elif bnb_quote_spent == "BTC":
                            free_btc_usdt = max(0.0, free_btc_usdt - bnb_usdt_spent)
                        balance_plan = compute_balance_trading_plan(
                            free_usdt=free_usdt,
                            free_btc_usdt=free_btc_usdt,
                            open_usdt_val=open_usdt_val,
                            open_btc_val=open_btc_val,
                            locked_usdt=locked_usdt,
                            locked_btc_usdt=locked_btc_usdt,
                            running_pairs=running_pairs,
                            active_trade_meta=meta_snap,
                            cfg=cfg,
                            default_slot_usdt=float(USD_ORDER_SIZE),
                        )
                        pu = balance_plan["pools"]["USDT"]
                        pb = balance_plan["pools"]["BTC"]
                        bot_equity_usdt = float(balance_plan["total_equity_usdt"])
                        self.last_free_usdt = free_usdt
                        self.last_free_btc_usdt = free_btc_usdt
                        self.last_min_cash_usdt = float(pu["min_cash_usdt"])
                        self.last_min_cash_btc_usdt = float(pb["min_cash_usdt"])
                        self.no_usdt = not (pu["active"] and pu["has_cash"])
                        self.no_btc = not (pb["active"] and pb["has_cash"])

                    # 4. Единый часовой срез рынка Engine A + Engine B
                    delisted = self.gateway.get_delisted_symbols(quotes=QUOTE)
                    restricted = self.gateway.get_restricted_pairs()
                    active_quotes = list(balance_plan["active_quotes"])
                    if active_quotes:
                        all_pairs_set = {
                            elem["symbol"]
                            for elem in exchange_info["symbols"]
                            if elem.get("status") == "TRADING"
                            and "MARKET" in (elem.get("orderTypes") or ())
                            and elem.get("baseAsset") not in FIAT
                            and elem.get("quoteAsset") in active_quotes
                            and elem.get("symbol") not in delisted
                            and elem.get("symbol") not in restricted
                            and elem.get("symbol") != "BTCUSDT"
                            and not str(elem.get("baseAsset", "")).endswith(("UP", "DOWN", "BULL", "BEAR"))
                            and is_symbol_permitted(elem, self.account_perms_cache)
                        }
                        all_pairs = sorted(x for x in all_pairs_set if not x.startswith("BUSD") and not x.endswith("BUSD"))
                    else:
                        all_pairs = []

                    self.run_hourly_dual_scan(
                        executor,
                        all_pairs,
                        running_pairs,
                        btcusdt,
                        total_equity_usdt=bot_equity_usdt,
                        balance_plan=balance_plan,
                    )
                    self._sync_ws_exit_subscriptions(btcusdt=btcusdt)

                    sign2 = "+$" if self.d_price >= 0.0 else "-$"
                    sign3 = "+" if self.btc_up else ("-" if self.btc_dn else "=")
                    dyn_max_slots = int(balance_plan["total_max_slots"])
                    clog.info(
                        "Total: $%0.2f (Mode:%s | USDT:$%.2f[%d/%d] BTC:$%.2f[%d/%d]) %s%0.2f in %d/%d orders. BTC:$%.0f/%s n=%.2f.",
                        grand_usdt_total,
                        balance_plan["mode"],
                        pu["equity_usdt"], pu["open_slots"], pu["max_slots"],
                        pb["equity_usdt"], pb["open_slots"], pb["max_slots"],
                        sign2, abs(self.d_price),
                        self.n_orders, dyn_max_slots,
                        btcusdt, sign3, self.n_btc[-1],
                    )

                    loop_time = time.time() - loop_start
                    need_hour_scan = (
                        self.last_scanned_1h_open_ms < expected_closed_1h_ms
                        and balance_plan["mode"] != "EXIT_ONLY"
                        and not (self.no_usdt and self.no_btc)
                    )
                    edge_fast_poll = self.hour_edge and (need_hour_scan or now_utc.minute == 59)
                    target_loop_sec = min(float(MIN_LOOP_TIME), 10.0) if edge_fast_poll else float(MIN_LOOP_TIME)
                    if loop_time < target_loop_sec:
                        if self._ws_wake_event.wait(timeout=max(0.1, target_loop_sec - loop_time)):
                            self._ws_wake_event.clear()

                    ws_st = self.ws_exit_mgr.get_status()
                    ws_tag = (
                        f"ON({ws_st['active']})"
                        if ws_st["connected"]
                        else (f"WAIT({ws_st['desired']})" if ws_st["desired"] > 0 else "IDLE")
                    )
                    clog.info(
                        "Loop: %3.0fs | Mode=%s | WS=%s | Active1h=%d | AvgNATR1h=%.2f%% | RAM=%dMiB | Slots=%d/%d",
                        time.time() - loop_start,
                        balance_plan["mode"],
                        ws_tag,
                        self.n_pairs,
                        self.natr_avg,
                        int(memory_usage()[0]),
                        self.n_orders,
                        dyn_max_slots,
                    )
                except Exception as exc:
                    self.handle_exception(exc)
                finally:
                    gc.collect()


if __name__ == "__main__":
    bot = None
    try:
        bot = TradingBot()
        bot.run()
    except KeyboardInterrupt:
        mlog.info("Остановка бота по KeyboardInterrupt.")
    except Exception as exc:
        mlog.critical("Fatal error: %s", exc)
        sys.exit(1)
    finally:
        if bot is not None:
            bot.stop()
