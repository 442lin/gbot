"""
Модуль 1: strategy_core.py — Чистое математическое и конфигурационное ядро стратегии (Iter 112 Final — C4).

Принципы:
  - 0 сетевых вызовов, 0 файлового/БД I/O, 0 зависимости от binance_config.py.
  - Единый источник правды (Single Source of Truth) для живого бота (binance_bot.py)
    и бэктестера (backtest_all_pairs.py) — гарантирует 100% алгоритмический паритет.
  - Все fallback-значения строго синхронизированы с DEFAULT_STRATEGY_CONFIG (Iter 112 Final — C4).
"""

from decimal import Decimal
import math
import numpy as np

try:
    from scipy.signal import lfilter as _scipy_lfilter
except Exception:
    _scipy_lfilter = None

try:
    import pandas as _pd
except Exception:
    _pd = None


# =========================================================================
# ЕДИНАЯ КОНФИГУРАЦИЯ ДВУХДВИГАТЕЛЬНОЙ СИСТЕМЫ (ИТЕРАЦИЯ 112 FINAL — PureATR + OS-Scaled Engine A)
#   Engine A (C6_BUYBACK5_BTC v3)   : Выкуп рыночных каскадов (до 2 слотов, OS[20..70%]->[20..40%], Min1h=$150k, Late BE +0.15R)
#   Engine B (P3_SPOT_ACCUM_RUNNER) : Спот-накопление ALL + PureATR(NATR>=1.30%, ret6>=0%) + VolReg[4..15]x
#                                     + ret6h/NATR[3.5..6.5] + Perp-Only FR[-0.005..+0.02]%
#                                     + Potential VolCap[2.0..3.4]%(<=80%) + AltBreadth_EMA50(<40%->x0.70)
#                                     + SL 2.3x / BE 0.50R(+0.08R) / Par 2.5R
# =========================================================================
DEFAULT_STRATEGY_CONFIG = {
    # --- Портфель и динамический 100%-аллокатор капитала (0% плеча) ---
    "MAX_SLOTS": 5,
    "MAX_A_SLOTS": 2,
    "MAX_B_SLOTS": 2,
    "DYNAMIC_EQUITY_SIZING": True,
    "A_ALLOC_PCT": 0.25,
    "A_OS_SIZING_MODE": "continuous",  # Итер. 112 Final (C4): "continuous" | "step" | "flat"
    "A_ALLOC_MIN": 0.20,               # Нижняя доля слота Engine A (при OS <= 20%)
    "A_ALLOC_MAX": 0.40,               # Верхняя доля слота Engine A (при OS >= 70%)
    "A_OS_LO": 20.0,                   # Нижняя граница ширины перепроданности OS%, %
    "A_OS_HI": 70.0,                   # Верхняя граница ширины перепроданности OS%, %
    "A_OS_THR": 50.0,                  # Порог переключения для режима "step"
    "B_ALLOC_PCT": 0.80,
    "B_RISK_CAP_PCT": 3.0,
    "B_CONVICTION_VOLCAP_MODE": "potential",
    "B_POT_MIN_RISK_PCT": 2.0,
    "B_POT_MAX_RISK_PCT": 3.4,
    "B_CONV_LOW_VR": 5.5,
    "B_CONV_HIGH_VR": 8.5,
    "B_CONV_LOW_MULT": 0.70,
    "B_CONV_HIGH_MULT": 1.15,
    "B_CONV_MIN_RISK_PCT": 2.5,
    "B_CONV_MAX_RISK_PCT": 4.8,
    "MIN_ALLOC_EQUITY_PCT": 0.05,
    "MIN_ORDER_USDT": 6.0,
    "AUTO_BALANCE_MODE": True,
    "MIN_SLOT_USDT": None,
    "ALLOW_BTC_QUOTE_TRADING": True,
    "BTC_RESERVE_BTC": 0.0,
    "ALLOW_CROSS_QUOTE_EXIT": False,
    "USDT_ONLY": True,
    "ENABLE_ENGINE_A": True,
    "ENABLE_ENGINE_B": True,
    "ENABLE_PARTIAL_TP": False,
    "STATE_FILE": "active_trades_state.json",

    # --- Общие параметры сканера и анти-обвала BTC ---
    "BTC_MAX_DROP_1H_PCT": -2.50,
    "MIN_5M_USDT_VOL": 7500.0,
    "MIN_1H_USDT_VOL": 150000.0,
    "MIN_1H_AWAKENING_MULT": 1.50,
    "PREFILTER_24H_USDT_VOL": 500000.0,
    "MAX_ORDERBOOK_SPREAD_PCT": 0.35,
    "SCAN_1H_LIMIT": 200,
    "COOLDOWN_SEC": 3600.0,
    "B_COOLDOWN_SEC": 21600.0,
    "B_BE_COOLDOWN_SEC": 1800.0,       # 30 мин после B_BE (позволяет подобрать 2-ю волну через час; SL/STAG/TRAIL = 6ч)

    # --- ENGINE A: C6_BUYBACK5_BTC v2 ---
    "MIN_BREADTH_PCT": 10.0,
    "MIN_BREADTH_COUNT": 8,
    "MIN_BUYBACK_SIGNALS": 5,
    "MIN_NATR_1H_PCT": 2.00,
    "MAX_NATR_1H_PCT": 6.00,
    "MAX_RSI_4_1H": 20.0,
    "MIN_DEV_EMA20_ATR": 1.80,
    "MIN_VOL_RATIO_1H": 1.30,
    "MIN_LOWER_WICK_1H": 0.35,
    "REQUIRE_BTC_STABILIZED": True,
    "BREADTH_RSI4_MAX": 22.0,
    "BREADTH_DEV_ATR_MIN": 1.50,
    "SL_ATR_1H_MULT": 2.00,
    "TP_ATR_1H_CAP": 7.00,             # No-EMA20 + Post-BE ATR Trail (геометрический центр плато 9/9 на Binance + Cross Bybit)
    "A_KEEP_EMA20_TP": False,          # Снятие раннего потолка EMA20_1h в пользу TP_ATR_1H_CAP + Post-BE ATR Trail
    "MIN_TP_NET_BUFFER_PCT": 0.50,
    "A_LATE_BE_ENABLE": True,
    "A_LATE_BE_TP_FRAC": 0.70,
    "A_LATE_BE_REF_CAP_ATR": 3.50,     # Опорный ATR-потолок для prog_frac Late BE (сохраняет момент активации BE)
    "A_LATE_BE_R": 0.65,
    "A_LATE_BE_FLOOR_R": 0.15,         # Итер. 112 Final (C4): полка безубытка A_BE = be_exact + 0.15R
    "A_POST_BE_TRAIL_ENABLE": True,    # Адаптивный ATR-трейлинг Engine A строго после активации Late BE
    "A_POST_BE_TRAIL_ATR_MULT": 1.80,  # Ширина Post-BE ATR-трейлинга Engine A (1.8 * entry_atr_1h, 0% чувствительности к start_r)
    "A_POST_BE_TRAIL_START_R": 0.65,   # Минимальный чистый MFE (в R) для поджима Post-BE ATR-трейлинга
    "MAX_HOLD_HOURS": 24.0,
    "RANK_BY": "dev_pct",

    # --- ENGINE B: P3_SPOT_ACCUM_RUNNER ---
    "B_MIN_TB_SHARE_6H": 0.56,
    "B_USE_OHLCV_TB_PROXY": False,
    "B_MIN_VOL_REGIME_6H": 4.00,
    "B_MAX_VOL_REGIME_6H": 15.00,
    "B_MIN_RET_6H_PCT": 0.00,
    "B_MAX_RET_6H_PCT": 22.00,
    "B_MIN_RET_6H_ATR": 3.50,
    "B_MAX_RET_6H_ATR": 6.50,
    "B_MAX_SPIKE_RATIO": 0.48,
    "B_MIN_CLOSE_POS_24H": 0.78,
    "B_MAX_UPPER_WICK_1H": 0.25,
    "B_MIN_NATR_1H_PCT": 1.30,
    "B_MAX_NATR_1H_PCT": 99.00,
    "B_MIN_QV_24H_USDT": 1000000.0,
    "B_MIN_QV_6H_USDT": 500000.0,
    "B_LIQ_RANK_MAX": None,
    "B_SL_ATR_1H_MULT": 2.30,
    "B_BE_TRIGGER_R": 0.50,
    "B_BE_FLOOR_R": 0.08,
    "B_TRAIL_ACTIVATE_R": 1.30,
    "B_TRAIL_ATR_1H_MULT": 2.20,
    "B_TRAIL_ATR_CAP_MULT": 1.50,
    "B_PARABOLIC_TRAIL_ENABLE": True,
    "B_TRAIL_PARABOLIC_START_R": 2.50,
    "B_TRAIL_PARABOLIC_K": 0.18,
    "B_TRAIL_MIN_MULT": 1.15,
    "B_CLIMAX_TRAIL_ENABLE": True,
    "B_CLIMAX_MIN_R": 1.50,
    "B_CLIMAX_TRAIL_MULT": 1.20,
    "B_CLIMAX_UPPER_WICK": 0.45,
    "B_CLIMAX_BEAR_VOL_RATIO": 2.00,
    "B_STAG_EXIT_HOURS": 8.0,
    "B_BRUSS_5M_ENABLE": False,
    "B_BRUSS_5M_MIN_MFE_R": 4.00,
    "B_BRUSS_5M_OBS_HOURS": 1.00,
    "B_BRUSS_5M_HILB_W": 16,
    "B_BRUSS_5M_FREQ_RATIO": 1.50,
    "B_BRUSS_5M_NEAR_PEAK_HIGH": 0.999,
    "B_BRUSS_5M_NEAR_PEAK_CLOSE": 0.985,
    "B_T1_VWAP_ENABLE": True,
    "B_T1_VWAP_MIN_MFE_R": 4.00,
    "B_T1_VWAP_OBS_HOURS": 0.166,
    "B_T1_VWAP_RS_BTC_24_MIN": 5.80,
    "B_T1_VWAP_24_Z_MIN": 3.00,
    "B_T1_VWAP_WIN_5M": 24,
    "B_T1_VWAP_ATR_PERIOD": 14,
    "B_REQUIRE_FUTURES_PERP": True,
    "B_MIN_FUNDING_RATE_PCT": -0.005,
    "B_MAX_FUNDING_RATE_PCT": 0.02,
    "B_MAX_SKEW_15M": None,
    "B_SKEW_15M_WINDOW": 36,
    "B_BTC_EMA_PERIOD": 50,
    "B_BTC_BEAR_SCALE": 1.00,
    "B_ALT_BREADTH_MODE": "step",
    "B_ALT_BREADTH_EMA_PERIOD": 50,
    "B_ALT_BREADTH_THR": 40.0,
    "B_ALT_BREADTH_SCALE": 0.70,
    "B_ALT_BREADTH_CONT_MIN": 0.60,
    "B_ALT_BREADTH_CONT_REF": 50.0,
    "B_BOCPD_MODE": "veto",           # Pure BOCPD: "veto" (>0.08 пропуск, 8/8 окон) | "step" (>0.08->x0.50) | "continuous" | "off"
    "B_BOCPD_THR": 0.08,              # Порог вероятности свежего слома режима P(rl <= horizon)
    "B_BOCPD_SCALE": 0.50,            # Множитель сайзинга Engine B в режиме "step"
    "B_BOCPD_CONT_LO": 0.06,          # Нижний порог для режима "continuous"
    "B_BOCPD_CONT_HI": 0.16,          # Верхний порог для режима "continuous"
    "B_BOCPD_CONT_MIN": 0.40,         # Минимальный множитель в режиме "continuous"
    "B_BOCPD_LAMBDA": 72.0,           # Прайор длины режима, часов (устойчивое плато 48..96)
    "B_BOCPD_HORIZON": 6,             # Горизонт свежего слома, часов (устойчивое плато 4..8)
    "B_BOCPD_RMT_WIN": 72,            # Окно RMT корреляционной матрицы Top-N пар, часов
    "B_BOCPD_RMT_TOP_N": 60,          # Число самых ликвидных USDT-пар для RMT AR1
    "B_BOCPD_HURST_WIN": 96,          # Окно DFA-1 показателя Херста рынка, часов
    "B_VOL_ENT_MODE": "step",         # VolTimeEnt 5m (10_BN_88_120_93): "step" | "continuous" | "off"
    "B_VOL_ENT_WIN_5M": 72,           # Окно временной энтропии 5m оборота (72 бара = 6h, родное окно Engine B)
    "B_VOL_ENT_THR": 0.88,            # Порог верхнего квартиля органического накопления
    "B_VOL_ENT_HI_SCALE": 1.20,       # Множитель веса Engine B при vol_time_ent >= thr
    "B_VOL_ENT_LO_SCALE": 0.93,       # Мягкое демпфирование при vol_time_ent < thr (бюджетно-нейтральный сдвиг)
    "B_VOL_ENT_CAP": 0.95,            # Потолок доли пула после буста (сохраняет >= 5% свободного кэша)
    "B_VOL_ENT_CONT_LO": 0.84,        # Нижняя граница для режима "continuous"
    "B_VOL_ENT_CONT_HI": 0.90,        # Верхняя граница для режима "continuous"
    "B_MFDFA_MODE": "step",           # MF-DFA 5m хвостовой демпфер (4_DH2_60_D50): "step" | "ramp" | "veto" | "off"
    "B_MFDFA_WIN_5M": 144,            # Окно 5m лог-доходностей для MF-DFA (144 бара = 12h, 0% look-ahead)
    "B_MFDFA_THR": 0.60,              # Порог верхнего хвоста ширины мультифрактального спектра dh2 = h(-2)-h(+2)
    "B_MFDFA_SCALE": 0.50,            # Множитель веса Engine B при mf_dh2 > thr в режиме "step" (центр плато P1)
    "B_MFDFA_RAMP_LO": 0.50,          # Нижняя граница плавной рампы в режиме "ramp"
    "B_MFDFA_RAMP_HI": 0.75,          # Верхняя граница плавной рампы в режиме "ramp"
    "B_MFDFA_RAMP_MIN": 0.40,         # Минимальный множитель в режиме "ramp"
    "B_ZBNS_MODE": "veto",            # Jump Z_BNS 5m (2_ZBNS144_30_VETO): "veto" (>3.00 пропуск) | "step" | "ramp" | "off"
    "B_ZBNS_WIN_5M": 144,             # Окно 5m лог-доходностей для BNS/Huang-Tauchen Jump Z (144 бара = 12h, 0% look-ahead)
    "B_ZBNS_THR": 3.00,               # Канонический 3-сигма порог скачковой компоненты (центр плато 2.80..3.20)
    "B_ZBNS_SCALE": 0.50,             # Множитель веса Engine B при jump_zbns > thr в режиме "step"
    "B_ZBNS_RAMP_LO": 2.40,           # Нижняя граница плавной рампы в режиме "ramp"
    "B_ZBNS_RAMP_HI": 3.60,           # Верхняя граница плавной рампы в режиме "ramp"
    "B_ZBNS_RAMP_MIN": 0.40,          # Минимальный множитель в режиме "ramp"
    "B_MAX_HOLD_HOURS": 72.0,

    # --- Сопровождение выходов через WebSocket @bookTicker ---
    "WS_EXIT_ENABLE": True,
    "WS_EXIT_THROTTLE_SEC": 0.25,
    "WS_1H_CACHE_TTL_SEC": 180.0,
    "WS_STATE_SAVE_INTERVAL_SEC": 5.0,
}


def build_strategy_config(overrides=None):
    """Возвращает валидированную копию конфигурации стратегии с применением пользовательских переопределений."""
    cfg = dict(DEFAULT_STRATEGY_CONFIG)
    if isinstance(overrides, dict) and overrides:
        cfg.update(overrides)
    if int(cfg["MAX_SLOTS"]) < 1:
        raise ValueError(f"MAX_SLOTS must be >= 1, got {cfg['MAX_SLOTS']}")
    if int(cfg["MAX_A_SLOTS"]) < 1 or int(cfg["MAX_B_SLOTS"]) < 1:
        raise ValueError("MAX_A_SLOTS and MAX_B_SLOTS must be >= 1")
    if not (0.0 < float(cfg["A_ALLOC_PCT"]) <= 1.0) or not (0.0 < float(cfg["B_ALLOC_PCT"]) <= 1.0):
        raise ValueError("A_ALLOC_PCT and B_ALLOC_PCT must be in (0.0, 1.0]")
    if float(cfg["B_POT_MAX_RISK_PCT"]) < float(cfg["B_POT_MIN_RISK_PCT"]):
        raise ValueError("B_POT_MAX_RISK_PCT must be >= B_POT_MIN_RISK_PCT")
    if float(cfg["SL_ATR_1H_MULT"]) <= 0.0 or float(cfg["B_SL_ATR_1H_MULT"]) <= 0.0:
        raise ValueError("SL_ATR_1H_MULT and B_SL_ATR_1H_MULT must be > 0")
    if float(cfg.get("B_MIN_NATR_1H_PCT", 0.0)) < 0.0 or float(cfg.get("B_MIN_RET_6H_PCT", 0.0)) < 0.0:
        raise ValueError("B_MIN_NATR_1H_PCT and B_MIN_RET_6H_PCT must be >= 0")
    if str(cfg.get("B_ALT_BREADTH_MODE", "step")).lower() not in ("step", "continuous", "off", "none", "false", "0"):
        raise ValueError(f"Unsupported B_ALT_BREADTH_MODE: {cfg.get('B_ALT_BREADTH_MODE')}")
    if str(cfg.get("A_OS_SIZING_MODE", "continuous")).lower() not in ("continuous", "step", "flat", "off", "none", "false", "0"):
        raise ValueError(f"Unsupported A_OS_SIZING_MODE: {cfg.get('A_OS_SIZING_MODE')}")
    a_min = float(cfg.get("A_ALLOC_MIN", 0.20))
    a_max = float(cfg.get("A_ALLOC_MAX", 0.40))
    if not (0.0 < a_min <= a_max <= 1.0):
        raise ValueError(f"A_ALLOC_MIN/A_ALLOC_MAX must satisfy 0 < min <= max <= 1, got {a_min}/{a_max}")
    if float(cfg.get("A_OS_HI", 70.0)) <= float(cfg.get("A_OS_LO", 20.0)):
        raise ValueError("A_OS_HI must be > A_OS_LO")
    if float(cfg.get("TP_ATR_1H_CAP", 7.00)) < 0.0:
        raise ValueError("TP_ATR_1H_CAP must be >= 0")
    if float(cfg.get("A_LATE_BE_REF_CAP_ATR", 3.50)) < 0.0:
        raise ValueError("A_LATE_BE_REF_CAP_ATR must be >= 0")
    if float(cfg.get("A_LATE_BE_FLOOR_R", 0.15)) < 0.0:
        raise ValueError("A_LATE_BE_FLOOR_R must be >= 0")
    if float(cfg.get("A_POST_BE_TRAIL_ATR_MULT", 1.80)) < 0.0:
        raise ValueError("A_POST_BE_TRAIL_ATR_MULT must be >= 0")
    if float(cfg.get("A_POST_BE_TRAIL_START_R", 0.65)) < 0.0:
        raise ValueError("A_POST_BE_TRAIL_START_R must be >= 0")
    if float(cfg.get("B_BRUSS_5M_MIN_MFE_R", 4.00)) < 0.0:
        raise ValueError("B_BRUSS_5M_MIN_MFE_R must be >= 0")
    if float(cfg.get("B_BRUSS_5M_OBS_HOURS", 1.00)) < 0.0:
        raise ValueError("B_BRUSS_5M_OBS_HOURS must be >= 0")
    if int(cfg.get("B_BRUSS_5M_HILB_W", 16)) < 10:
        raise ValueError("B_BRUSS_5M_HILB_W must be >= 10")
    if float(cfg.get("B_BRUSS_5M_FREQ_RATIO", 1.50)) <= 0.0:
        raise ValueError("B_BRUSS_5M_FREQ_RATIO must be > 0")
    if float(cfg.get("B_T1_VWAP_MIN_MFE_R", 4.00)) < 0.0:
        raise ValueError("B_T1_VWAP_MIN_MFE_R must be >= 0")
    if float(cfg.get("B_T1_VWAP_OBS_HOURS", 0.166)) < 0.0:
        raise ValueError("B_T1_VWAP_OBS_HOURS must be >= 0")
    if float(cfg.get("B_T1_VWAP_RS_BTC_24_MIN", 5.80)) <= 0.0:
        raise ValueError("B_T1_VWAP_RS_BTC_24_MIN must be > 0")
    if float(cfg.get("B_T1_VWAP_24_Z_MIN", 3.00)) <= 0.0:
        raise ValueError("B_T1_VWAP_24_Z_MIN must be > 0")
    if int(cfg.get("B_T1_VWAP_WIN_5M", 24)) < 4:
        raise ValueError("B_T1_VWAP_WIN_5M must be >= 4")
    if int(cfg.get("B_T1_VWAP_ATR_PERIOD", 14)) < 2:
        raise ValueError("B_T1_VWAP_ATR_PERIOD must be >= 2")
    if str(cfg.get("B_BOCPD_MODE", "veto")).lower() not in ("step", "veto", "continuous", "off", "none", "false", "0"):
        raise ValueError(f"Unsupported B_BOCPD_MODE: {cfg.get('B_BOCPD_MODE')}")
    if not (0.0 <= float(cfg.get("B_BOCPD_THR", 0.08)) <= 1.0):
        raise ValueError("B_BOCPD_THR must be in [0.0, 1.0]")
    if not (0.0 <= float(cfg.get("B_BOCPD_SCALE", 0.50)) <= 1.0):
        raise ValueError("B_BOCPD_SCALE must be in [0.0, 1.0]")
    if float(cfg.get("B_BOCPD_LAMBDA", 72.0)) < 2.0:
        raise ValueError("B_BOCPD_LAMBDA must be >= 2.0")
    if int(cfg.get("B_BOCPD_HORIZON", 6)) < 1:
        raise ValueError("B_BOCPD_HORIZON must be >= 1")
    if int(cfg.get("B_BOCPD_RMT_WIN", 72)) < 24:
        raise ValueError("B_BOCPD_RMT_WIN must be >= 24")
    if int(cfg.get("B_BOCPD_HURST_WIN", 96)) < 48:
        raise ValueError("B_BOCPD_HURST_WIN must be >= 48")
    if str(cfg.get("B_VOL_ENT_MODE", "step")).lower() not in ("step", "continuous", "off", "none", "false", "0"):
        raise ValueError(f"Unsupported B_VOL_ENT_MODE: {cfg.get('B_VOL_ENT_MODE')}")
    if int(cfg.get("B_VOL_ENT_WIN_5M", 72)) < 12:
        raise ValueError("B_VOL_ENT_WIN_5M must be >= 12")
    if not (0.0 <= float(cfg.get("B_VOL_ENT_THR", 0.88)) <= 1.0):
        raise ValueError("B_VOL_ENT_THR must be in [0.0, 1.0]")
    if float(cfg.get("B_VOL_ENT_HI_SCALE", 1.20)) <= 0.0:
        raise ValueError("B_VOL_ENT_HI_SCALE must be > 0")
    if float(cfg.get("B_VOL_ENT_LO_SCALE", 0.93)) <= 0.0:
        raise ValueError("B_VOL_ENT_LO_SCALE must be > 0")
    if not (0.0 < float(cfg.get("B_VOL_ENT_CAP", 0.95)) <= 1.0):
        raise ValueError("B_VOL_ENT_CAP must be in (0.0, 1.0]")
    if str(cfg.get("B_MFDFA_MODE", "step")).lower() not in ("step", "ramp", "veto", "off", "none", "false", "0"):
        raise ValueError(f"Unsupported B_MFDFA_MODE: {cfg.get('B_MFDFA_MODE')}")
    if int(cfg.get("B_MFDFA_WIN_5M", 144)) < 48:
        raise ValueError("B_MFDFA_WIN_5M must be >= 48")
    if float(cfg.get("B_MFDFA_THR", 0.60)) < 0.0:
        raise ValueError("B_MFDFA_THR must be >= 0.0")
    if not (0.0 <= float(cfg.get("B_MFDFA_SCALE", 0.50)) <= 1.0):
        raise ValueError("B_MFDFA_SCALE must be in [0.0, 1.0]")
    if float(cfg.get("B_MFDFA_RAMP_HI", 0.75)) <= float(cfg.get("B_MFDFA_RAMP_LO", 0.50)):
        raise ValueError("B_MFDFA_RAMP_HI must be > B_MFDFA_RAMP_LO")
    if not (0.0 <= float(cfg.get("B_MFDFA_RAMP_MIN", 0.40)) <= 1.0):
        raise ValueError("B_MFDFA_RAMP_MIN must be in [0.0, 1.0]")
    if str(cfg.get("B_ZBNS_MODE", "veto")).lower() not in ("veto", "step", "ramp", "off", "none", "false", "0"):
        raise ValueError(f"Unsupported B_ZBNS_MODE: {cfg.get('B_ZBNS_MODE')}")
    if int(cfg.get("B_ZBNS_WIN_5M", 144)) < 24:
        raise ValueError("B_ZBNS_WIN_5M must be >= 24")
    if float(cfg.get("B_ZBNS_THR", 3.00)) <= 0.0:
        raise ValueError("B_ZBNS_THR must be > 0.0")
    if not (0.0 <= float(cfg.get("B_ZBNS_SCALE", 0.50)) <= 1.0):
        raise ValueError("B_ZBNS_SCALE must be in [0.0, 1.0]")
    if float(cfg.get("B_ZBNS_RAMP_HI", 3.60)) <= float(cfg.get("B_ZBNS_RAMP_LO", 2.40)):
        raise ValueError("B_ZBNS_RAMP_HI must be > B_ZBNS_RAMP_LO")
    if not (0.0 <= float(cfg.get("B_ZBNS_RAMP_MIN", 0.40)) <= 1.0):
        raise ValueError("B_ZBNS_RAMP_MIN must be in [0.0, 1.0]")
    return cfg


def format_strategy_tags(cfg):
    """Единый форматировщик тегов конфигурации для стартового баннера бота и шапки бэктеста."""
    cfg = cfg or DEFAULT_STRATEGY_CONFIG
    b_rc = float(cfg.get("B_RISK_CAP_PCT") or 0.0)
    conv = str(cfg.get("B_CONVICTION_VOLCAP_MODE", "off")).lower()
    if b_rc > 0.0 and conv == "potential":
        volcap = f"potential[{float(cfg.get('B_POT_MIN_RISK_PCT', 2.0)):.1f}..{float(cfg.get('B_POT_MAX_RISK_PCT', 3.4)):.1f}]%"
    else:
        volcap = f"{b_rc:.1f}%({conv})" if b_rc > 0.0 else "OFF"

    min_fr = cfg.get("B_MIN_FUNDING_RATE_PCT", None)
    max_fr = cfg.get("B_MAX_FUNDING_RATE_PCT", None)
    if min_fr is not None and max_fr is not None:
        fr = f"[{float(min_fr):+.3f}..{float(max_fr):+.2f}]%"
    elif max_fr is not None:
        fr = f"<={float(max_fr):+.2f}%"
    elif min_fr is not None:
        fr = f">={float(min_fr):+.2f}%"
    else:
        fr = "OFF"

    min_r6a = cfg.get("B_MIN_RET_6H_ATR", None)
    max_r6a = cfg.get("B_MAX_RET_6H_ATR", None)
    ret6_atr = f"[{float(min_r6a):.1f}..{float(max_r6a):.1f}]" if (min_r6a is not None and max_r6a is not None) else "OFF"

    min_vr = float(cfg.get("B_MIN_VOL_REGIME_6H", 4.0))
    max_vr = cfg.get("B_MAX_VOL_REGIME_6H", None)
    vol_reg = f"[{min_vr:.1f}..{float(max_vr):.1f}]x" if max_vr is not None else f">={min_vr:.1f}x"

    liq_rk = cfg.get("B_LIQ_RANK_MAX", None)
    liq_rank = f"Top-{int(liq_rk)}" if liq_rk is not None else "ALL"
    profile_label = f"Top-{int(liq_rk)}" if liq_rk is not None else "Adaptive ALL (Iter 112)"

    ab_mode = str(cfg.get("B_ALT_BREADTH_MODE", "step")).lower()
    if ab_mode == "step":
        alt_br = f"step(<{float(cfg.get('B_ALT_BREADTH_THR', 40.0)):.0f}%->x{float(cfg.get('B_ALT_BREADTH_SCALE', 0.70)):.2f})"
    elif ab_mode == "continuous":
        alt_br = f"cont([{float(cfg.get('B_ALT_BREADTH_CONT_MIN', 0.60)):.2f}..1.00]x)"
    else:
        alt_br = "OFF"

    min_natr = float(cfg.get("B_MIN_NATR_1H_PCT", 1.30))
    min_ret6 = float(cfg.get("B_MIN_RET_6H_PCT", 0.00))
    b_natr_ret = f"NATR>={min_natr:.2f}%(PureATR)" if min_ret6 <= 0.0 else f"NATR>={min_natr:.2f}%/r6>={min_ret6:.1f}%"

    a_os_mode = str(cfg.get("A_OS_SIZING_MODE", "continuous")).lower()
    if a_os_mode == "continuous":
        a_sizing = f"OS[{float(cfg.get('A_OS_LO', 20.0)):.0f}..{float(cfg.get('A_OS_HI', 70.0)):.0f}%]->[{float(cfg.get('A_ALLOC_MIN', 0.20))*100:.0f}..{float(cfg.get('A_ALLOC_MAX', 0.40))*100:.0f}%]"
    elif a_os_mode == "step":
        a_sizing = f"OS-step(>={float(cfg.get('A_OS_THR', 50.0)):.0f}%:{float(cfg.get('A_ALLOC_MIN', 0.20))*100:.0f}/{float(cfg.get('A_ALLOC_MAX', 0.40))*100:.0f}%)"
    else:
        a_sizing = f"flat({float(cfg.get('A_ALLOC_PCT', 0.25))*100:.0f}%)"
    a_be_str = f"ON(+{float(cfg.get('A_LATE_BE_FLOOR_R', 0.15)):.2f}R)" if bool(cfg.get("A_LATE_BE_ENABLE", True)) else "OFF"
    a_keep_ema = bool(cfg.get("A_KEEP_EMA20_TP", False))
    a_cap_m = float(cfg.get("TP_ATR_1H_CAP", 7.00))
    a_tr_on = bool(cfg.get("A_POST_BE_TRAIL_ENABLE", True))
    a_tr_m = float(cfg.get("A_POST_BE_TRAIL_ATR_MULT", 1.80))
    a_tr_sr = float(cfg.get("A_POST_BE_TRAIL_START_R", 0.65))
    a_tp_lbl = f"EMA20/cap{a_cap_m:.1f}A" if a_keep_ema else f"NoEMA/cap{a_cap_m:.1f}A"
    a_tr_lbl = f"+Tr{a_tr_m:.1f}x@{a_tr_sr:.2f}R" if a_tr_on else ""
    a_exit_str = f"{a_tp_lbl}{a_tr_lbl}"

    skew15 = f"<={float(cfg['B_MAX_SKEW_15M']):.1f}" if cfg.get("B_MAX_SKEW_15M") is not None else "OFF"
    bruss_5m = f"ON({float(cfg.get('B_BRUSS_5M_MIN_MFE_R', 4.00)):.1f}R)" if bool(cfg.get("B_BRUSS_5M_ENABLE", False)) else "OFF"
    t1_vwap = f"ON({float(cfg.get('B_T1_VWAP_MIN_MFE_R', 4.00)):.1f}R)" if bool(cfg.get("B_T1_VWAP_ENABLE", True)) else "OFF"
    bocpd_m = str(cfg.get("B_BOCPD_MODE", "off")).lower()
    if bocpd_m == "step":
        bocpd_tag = f"step(>{float(cfg.get('B_BOCPD_THR', 0.08)):.2f}->x{float(cfg.get('B_BOCPD_SCALE', 0.50)):.2f})"
    elif bocpd_m == "veto":
        bocpd_tag = f"veto(>{float(cfg.get('B_BOCPD_THR', 0.08)):.2f})"
    elif bocpd_m == "continuous":
        bocpd_tag = f"cont([{float(cfg.get('B_BOCPD_CONT_LO', 0.06)):.2f}..{float(cfg.get('B_BOCPD_CONT_HI', 0.16)):.2f}]->x{float(cfg.get('B_BOCPD_CONT_MIN', 0.40)):.2f})"
    else:
        bocpd_tag = "OFF"
    ve_m = str(cfg.get("B_VOL_ENT_MODE", "off")).lower()
    ve_cap_pct = float(cfg.get("B_VOL_ENT_CAP", 0.95)) * 100.0
    if ve_m == "step":
        vol_ent_tag = (
            f"BN(>={float(cfg.get('B_VOL_ENT_THR', 0.88)):.2f}:"
            f"x{float(cfg.get('B_VOL_ENT_HI_SCALE', 1.20)):.2f}/x{float(cfg.get('B_VOL_ENT_LO_SCALE', 0.93)):.2f},"
            f"cap{ve_cap_pct:.0f}%)"
        )
    elif ve_m == "continuous":
        vol_ent_tag = (
            f"cont([{float(cfg.get('B_VOL_ENT_CONT_LO', 0.84)):.2f}..{float(cfg.get('B_VOL_ENT_CONT_HI', 0.90)):.2f}]->"
            f"x{float(cfg.get('B_VOL_ENT_LO_SCALE', 0.93)):.2f}..x{float(cfg.get('B_VOL_ENT_HI_SCALE', 1.20)):.2f},"
            f"cap{ve_cap_pct:.0f}%)"
        )
    else:
        vol_ent_tag = "OFF"
    mf_m = str(cfg.get("B_MFDFA_MODE", "off")).lower()
    if mf_m == "step":
        mfdfa_tag = f"step(>{float(cfg.get('B_MFDFA_THR', 0.60)):.2f}->x{float(cfg.get('B_MFDFA_SCALE', 0.50)):.2f})"
    elif mf_m == "ramp":
        mfdfa_tag = (
            f"ramp([{float(cfg.get('B_MFDFA_RAMP_LO', 0.50)):.2f}..{float(cfg.get('B_MFDFA_RAMP_HI', 0.75)):.2f}]->"
            f"x{float(cfg.get('B_MFDFA_RAMP_MIN', 0.40)):.2f})"
        )
    elif mf_m == "veto":
        mfdfa_tag = f"veto(>{float(cfg.get('B_MFDFA_THR', 0.60)):.2f})"
    else:
        mfdfa_tag = "OFF"
    zb_m = str(cfg.get("B_ZBNS_MODE", "off")).lower()
    if zb_m == "veto":
        zbns_tag = f"veto(>{float(cfg.get('B_ZBNS_THR', 3.00)):.2f})"
    elif zb_m == "step":
        zbns_tag = f"step(>{float(cfg.get('B_ZBNS_THR', 3.00)):.2f}->x{float(cfg.get('B_ZBNS_SCALE', 0.50)):.2f})"
    elif zb_m == "ramp":
        zbns_tag = (
            f"ramp([{float(cfg.get('B_ZBNS_RAMP_LO', 2.40)):.2f}..{float(cfg.get('B_ZBNS_RAMP_HI', 3.60)):.2f}]->"
            f"x{float(cfg.get('B_ZBNS_RAMP_MIN', 0.40)):.2f})"
        )
    else:
        zbns_tag = "OFF"
    return {
        "volcap": volcap,
        "funding": fr,
        "ret6_atr": ret6_atr,
        "vol_regime": vol_reg,
        "liq_rank": liq_rank,
        "profile_label": profile_label,
        "perp_only": "ON" if bool(cfg.get("B_REQUIRE_FUTURES_PERP", False)) else "OFF",
        "alt_breadth": alt_br,
        "bocpd": bocpd_tag,
        "vol_ent": vol_ent_tag,
        "mfdfa": mfdfa_tag,
        "zbns": zbns_tag,
        "b_natr_ret": b_natr_ret,
        "a_sizing": a_sizing,
        "a_be": a_be_str,
        "a_exit": a_exit_str,
        "skew15": skew15,
        "bruss_5m": bruss_5m,
        "t1_vwap": t1_vwap,
    }


# =========================================================================
# УТИЛИТЫ СИМВОЛОВ, ТОЧНОСТИ И ПРАВИЛ БИРЖИ (PURE)
# =========================================================================

def adjust_to_step(value, step, increase=False):
    """Округляет количество/цену вниз (или вверх при increase=True) к шагу биржи через Decimal без ошибок float."""
    if not step or float(step) <= 0.0:
        return float(value)
    d_val = Decimal(str(value))
    d_step = Decimal(str(step))
    floored = (d_val // d_step) * d_step
    if increase:
        floored += d_step
    return float(floored)


def split_symbol(pair):
    """Разделяет тикер Binance на (base_asset, quote_asset) для пулов USDT/BTC."""
    p_u = str(pair or "").upper()
    if p_u.endswith("USDT") and len(p_u) > 4:
        return p_u[:-4], "USDT"
    if p_u.endswith("BTC") and len(p_u) > 3:
        return p_u[:-3], "BTC"
    return p_u, ""


def calc_alt_pair(buy_pair):
    """Возвращает парный тикер в альтернативной котировке (*USDT <-> *BTC)."""
    base, quote = split_symbol(buy_pair)
    if quote == "BTC":
        return base + "USDT"
    if quote == "USDT":
        return base + "BTC"
    return ""


def is_symbol_permitted(elem, account_perms_set):
    """Проверяет, разрешена ли спотовая пара для permissionSets / permissions аккаунта."""
    if not account_perms_set:
        return True
    perm_sets = elem.get("permissionSets")
    if perm_sets:
        return all(any(p in account_perms_set for p in pset) for pset in perm_sets)
    perms = elem.get("permissions")
    if perms:
        return any(p in account_perms_set for p in perms)
    return True


def parse_delisted_symbols(delist_resp, quotes=("BTC", "USDT")):
    """Единый парсер ответа delist_schedule_symbols() (поддерживает list и dict)."""
    eff_quotes = tuple(str(q).upper() for q in (quotes or ("BTC", "USDT")))
    raw_syms = []
    if isinstance(delist_resp, list):
        for item in delist_resp:
            if isinstance(item, dict):
                raw_syms.extend(item.get("symbols", []) or [])
    elif isinstance(delist_resp, dict):
        raw_syms.extend(delist_resp.get("symbols", []) or [])
    return {str(p).upper() for p in raw_syms if any(str(p).upper().endswith(q) for q in eff_quotes)}


def _register_perp_aliases(perp_map, f_sym):
    """Регистрирует алиасы фьючерсного тикера (1000000*, 10000*, 1000*, 1M*, *1000USDT) для сопоставления со спотом."""
    f_sym = str(f_sym or "").upper()
    if not f_sym.endswith("USDT"):
        return
    perp_map[f_sym] = f_sym
    if f_sym.startswith("1000000") and len(f_sym) > 11:
        perp_map.setdefault(f_sym[7:], f_sym)
    elif f_sym.startswith("10000") and len(f_sym) > 9:
        perp_map.setdefault(f_sym[5:], f_sym)
    elif f_sym.startswith("1000") and len(f_sym) > 8:
        perp_map.setdefault(f_sym[4:], f_sym)
    elif f_sym.startswith("1M") and len(f_sym) > 6:
        perp_map.setdefault(f_sym[2:], f_sym)
    base = f_sym[:-4]
    if base.endswith("1000") and len(base) > 4:
        perp_map.setdefault(base[:-4] + "USDT", f_sym)


def parse_futures_perp_map(exchange_info_json):
    """Строит словарь spot_usdt_symbol -> perp_symbol для активных (TRADING) USDT-M PERPETUAL (Binance)."""
    perp_map = {}
    if not isinstance(exchange_info_json, dict):
        return perp_map
    for sym_info in exchange_info_json.get("symbols", []):
        if sym_info.get("contractType") != "PERPETUAL":
            continue
        if sym_info.get("quoteAsset") != "USDT":
            continue
        status = sym_info.get("status")
        if status is not None and str(status).upper() != "TRADING":
            continue
        _register_perp_aliases(perp_map, sym_info.get("symbol", ""))
    return perp_map


def parse_bybit_linear_perp_map(instruments_list):
    """Строит словарь spot_usdt_symbol -> perp_symbol для активных (Trading) LinearPerpetual USDT на Bybit V5."""
    perp_map = {}
    if isinstance(instruments_list, dict):
        instruments_list = (
            instruments_list.get("result", {}).get("list", [])
            if "result" in instruments_list
            else instruments_list.get("list", [])
        )
    for sym_info in instruments_list or ():
        if not isinstance(sym_info, dict):
            continue
        if str(sym_info.get("contractType", "")) != "LinearPerpetual":
            continue
        if str(sym_info.get("quoteCoin", "")).upper() != "USDT":
            continue
        status = sym_info.get("status")
        if status is not None and str(status).upper() != "TRADING":
            continue
        _register_perp_aliases(perp_map, sym_info.get("symbol", ""))
    return perp_map


def resolve_futures_perp_symbol(pair, perp_map):
    """Сопоставляет спотовую пару (*USDT или *BTC) с тикером USDT-M Perpetual в perp_map."""
    if not pair or not perp_map:
        return ""
    base, quote = split_symbol(pair)
    usdt_key = (base + "USDT") if quote == "BTC" else str(pair).upper()
    return str(perp_map.get(usdt_key, ""))


# =========================================================================
# ВЕКТОРИЗОВАННЫЕ ИНДИКАТОРЫ И РЕСЕМПЛИНГ (0% LOOK-AHEAD)
# =========================================================================

def ema_1d(arr, period):
    arr = np.asarray(arr, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    alpha = 2.0 / (float(period) + 1.0)
    if _scipy_lfilter is not None and np.all(np.isfinite(arr)):
        zi = np.array([arr[0] * (1.0 - alpha)], dtype=np.float64)
        out, _ = _scipy_lfilter([alpha], [1.0, -(1.0 - alpha)], arr, zi=zi)
        return out
    out = np.full(n, np.nan, dtype=np.float64)
    fv = int(np.argmax(np.isfinite(arr)))
    if not np.isfinite(arr[fv]):
        return out
    out[fv] = arr[fv]
    for i in range(fv + 1, n):
        v = arr[i]
        out[i] = alpha * v + (1.0 - alpha) * out[i - 1] if np.isfinite(v) else out[i - 1]
    return out


def atr_1d(high, low, close, period=14):
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    close = np.asarray(close, dtype=np.float64)
    n = len(close)
    if n < period:
        return np.full(n, np.nan, dtype=np.float64)
    prev_c = np.empty(n, dtype=np.float64)
    prev_c[0] = close[0]
    prev_c[1:] = close[:-1]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
    out = np.full(n, np.nan, dtype=np.float64)
    init_val = float(np.nanmean(tr[:period]))
    out[period - 1] = init_val
    inv_p = 1.0 / float(period)
    if _scipy_lfilter is not None and n > period and np.all(np.isfinite(tr[period:])):
        zi = np.array([init_val * (1.0 - inv_p)], dtype=np.float64)
        out[period:], _ = _scipy_lfilter([inv_p], [1.0, -(1.0 - inv_p)], tr[period:], zi=zi)
        return out
    for i in range(period, n):
        v = tr[i]
        out[i] = out[i - 1] * (1.0 - inv_p) + v * inv_p if np.isfinite(v) else out[i - 1]
    return out


def rsi_1d(close, period=4):
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= period:
        return out
    diff = np.diff(c)
    gain = np.maximum(diff, 0.0)
    loss = np.maximum(-diff, 0.0)
    avg_g = np.empty(n - 1, dtype=np.float64)
    avg_l = np.empty(n - 1, dtype=np.float64)
    g0 = float(np.mean(gain[:period]))
    l0 = float(np.mean(loss[:period]))
    avg_g[:period - 1] = np.nan
    avg_l[:period - 1] = np.nan
    avg_g[period - 1] = g0
    avg_l[period - 1] = l0
    inv_p = 1.0 / float(period)
    if _scipy_lfilter is not None and (n - 1) > period:
        avg_g[period:], _ = _scipy_lfilter([inv_p], [1.0, -(1.0 - inv_p)], gain[period:], zi=np.array([g0 * (1.0 - inv_p)]))
        avg_l[period:], _ = _scipy_lfilter([inv_p], [1.0, -(1.0 - inv_p)], loss[period:], zi=np.array([l0 * (1.0 - inv_p)]))
    else:
        for i in range(period, n - 1):
            avg_g[i] = avg_g[i - 1] * (1.0 - inv_p) + gain[i] * inv_p
            avg_l[i] = avg_l[i - 1] * (1.0 - inv_p) + loss[i] * inv_p
    rs = np.divide(avg_g, np.maximum(avg_l, 1e-12))
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = np.where((avg_l <= 1e-12) & (avg_g > 0), 100.0, rsi)
    rsi = np.where((avg_l <= 1e-12) & (avg_g <= 1e-12), 50.0, rsi)
    out[1:] = rsi
    return out


def rolling_median_1d(arr, window, min_periods=20):
    arr = np.asarray(arr, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if _pd is not None:
        s = _pd.Series(arr).rolling(window=window, min_periods=min_periods).median().to_numpy(dtype=np.float64)
        return np.nan_to_num(s, nan=0.0)
    out = np.zeros(n, dtype=np.float64)
    if n >= window:
        views = np.lib.stride_tricks.sliding_window_view(arr, window)
        out[window - 1:] = np.median(views, axis=1)
    edge = min(window - 1, n)
    for i in range(min_periods - 1, edge):
        out[i] = float(np.median(arr[:i + 1]))
    return out


def compute_med_7d_1h_pre(qv1h_usdt, window=168, min_periods=24, lag=6):
    """Строго причинная 7-дневная медиана часового объема ДО 6-часового импульса (0% look-ahead)."""
    qv = np.asarray(qv1h_usdt, dtype=np.float64)
    n = len(qv)
    med = rolling_median_1d(qv, int(window), min_periods=int(min_periods))
    out = np.zeros(n, dtype=np.float64)
    lg = int(lag)
    if 0 < lg < n:
        out[lg:] = med[:-lg]
    elif lg == 0:
        out[:] = med
    return out


def rolling_sum_1d(arr, window):
    arr = np.asarray(arr, dtype=np.float64)
    n = len(arr)
    out = np.zeros(n, dtype=np.float64)
    if n >= window:
        cs = np.cumsum(np.insert(arr, 0, 0.0))
        out[window - 1:] = cs[window:] - cs[:-window]
    for i in range(min(window - 1, n)):
        out[i] = float(np.sum(arr[:i + 1]))
    return out


def rolling_max_incl_1d(arr, window):
    arr = np.asarray(arr, dtype=np.float64)
    n = len(arr)
    out = np.copy(arr)
    if n >= window:
        views = np.lib.stride_tricks.sliding_window_view(arr, window)
        out[window - 1:] = np.max(views, axis=1)
    for i in range(1, min(window - 1, n)):
        out[i] = float(np.max(arr[:i + 1]))
    return out


def rolling_min_incl_1d(arr, window):
    arr = np.asarray(arr, dtype=np.float64)
    n = len(arr)
    out = np.copy(arr)
    if n >= window:
        views = np.lib.stride_tricks.sliding_window_view(arr, window)
        out[window - 1:] = np.min(views, axis=1)
    for i in range(1, min(window - 1, n)):
        out[i] = float(np.min(arr[:i + 1]))
    return out


def _rolling_mean_fast(arr, window):
    arr = np.asarray(arr, dtype=np.float64)
    n = len(arr)
    w = max(1, int(window))
    out = np.full(n, np.nan, dtype=np.float64)
    if n >= w:
        cs = np.cumsum(np.insert(arr, 0, 0.0))
        out[w - 1:] = (cs[w:] - cs[:-w]) / float(w)
    return out


def _rolling_var_fast(arr, window):
    arr = np.asarray(arr, dtype=np.float64)
    n = len(arr)
    w = max(2, int(window))
    out = np.full(n, np.nan, dtype=np.float64)
    if n >= w:
        cs1 = np.cumsum(np.insert(arr, 0, 0.0))
        cs2 = np.cumsum(np.insert(arr * arr, 0, 0.0))
        m1 = (cs1[w:] - cs1[:-w]) / float(w)
        m2 = (cs2[w:] - cs2[:-w]) / float(w)
        out[w - 1:] = np.maximum(m2 - m1 * m1, 0.0)
    return out


def rolling_autocorr_lag1_1d(log_ret, window=36):
    r = np.asarray(log_ret, dtype=np.float64)
    n = len(r)
    w = max(12, int(window))
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= w + 1:
        return out
    x, y = r[1:], r[:-1]
    mx = _rolling_mean_fast(x, w)
    my = _rolling_mean_fast(y, w)
    mxy = _rolling_mean_fast(x * y, w)
    vx = _rolling_var_fast(x, w)
    vy = _rolling_var_fast(y, w)
    denom = np.sqrt(np.maximum(vx * vy, 0.0))
    ok = np.isfinite(denom) & (denom > 1e-12)
    ac = np.full(len(x), np.nan, dtype=np.float64)
    ac[ok] = (mxy[ok] - mx[ok] * my[ok]) / denom[ok]
    out[1:] = np.clip(ac, -1.0, 1.0)
    return out


def rolling_skew_1d(log_ret, window=36):
    """Скользящая асимметрия (3-й момент m3) по лог-доходностям для опционального фильтра H6."""
    r = np.asarray(log_ret, dtype=np.float64)
    n = len(r)
    w = max(16, int(window))
    out = np.full(n, np.nan, dtype=np.float64)
    if n < w:
        return out
    views = np.lib.stride_tricks.sliding_window_view(r, w)
    mu = np.mean(views, axis=1, keepdims=True)
    d = views - mu
    d2 = d * d
    var = np.mean(d2, axis=1)
    std = np.sqrt(np.maximum(var, 0.0))
    ok = std > 1e-10
    s_out = np.full(len(var), np.nan, dtype=np.float64)
    if np.any(ok):
        m3 = np.mean(d2[ok] * d[ok], axis=1)
        s_out[ok] = m3 / (std[ok] ** 3)
    out[w - 1:] = np.clip(s_out, -15.0, 15.0)
    return out


def rolling_corr_pair_1d(alt_ret, btc_ret, window=64):
    a = np.asarray(alt_ret, dtype=np.float64)
    b = np.asarray(btc_ret, dtype=np.float64)
    n = len(a)
    w = max(20, int(window))
    out = np.full(n, np.nan, dtype=np.float64)
    if n < w:
        return out
    ma = _rolling_mean_fast(a, w)
    mb = _rolling_mean_fast(b, w)
    mab = _rolling_mean_fast(a * b, w)
    va = _rolling_var_fast(a, w)
    vb = _rolling_var_fast(b, w)
    denom = np.sqrt(np.maximum(va * vb, 0.0))
    ok = np.isfinite(denom) & (denom > 1e-12)
    out[ok] = np.clip((mab[ok] - ma[ok] * mb[ok]) / denom[ok], -1.0, 1.0)
    return out


def resample_ohlcv_from_5m(open_times_ms, o, h, l, c, v, qv, tb, tf_min=60):
    """Агрегирует 5m OHLCV в старший таймфрейм строго без look-ahead."""
    tf_ms = int(tf_min) * 60_000
    n5 = len(open_times_ms)
    buckets = open_times_ms // tf_ms
    change_idx = np.flatnonzero(np.diff(buckets) != 0) + 1
    starts = np.concatenate([[0], change_idx])
    ends = np.concatenate([change_idx, [n5]])
    close_5m_idx = ends - 1
    h_ot = buckets[starts] * tf_ms
    h_o = o[starts]
    h_h = np.maximum.reduceat(h, starts)
    h_l = np.minimum.reduceat(l, starts)
    h_c = c[close_5m_idx]
    h_v = np.add.reduceat(v, starts)
    h_qv = np.add.reduceat(qv, starts)
    h_tb = np.add.reduceat(tb, starts)
    m = len(starts)
    is_complete = np.ones(m, dtype=bool)
    is_complete[-1] = bool(open_times_ms[close_5m_idx[-1]] >= (h_ot[-1] + tf_ms - 300_000))
    inc = np.zeros(n5, dtype=np.int64)
    inc[close_5m_idx[is_complete]] = 1
    last_closed_htf_at_5m = np.cumsum(inc) - 1
    return {
        "open_times": h_ot, "opens": h_o, "highs": h_h, "lows": h_l, "closes": h_c,
        "volume": h_v, "quote_vol": h_qv, "taker_buy": h_tb,
        "close_5m_idx": close_5m_idx, "is_complete": is_complete,
        "last_closed_htf_at_5m": last_closed_htf_at_5m,
    }


# =========================================================================
# СИГНАЛЬНЫЕ ЯДРА ENGINE A И ENGINE B + КРОСС-СЕКЦИОННАЯ ШИРИНА РЫНКА
# =========================================================================

def evaluate_btc_1h_series(o1h, h1h, l1h, c1h, cfg=None):
    """Векторизованный расчет флагов BTC на всех закрытых 1h свечах."""
    cfg = cfg or DEFAULT_STRATEGY_CONFIG
    o1h = np.asarray(o1h, dtype=np.float64)
    h1h = np.asarray(h1h, dtype=np.float64)
    l1h = np.asarray(l1h, dtype=np.float64)
    c1h = np.asarray(c1h, dtype=np.float64)
    n = len(c1h)
    rng = np.maximum(h1h - l1h, 1e-12)
    low_wick = (np.minimum(o1h, c1h) - l1h) / rng
    ret_pct = np.zeros(n, dtype=np.float64)
    if n > 1:
        ret_pct[1:] = (c1h[1:] - c1h[:-1]) / np.maximum(c1h[:-1], 1e-12) * 100.0
    ema_period = int(cfg.get("B_BTC_EMA_PERIOD", 50))
    btc_ema = ema_1d(c1h, ema_period)
    btc_bull_regime = np.where(np.isfinite(btc_ema), c1h >= btc_ema, True)
    not_crashing = ret_pct > float(cfg["BTC_MAX_DROP_1H_PCT"])
    stabilized = (c1h >= o1h) | (low_wick >= float(cfg["MIN_LOWER_WICK_1H"]))
    btc_ok_a = not_crashing & stabilized if cfg.get("REQUIRE_BTC_STABILIZED", True) else not_crashing
    return btc_ok_a, not_crashing, stabilized, btc_bull_regime, ret_pct, low_wick


def estimate_taker_buy_proxy(high, low, close, volume):
    """
    Причинный OHLCV-прокси объема покупок (CLV / Bar Pressure) для бирж без поля taker_buy (Bybit V5):
      tb_proxy = volume * clip((close - low) / (high - low), 0, 1); для плоских свечей (high == low) -> 0.5 * volume.
    Одинаково рассчитывается на 1h-свечах в лайве и в бэктесте (100% алгоритмический паритет).
    """
    h = np.asarray(high, dtype=np.float64)
    l = np.asarray(low, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    v = np.maximum(np.asarray(volume, dtype=np.float64), 0.0)
    rng = h - l
    share = np.where(rng > 1e-12, np.clip((c - l) / np.maximum(rng, 1e-12), 0.0, 1.0), 0.5)
    return v * share


def evaluate_pair_1h_dual_series(o1h, h1h, l1h, c1h, v1h, qv1h_usdt, tb1h=None, cfg=None):
    """
    Единый векторизованный расчет 1h-индикаторов и сигналов для Engine A и Engine B.
    Идентичен в живом боте (200 закрытых 1h свечей) и в бэктесте (вся история).
    Если tb1h=None или cfg['B_USE_OHLCV_TB_PROXY']=True (Bybit V5), tb1h рассчитывается на 1h OHLCV
    через estimate_taker_buy_proxy() для побитового паритета live <-> backtest.
    """
    cfg = cfg or DEFAULT_STRATEGY_CONFIG
    o1h = np.asarray(o1h, dtype=np.float64)
    h1h = np.asarray(h1h, dtype=np.float64)
    l1h = np.asarray(l1h, dtype=np.float64)
    c1h = np.asarray(c1h, dtype=np.float64)
    v1h = np.asarray(v1h, dtype=np.float64)
    qv1h_usdt = np.asarray(qv1h_usdt, dtype=np.float64)
    if tb1h is None or bool(cfg.get("B_USE_OHLCV_TB_PROXY", False)):
        tb1h = estimate_taker_buy_proxy(h1h, l1h, c1h, v1h)
    else:
        tb1h = np.asarray(tb1h, dtype=np.float64)
    n = len(c1h)

    atr1h = atr_1d(h1h, l1h, c1h, 14)
    natr1h_pct = atr1h / np.maximum(c1h, 1e-12) * 100.0
    ema20_1h = ema_1d(c1h, 20)
    ema50_1h = ema_1d(c1h, int(cfg.get("B_ALT_BREADTH_EMA_PERIOD", 50)))
    has_ema50_1h = np.isfinite(ema50_1h)
    above_ema50_1h = has_ema50_1h & (c1h > ema50_1h)
    rsi4_1h = rsi_1d(c1h, 4)
    med_vol48_1h = rolling_median_1d(v1h, 48, min_periods=12)
    dev_atr_1h = (ema20_1h - c1h) / np.maximum(atr1h, 1e-12)
    dev_pct_1h = (ema20_1h - c1h) / np.maximum(c1h, 1e-12) * 100.0
    rng1h = np.maximum(h1h - l1h, 1e-12)
    lower_wick_1h = (np.minimum(o1h, c1h) - l1h) / rng1h
    upper_wick_1h = (h1h - np.maximum(o1h, c1h)) / rng1h
    vol_ratio_1h = v1h / np.maximum(med_vol48_1h, 1e-12)

    # --- Engine A (C6_BUYBACK5_BTC v2) ---
    is_oversold_a = (
        np.isfinite(rsi4_1h)
        & np.isfinite(dev_atr_1h)
        & (rsi4_1h <= float(cfg["BREADTH_RSI4_MAX"]))
        & (dev_atr_1h >= float(cfg["BREADTH_DEV_ATR_MIN"]))
    )
    is_buyback_a = (
        np.isfinite(rsi4_1h)
        & np.isfinite(dev_atr_1h)
        & np.isfinite(natr1h_pct)
        & (rsi4_1h <= float(cfg["MAX_RSI_4_1H"]))
        & (dev_atr_1h >= float(cfg["MIN_DEV_EMA20_ATR"]))
        & (natr1h_pct >= float(cfg["MIN_NATR_1H_PCT"]))
        & (natr1h_pct <= float(cfg["MAX_NATR_1H_PCT"]))
        & (vol_ratio_1h >= float(cfg["MIN_VOL_RATIO_1H"]))
        & ((lower_wick_1h >= float(cfg["MIN_LOWER_WICK_1H"])) | (c1h > o1h))
    )

    # --- Engine B (P3_SPOT_ACCUM_RUNNER) ---
    qv_6h = rolling_sum_1d(qv1h_usdt, 6)
    qv_24h = rolling_sum_1d(qv1h_usdt, 24)
    med_qv6h_7d = rolling_median_1d(qv_6h, 168, min_periods=24)
    vol_regime_6h = qv_6h / np.maximum(med_qv6h_7d, 5000.0)
    tb_share_6h = rolling_sum_1d(tb1h, 6) / np.maximum(rolling_sum_1d(v1h, 6), 1e-12)
    ret1h = np.zeros(n, dtype=np.float64)
    if n > 1:
        ret1h[1:] = (c1h[1:] - c1h[:-1]) / np.maximum(c1h[:-1], 1e-12) * 100.0
    ret6h = np.zeros(n, dtype=np.float64)
    if n > 6:
        ret6h[6:] = (c1h[6:] - c1h[:-6]) / np.maximum(c1h[:-6], 1e-12) * 100.0
    spike_ratio = ret1h / np.maximum(ret6h, 1.0)
    hi24 = rolling_max_incl_1d(h1h, 24)
    lo24 = rolling_min_incl_1d(l1h, 24)
    close_pos_24h = (c1h - lo24) / np.maximum(hi24 - lo24, 1e-12)
    ret6h_atr = ret6h / np.maximum(natr1h_pct, 0.5)

    min_ret6h_atr = cfg.get("B_MIN_RET_6H_ATR", None)
    max_ret6h_atr = cfg.get("B_MAX_RET_6H_ATR", None)
    ret6h_atr_ok = np.ones(n, dtype=bool)
    if min_ret6h_atr is not None:
        ret6h_atr_ok &= (ret6h_atr >= float(min_ret6h_atr))
    if max_ret6h_atr is not None:
        ret6h_atr_ok &= (ret6h_atr <= float(max_ret6h_atr))

    max_vol_regime_6h = cfg.get("B_MAX_VOL_REGIME_6H", None)
    vol_regime_ok = (vol_regime_6h >= float(cfg["B_MIN_VOL_REGIME_6H"]))
    if max_vol_regime_6h is not None:
        vol_regime_ok &= (vol_regime_6h <= float(max_vol_regime_6h))

    is_liquid_b = (qv_24h >= float(cfg["B_MIN_QV_24H_USDT"])) | (qv_6h >= float(cfg["B_MIN_QV_6H_USDT"]))
    is_accum_b = (
        is_liquid_b
        & np.isfinite(natr1h_pct)
        & np.isfinite(ema20_1h)
        & (ret6h >= float(cfg["B_MIN_RET_6H_PCT"]))
        & (ret6h <= float(cfg["B_MAX_RET_6H_PCT"]))
        & ret6h_atr_ok
        & (spike_ratio <= float(cfg["B_MAX_SPIKE_RATIO"]))
        & vol_regime_ok
        & (tb_share_6h >= float(cfg["B_MIN_TB_SHARE_6H"]))
        & (close_pos_24h >= float(cfg["B_MIN_CLOSE_POS_24H"]))
        & (upper_wick_1h <= float(cfg["B_MAX_UPPER_WICK_1H"]))
        & (c1h > o1h)
        & (c1h > ema20_1h)
        & (natr1h_pct >= float(cfg["B_MIN_NATR_1H_PCT"]))
        & (natr1h_pct <= float(cfg["B_MAX_NATR_1H_PCT"]))
    )

    return {
        "atr1h": atr1h,
        "natr1h_pct": natr1h_pct,
        "ema20_1h": ema20_1h,
        "ema50_1h": ema50_1h,
        "has_ema50_1h": has_ema50_1h,
        "above_ema50_1h": above_ema50_1h,
        "rsi4_1h": rsi4_1h,
        "dev_atr_1h": dev_atr_1h,
        "dev_pct_1h": dev_pct_1h,
        "lower_wick_1h": lower_wick_1h,
        "upper_wick_1h": upper_wick_1h,
        "vol_ratio_1h": vol_ratio_1h,
        "is_oversold_a": is_oversold_a,
        "is_buyback_a": is_buyback_a,
        "qv_6h": qv_6h,
        "qv_24h": qv_24h,
        "vol_regime_6h": vol_regime_6h,
        "tb_share_6h": tb_share_6h,
        "ret6h": ret6h,
        "ret6h_atr": ret6h_atr,
        "spike_ratio": spike_ratio,
        "close_pos_24h": close_pos_24h,
        "is_liquid_b": is_liquid_b,
        "is_accum_b": is_accum_b,
        "b_rank_score": tb_share_6h * vol_regime_6h,
        "climax_1h": (
            (upper_wick_1h >= float(cfg.get("B_CLIMAX_UPPER_WICK", 0.45)))
            | ((c1h < o1h) & (vol_ratio_1h >= float(cfg.get("B_CLIMAX_BEAR_VOL_RATIO", 2.00))))
        ),
    }


def compute_hourly_market_breadth(scan_results):
    """
    Кросс-секционный расчет ширины рынка Engine A, ранга 7д ликвидности и ширины AltBreadth_EMA50
    с дедупликацией по baseAsset (приоритет *USDT над *BTC). Используется в живом часовом сканере.
    """
    liq_a_list = [r for r in scan_results if r.get("is_liquid_a", False)]
    breadth_by_base = {}
    for r in liq_a_list:
        b_sym, q_sym = split_symbol(r["pair"])
        prev = breadth_by_base.get(b_sym)
        if prev is None or (q_sym == "USDT" and not str(prev["pair"]).upper().endswith("USDT")):
            breadth_by_base[b_sym] = r
    breadth_list = list(breadth_by_base.values())
    active_liq_a = len(breadth_list)
    oversold_cnt = sum(1 for r in breadth_list if r.get("is_oversold_a", False))
    oversold_share = (100.0 * oversold_cnt / max(active_liq_a, 1)) if active_liq_a > 0 else 0.0
    buyback_unique_cnt = sum(1 for r in breadth_list if r.get("is_buyback_a", False))

    liq_by_base = {}
    for r in scan_results:
        b_sym, q_sym = split_symbol(r["pair"])
        is_u = (q_sym == "USDT")
        m7 = float(r.get("med_7d_1h_pre", 0.0))
        prev = liq_by_base.get(b_sym)
        if prev is None or (is_u and not prev[0]) or (is_u == prev[0] and m7 > prev[1]):
            liq_by_base[b_sym] = (is_u, m7)
    ranked_bases = sorted(liq_by_base.items(), key=lambda kv: (-kv[1][1], kv[0]))
    rank_by_base = {b_sym: idx_r for idx_r, (b_sym, _) in enumerate(ranked_bases, 1)}

    active_res = [r for r in scan_results if r.get("is_liquid_a", False) or r.get("is_liquid_b", False)]
    alt_ema50_by_base = {}
    for r in active_res:
        if not r.get("has_ema50_1h", False):
            continue
        b_sym, q_sym = split_symbol(r["pair"])
        prev = alt_ema50_by_base.get(b_sym)
        if prev is None or (q_sym == "USDT" and not str(prev["pair"]).upper().endswith("USDT")):
            alt_ema50_by_base[b_sym] = r
    alt_ema50_list = list(alt_ema50_by_base.values())
    alt_breadth_ema50 = (
        100.0 * sum(1 for r in alt_ema50_list if r.get("above_ema50_1h", False)) / len(alt_ema50_list)
        if alt_ema50_list else 50.0
    )

    return {
        "active_liq_a": active_liq_a,
        "oversold_cnt": oversold_cnt,
        "oversold_share": oversold_share,
        "buyback_unique_cnt": buyback_unique_cnt,
        "rank_by_base": rank_by_base,
        "active_count": len(active_res),
        "avg_natr1h_pct": float(np.mean([r["natr1h_pct"] for r in active_res])) if active_res else 0.0,
        "alt_breadth_ema50": alt_breadth_ema50,
    }


# =========================================================================
# МАШИНЫ СОСТОЯНИЙ ВЫХОДОВ ENGINE A И ENGINE B (0% LOOK-AHEAD)
# =========================================================================

def evaluate_position_exit_a_step(
    entry_price, current_bid, entry_atr_1h, ema20_1h_closed, hold_hours,
    state_stop_price, state_peak_price, state_be_locked,
    fee_pct=0.15, slip_in=0.0008, bar_open=0.0, bar_low=0.0, bar_high=0.0, cfg=None
):
    """
    Шаг сопровождения позиции Engine A:
      - Боевой режим (A_KEEP_EMA20_TP=False): SL=2.0*ATR, TP=+7.0*ATR (TP_ATR_1H_CAP),
        Late BE (+0.15R по опорной шкале EMA20/3.5*ATR), Post-BE ATR Trail (1.8*ATR от пика при MFE>=0.65R), Time=24h.
      - Легаси-режим (A_KEEP_EMA20_TP=True, A_POST_BE_TRAIL_ENABLE=False): TP=min(EMA20_1h, TP_ATR_1H_CAP).
    Пессимистичный порядок проверки внутри бара (0% look-ahead):
      1) Стоп (A_SL / A_BE / A_TRAIL) по уже сформированному state_stop_price.
      2) Тейк-профит (A_TP).
      3) Обновление peak_price, Late BE и Post-BE ATR Trail на следующий бар/тик.
      4) Тайм-стоп (A_TIME).
    """
    cfg = cfg or DEFAULT_STRATEGY_CONFIG
    if entry_price <= 0 or entry_atr_1h <= 0:
        return False, "", "", 0.0, state_stop_price, state_peak_price, state_be_locked

    chk_low = float(bar_low) if bar_low > 0 else float(current_bid)
    chk_high = float(bar_high) if bar_high > 0 else float(current_bid)
    chk_open = float(bar_open) if bar_open > 0 else float(current_bid)

    sl_mult = float(cfg["SL_ATR_1H_MULT"])
    keep_ema_tp = bool(cfg.get("A_KEEP_EMA20_TP", False))
    tp_cap_mult = float(cfg["TP_ATR_1H_CAP"])
    min_tp_buf = 1.0 + float(cfg["MIN_TP_NET_BUFFER_PCT"]) / 100.0
    max_hold_h = float(cfg["MAX_HOLD_HOURS"])
    risk_abs = float(sl_mult * entry_atr_1h)
    base_stop = float(entry_price - risk_abs)
    stop_price = max(float(state_stop_price), base_stop) if state_stop_price > 0 else base_stop
    peak_price = max(float(state_peak_price), float(entry_price))
    be_locked = bool(state_be_locked)

    be_exact = float(entry_price * (1.0 + float(fee_pct) / 100.0 + 2.0 * float(slip_in)))
    be_floor_r = max(0.0, float(cfg.get("A_LATE_BE_FLOOR_R", 0.15)))
    be_floor_stop = float(be_exact + be_floor_r * risk_abs)
    trail_enabled = bool(cfg.get("A_POST_BE_TRAIL_ENABLE", True))

    fixed_tp_price = float(entry_price + tp_cap_mult * entry_atr_1h) if tp_cap_mult > 0 else 0.0
    cur_tp = 0.0
    if keep_ema_tp and np.isfinite(ema20_1h_closed) and ema20_1h_closed > entry_price * min_tp_buf:
        cur_tp = float(ema20_1h_closed)
    if fixed_tp_price > 0:
        cur_tp = min(cur_tp, fixed_tp_price) if cur_tp > 0 else fixed_tp_price

    if chk_low <= stop_price:
        fill_hint = min(chk_open, stop_price)
        if not be_locked:
            code = "A_SL"
        elif trail_enabled and stop_price > be_floor_stop + 1e-12:
            code = "A_TRAIL"
        else:
            code = "A_BE"
        details = f"Low/Bid={chk_low:.6g} <= Stop={stop_price:.6g} ({code}) | Hold={hold_hours:.1f}h"
        return True, code, details, fill_hint, stop_price, peak_price, be_locked

    if cur_tp > 0 and chk_high >= cur_tp:
        fill_hint = max(chk_open, cur_tp) if chk_open > cur_tp else cur_tp
        if fill_hint > peak_price:
            peak_price = float(fill_hint)
        tp_src = f"EMA20={ema20_1h_closed:.6g}" if keep_ema_tp else f"Cap={tp_cap_mult:.1f}ATR"
        details = f"High/Bid={chk_high:.6g} >= TP={cur_tp:.6g} ({tp_src}) | Hold={hold_hours:.1f}h"
        return True, "A_TP", details, fill_hint, stop_price, peak_price, be_locked

    if chk_high > peak_price:
        peak_price = chk_high

    mfe_net_abs = max(0.0, peak_price - be_exact)
    mfe_r = mfe_net_abs / max(risk_abs, 1e-12)
    if cfg.get("A_LATE_BE_ENABLE", True) and not be_locked:
        be_frac = float(cfg.get("A_LATE_BE_TP_FRAC", 0.70))
        be_r_thr = float(cfg.get("A_LATE_BE_R", 0.65))
        if keep_ema_tp:
            ref_tp = cur_tp if cur_tp > entry_price else fixed_tp_price
        else:
            ref_cap_atr = float(cfg.get("A_LATE_BE_REF_CAP_ATR", 3.50))
            ref_tp_cap = float(entry_price + ref_cap_atr * entry_atr_1h) if ref_cap_atr > 0.0 else fixed_tp_price
            ref_tp = float(ema20_1h_closed) if (np.isfinite(ema20_1h_closed) and ema20_1h_closed > entry_price * min_tp_buf) else 0.0
            ref_tp = min(ref_tp, ref_tp_cap) if ref_tp > 0.0 else ref_tp_cap
        tp_dist = max(ref_tp - entry_price, 1e-12)
        prog_frac = (peak_price - entry_price) / tp_dist
        if (be_frac > 0.0 and prog_frac >= be_frac) or (be_r_thr > 0.0 and mfe_r >= be_r_thr):
            if be_floor_stop > stop_price:
                stop_price = be_floor_stop
                be_locked = True

    if be_locked and trail_enabled:
        trail_start_r = float(cfg.get("A_POST_BE_TRAIL_START_R", 0.65))
        trail_mult = float(cfg.get("A_POST_BE_TRAIL_ATR_MULT", 1.80))
        if trail_mult > 0.0 and mfe_r >= trail_start_r:
            tr_cand = float(peak_price - trail_mult * entry_atr_1h)
            if tr_cand > stop_price:
                stop_price = tr_cand

    if hold_hours >= max_hold_h:
        details = f"Hold={hold_hours:.1f}h >= {max_hold_h:.0f}h | Bid={current_bid:.6g}"
        return True, "A_TIME", details, float(current_bid), stop_price, peak_price, be_locked

    if not be_locked:
        tag = "[SL]"
    elif trail_enabled and stop_price > be_floor_stop + 1e-12:
        tag = "[TR]"
    else:
        tag = "[BE]"
    return False, "", f"{tag} Stop={stop_price:.6g} | TP={cur_tp:.6g}", 0.0, stop_price, peak_price, be_locked


def evaluate_position_exit_b_step(
    entry_price, current_bid, entry_atr_1h, cur_atr_1h, hold_hours,
    state_stop_price, state_peak_price, state_be_locked, state_trail_active,
    fee_pct=0.15, slip_in=0.0008, bar_open=0.0, bar_low=0.0, bar_high=0.0, cfg=None,
    is_climax_1h=False, state_climax_armed=False, return_climax=True
):
    """
    Шаг сопровождения позиции Engine B (Iter 111 Final):
      SL=2.3*ATR_1h | BE=0.50R(+0.08R) | Trail=1.3R (2.2*ATR_cap) | Parabolic>=2.5R (k=0.18, min=1.15)
      | Climax>=1.5R (1.2*ATR) | Stag=8h | MaxHold=72h.
    Все fallback-дефолты строго синхронизированы с DEFAULT_STRATEGY_CONFIG.
    """
    cfg = cfg or DEFAULT_STRATEGY_CONFIG
    climax_armed = bool(state_climax_armed)
    if entry_price <= 0 or entry_atr_1h <= 0:
        res = (False, "", "", 0.0, state_stop_price, state_peak_price, state_be_locked, state_trail_active)
        return res + (climax_armed,) if return_climax else res

    chk_low = float(bar_low) if bar_low > 0 else float(current_bid)
    chk_high = float(bar_high) if bar_high > 0 else float(current_bid)
    chk_open = float(bar_open) if bar_open > 0 else float(current_bid)

    sl_mult = float(cfg.get("B_SL_ATR_1H_MULT", DEFAULT_STRATEGY_CONFIG["B_SL_ATR_1H_MULT"]))
    be_r = float(cfg.get("B_BE_TRIGGER_R", DEFAULT_STRATEGY_CONFIG["B_BE_TRIGGER_R"]))
    be_floor_r = float(cfg.get("B_BE_FLOOR_R", DEFAULT_STRATEGY_CONFIG["B_BE_FLOOR_R"]))
    tr_act_r = float(cfg.get("B_TRAIL_ACTIVATE_R", DEFAULT_STRATEGY_CONFIG["B_TRAIL_ACTIVATE_R"]))
    trail_mult = float(cfg.get("B_TRAIL_ATR_1H_MULT", DEFAULT_STRATEGY_CONFIG["B_TRAIL_ATR_1H_MULT"]))
    max_hold_h = float(cfg.get("B_MAX_HOLD_HOURS", DEFAULT_STRATEGY_CONFIG["B_MAX_HOLD_HOURS"]))

    risk_abs = float(sl_mult * entry_atr_1h)
    be_exact = float(entry_price * (1.0 + float(fee_pct) / 100.0 + 2.0 * float(slip_in)))
    be_floor = be_exact + be_floor_r * risk_abs
    stop_price = float(state_stop_price) if state_stop_price > 0 else float(entry_price - risk_abs)
    peak_price = max(float(state_peak_price), float(entry_price))
    be_locked = bool(state_be_locked)
    trail_active = bool(state_trail_active)

    if chk_low <= stop_price:
        fill_hint = min(chk_open, stop_price)
        code = "B_TRAIL" if trail_active else ("B_BE" if be_locked else "B_SL")
        details = f"Low/Bid={chk_low:.6g} <= Stop={stop_price:.6g} (Peak={peak_price:.6g}) | Hold={hold_hours:.1f}h"
        res = (True, code, details, fill_hint, stop_price, peak_price, be_locked, trail_active)
        return res + (climax_armed,) if return_climax else res

    if chk_high > peak_price:
        peak_price = chk_high
    raw_cur_atr = float(cur_atr_1h) if (np.isfinite(cur_atr_1h) and cur_atr_1h > 0) else float(entry_atr_1h)
    atr_cap_mult = float(cfg.get("B_TRAIL_ATR_CAP_MULT", DEFAULT_STRATEGY_CONFIG["B_TRAIL_ATR_CAP_MULT"]))
    eff_atr = min(raw_cur_atr, atr_cap_mult * float(entry_atr_1h)) if atr_cap_mult > 0 else raw_cur_atr
    mfe_r = max(0.0, peak_price - be_exact) / max(risk_abs, 1e-12)

    if be_r < 50.0 and mfe_r >= be_r and be_floor > stop_price:
        stop_price = be_floor
        be_locked = True

    if mfe_r >= max(be_r + 0.30, tr_act_r):
        trail_active = True
        eff_trail_mult = trail_mult
        if cfg.get("B_PARABOLIC_TRAIL_ENABLE", DEFAULT_STRATEGY_CONFIG["B_PARABOLIC_TRAIL_ENABLE"]):
            par_start_r = float(cfg.get("B_TRAIL_PARABOLIC_START_R", DEFAULT_STRATEGY_CONFIG["B_TRAIL_PARABOLIC_START_R"]))
            if mfe_r > par_start_r:
                par_k = float(cfg.get("B_TRAIL_PARABOLIC_K", DEFAULT_STRATEGY_CONFIG["B_TRAIL_PARABOLIC_K"]))
                min_m = float(cfg.get("B_TRAIL_MIN_MULT", DEFAULT_STRATEGY_CONFIG["B_TRAIL_MIN_MULT"]))
                eff_trail_mult = max(min_m, trail_mult / (1.0 + par_k * (mfe_r - par_start_r)))
        tr_cand = peak_price - eff_trail_mult * eff_atr
        if tr_cand > stop_price:
            stop_price = tr_cand

    if cfg.get("B_CLIMAX_TRAIL_ENABLE", DEFAULT_STRATEGY_CONFIG["B_CLIMAX_TRAIL_ENABLE"]):
        cl_min_r = float(cfg.get("B_CLIMAX_MIN_R", DEFAULT_STRATEGY_CONFIG["B_CLIMAX_MIN_R"]))
        if is_climax_1h and mfe_r >= cl_min_r:
            climax_armed = True
        if climax_armed:
            cl_mult = float(cfg.get("B_CLIMAX_TRAIL_MULT", DEFAULT_STRATEGY_CONFIG["B_CLIMAX_TRAIL_MULT"]))
            cl_cand = max(be_floor, peak_price - cl_mult * eff_atr)
            if cl_cand > stop_price:
                stop_price = cl_cand
                trail_active = True
                be_locked = True

    stag_h = float(cfg.get("B_STAG_EXIT_HOURS") or 0.0)
    if stag_h > 0.0 and hold_hours >= stag_h and (not be_locked) and float(current_bid) < float(entry_price):
        details = f"Stagnation Hold={hold_hours:.1f}h >= {stag_h:.0f}h (no BE, Bid={current_bid:.6g} < Entry={entry_price:.6g})"
        res = (True, "B_STAG", details, float(current_bid), stop_price, peak_price, be_locked, trail_active)
        return res + (climax_armed,) if return_climax else res

    if hold_hours >= max_hold_h:
        details = f"Hold={hold_hours:.1f}h >= {max_hold_h:.0f}h | Bid={current_bid:.6g}"
        res = (True, "B_TIME", details, float(current_bid), stop_price, peak_price, be_locked, trail_active)
        return res + (climax_armed,) if return_climax else res

    mode_tag = "CLIMAX" if climax_armed else ("TRAIL" if trail_active else ("BE" if be_locked else "INIT"))
    res = (False, "", f"[{mode_tag}] Stop={stop_price:.6g} Peak={peak_price:.6g} MFE={mfe_r:.2f}R", 0.0, stop_price, peak_price, be_locked, trail_active)
    return res + (climax_armed,) if return_climax else res


def _numpy_hilbert_1d(x):
    """Аналитический сигнал через FFT (эквивалент scipy.signal.hilbert с точностью < 1e-14, 0 зависимостей от scipy)."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.shape[0]
    xf = np.fft.fft(arr)
    h = np.zeros(n, dtype=np.float64)
    if n % 2 == 0:
        h[0] = 1.0
        h[n // 2] = 1.0
        h[1 : n // 2] = 2.0
    else:
        h[0] = 1.0
        h[1 : (n + 1) // 2] = 2.0
    return np.fft.ifft(xf * h)


def causal_hilbert_freq_ratio(close_window):
    """Зеркально-дополненная причинная мгновенная частота преобразования Гильберта по окну [t-W+1..t]."""
    c = np.asarray(close_window, dtype=np.float64)
    w = len(c)
    if w < 10 or not np.all(np.isfinite(c)) or np.any(c <= 0.0):
        return 1.0
    y = np.log(c)
    x = np.arange(w, dtype=np.float64)
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    vx = float(np.mean((x - xm) ** 2))
    slope = float(np.mean((x - xm) * (y - ym))) / max(vx, 1e-12)
    detr = y - (slope * (x - xm) + ym)
    if float(np.std(detr)) < 1e-8:
        return 1.0
    pad = np.concatenate([detr[::-1], detr, detr[::-1]])
    analytic = _numpy_hilbert_1d(pad)[w : 2 * w]
    phase = np.unwrap(np.angle(analytic))
    dphi = np.abs(np.diff(phase))
    n_rec = 4 if w >= 14 else 3
    if len(dphi) <= n_rec + 3:
        return 1.0
    base_f = float(np.median(dphi[: len(dphi) - n_rec]))
    recent_f = float(np.mean(dphi[-n_rec:]))
    if base_f < 1e-6:
        return 1.0
    return recent_f / base_f


def evaluate_b_bruss_5m_exit(
    entry_price,
    cur_peak,
    bar_close_5m,
    bar_high_5m,
    closes_5m_window,
    entry_atr_1h,
    hold_hours,
    fee_pct=0.15,
    slip_in=0.0008,
    cfg=None,
):
    """
    Причинная проверка выхода B_BRUSS_5M (5m Bruss–Hilbert) строго на закрытии 5m-свечи
    ПОСЛЕ проверки штатного SL/BE/TRAIL/STAG/TIME (0% look-ahead, 100% паритет live <-> backtest).
    Возвращает кортеж (triggered: bool, freq_ratio: float, mfe_r: float).
    """
    cfg = cfg or DEFAULT_STRATEGY_CONFIG
    if not bool(cfg.get("B_BRUSS_5M_ENABLE", DEFAULT_STRATEGY_CONFIG["B_BRUSS_5M_ENABLE"])):
        return False, 1.0, 0.0

    obs_h = float(cfg.get("B_BRUSS_5M_OBS_HOURS", DEFAULT_STRATEGY_CONFIG["B_BRUSS_5M_OBS_HOURS"]))
    if float(hold_hours) < obs_h - 1e-9:
        return False, 1.0, 0.0

    ep = float(entry_price)
    pk = float(cur_peak)
    c_val = float(bar_close_5m)
    h_val = float(bar_high_5m)
    e_atr = float(entry_atr_1h)
    if not (ep > 0.0 and pk > 0.0 and c_val > 0.0 and h_val > 0.0 and np.isfinite(e_atr) and e_atr > 0.0):
        return False, 1.0, 0.0

    sl_mult_b = float(cfg.get("B_SL_ATR_1H_MULT", DEFAULT_STRATEGY_CONFIG["B_SL_ATR_1H_MULT"]))
    unit_risk_pct = max(100.0 * sl_mult_b * e_atr / ep, float(fee_pct) * 1.5)
    fric_pct = float(fee_pct) + 200.0 * float(slip_in)

    cur_net_pct = 100.0 * (c_val - ep) / ep - fric_pct
    if cur_net_pct <= 0.0:
        return False, 1.0, 0.0

    mfe_net_pct = 100.0 * (pk - ep) / ep - fric_pct
    mfe_r = max(0.0, mfe_net_pct) / max(unit_risk_pct, 1e-8)
    min_mfe_r = float(cfg.get("B_BRUSS_5M_MIN_MFE_R", DEFAULT_STRATEGY_CONFIG["B_BRUSS_5M_MIN_MFE_R"]))
    if mfe_r < min_mfe_r:
        return False, 1.0, mfe_r

    near_h = float(cfg.get("B_BRUSS_5M_NEAR_PEAK_HIGH", DEFAULT_STRATEGY_CONFIG["B_BRUSS_5M_NEAR_PEAK_HIGH"]))
    near_c = float(cfg.get("B_BRUSS_5M_NEAR_PEAK_CLOSE", DEFAULT_STRATEGY_CONFIG["B_BRUSS_5M_NEAR_PEAK_CLOSE"]))
    if not (h_val >= pk * near_h or c_val >= pk * near_c):
        return False, 1.0, mfe_r

    hilb_w = int(cfg.get("B_BRUSS_5M_HILB_W", DEFAULT_STRATEGY_CONFIG["B_BRUSS_5M_HILB_W"]))
    if closes_5m_window is None or len(closes_5m_window) < hilb_w:
        return False, 1.0, mfe_r

    f_rat = causal_hilbert_freq_ratio(closes_5m_window[-hilb_w:])
    thr = float(cfg.get("B_BRUSS_5M_FREQ_RATIO", DEFAULT_STRATEGY_CONFIG["B_BRUSS_5M_FREQ_RATIO"]))
    return bool(f_rat >= thr), float(f_rat), float(mfe_r)




def _t1_rolling_sum_1d(arr, window):
    a = np.asarray(arr, dtype=np.float64)
    n = len(a)
    w = int(window)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or w <= 0:
        return out
    fin = np.isfinite(a)
    a0 = np.where(fin, a, 0.0)
    cs = np.cumsum(np.insert(a0, 0, 0.0))
    cc = np.cumsum(np.insert(fin.astype(np.int32), 0, 0))
    if n >= w:
        s_w = cs[w:] - cs[:-w]
        c_w = cc[w:] - cc[:-w]
        out[w - 1 :] = np.where(c_w >= max(1, w // 2), s_w, np.nan)
    return out


def _t1_wilder_atr_1d(high, low, close, period=14):
    h = np.asarray(high, dtype=np.float64)
    l = np.asarray(low, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    out = np.full(n, np.nan, dtype=np.float64)
    p = int(period)
    if n < p + 1:
        return out
    tr = np.empty(n, dtype=np.float64)
    tr[0] = h[0] - l[0]
    pc = c[:-1]
    tr[1:] = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - pc), np.abs(l[1:] - pc)))
    init_sl = tr[1 : p + 1]
    init_fin = init_sl[np.isfinite(init_sl)]
    if len(init_fin) == 0:
        return out
    cur = float(np.mean(init_fin))
    out[p] = cur
    alpha = 1.0 / float(p)
    for i in range(p + 1, n):
        v = tr[i]
        if np.isfinite(v):
            cur = cur + alpha * (v - cur)
        out[i] = cur
    return out


def compute_t1_vwap_5m_series(
    open_times_5m,
    high_5m,
    low_5m,
    close_5m,
    vol_5m,
    qvol_5m,
    btc_open_times_5m,
    btc_close_5m,
    win_n=24,
    atr_period=14,
):
    """
    Строго причинный векторный расчет 5m метрик T1(vwap) Blow-off (100% паритет live <-> backtest <-> lab):
      - rs_btc_24_atr = (log(C[t]/C[t-win_n]) - sum(log(BTC[k]/BTC[k-1]), win_n)) / NATR_5m[t]
      - vwap_24_z     = clip((C[t] - VWAP_win_n[t]) / ATR_5m[t], -20, 20)
    """
    ot = np.asarray(open_times_5m, dtype=np.int64)
    h = np.asarray(high_5m, dtype=np.float64)
    l = np.asarray(low_5m, dtype=np.float64)
    c = np.asarray(close_5m, dtype=np.float64)
    v = np.asarray(vol_5m, dtype=np.float64)
    qv = np.asarray(qvol_5m, dtype=np.float64)
    n = len(c)
    w = int(win_n)
    rs_out = np.full(n, np.nan, dtype=np.float64)
    vw_out = np.full(n, np.nan, dtype=np.float64)
    if n < max(w + 1, int(atr_period) + 1):
        return rs_out, vw_out

    atr5 = _t1_wilder_atr_1d(h, l, c, period=int(atr_period))
    natr5 = np.full(n, np.nan, dtype=np.float64)
    ok_na = np.isfinite(atr5) & np.isfinite(c) & (c > 1e-12)
    natr5[ok_na] = atr5[ok_na] / c[ok_na]

    lret_w = np.full(n, np.nan, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ok_w = (c[w:] > 0.0) & (c[:-w] > 0.0)
        lret_w[w:] = np.where(ok_w, np.log(c[w:] / c[:-w]), np.nan)

    btc_lr_al = np.zeros(n, dtype=np.float64)
    if btc_open_times_5m is not None and btc_close_5m is not None and len(btc_close_5m) > 1:
        b_ot = np.asarray(btc_open_times_5m, dtype=np.int64)
        b_c = np.asarray(btc_close_5m, dtype=np.float64)
        b_lr1 = np.zeros(len(b_c), dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            ok_b = (b_c[1:] > 0.0) & (b_c[:-1] > 0.0)
            b_lr1[1:] = np.where(ok_b, np.log(b_c[1:] / b_c[:-1]), 0.0)
        pos = np.searchsorted(b_ot, ot)
        ok_p = (pos < len(b_ot)) & (b_ot[np.minimum(pos, len(b_ot) - 1)] == ot)
        btc_lr_al[ok_p] = b_lr1[pos[ok_p]]

    btc_lr_w = _t1_rolling_sum_1d(btc_lr_al, w)
    ok_rs = np.isfinite(lret_w) & np.isfinite(btc_lr_w) & np.isfinite(natr5) & (natr5 > 1e-6)
    rs_out[ok_rs] = (lret_w[ok_rs] - btc_lr_w[ok_rs]) / natr5[ok_rs]

    v_w = _t1_rolling_sum_1d(v, w)
    qv_w = _t1_rolling_sum_1d(qv, w)
    vwap_w = np.full(n, np.nan, dtype=np.float64)
    ok_vw = np.isfinite(qv_w) & np.isfinite(v_w) & (v_w > 1e-12)
    vwap_w[ok_vw] = qv_w[ok_vw] / v_w[ok_vw]

    ok_vz = np.isfinite(c) & np.isfinite(vwap_w) & np.isfinite(atr5) & (atr5 > 1e-12)
    vw_out[ok_vz] = np.clip((c[ok_vz] - vwap_w[ok_vz]) / atr5[ok_vz], -20.0, 20.0)
    return rs_out, vw_out


def evaluate_b_t1_vwap_5m_exit(
    entry_price,
    cur_peak,
    bar_close_5m,
    entry_atr_1h,
    hold_hours,
    rs_btc_24_atr,
    vwap_24_z,
    fee_pct=0.15,
    slip_in=0.0008,
    cfg=None,
):
    """
    Причинная проверка выхода B_T1_BLOWOFF (T1(vwap) Direct >= 4.0R) строго на закрытии 5m-свечи
    ПОСЛЕ проверки штатного SL/BE/TRAIL/STAG/TIME (0% look-ahead, 100% паритет live <-> backtest).
    Возвращает кортеж (triggered: bool, rs24: float, vwap_z: float, mfe_r: float).
    """
    cfg = cfg or DEFAULT_STRATEGY_CONFIG
    rs_v = float(rs_btc_24_atr) if (rs_btc_24_atr is not None and np.isfinite(rs_btc_24_atr)) else np.nan
    vw_v = float(vwap_24_z) if (vwap_24_z is not None and np.isfinite(vwap_24_z)) else np.nan
    if not bool(cfg.get("B_T1_VWAP_ENABLE", DEFAULT_STRATEGY_CONFIG["B_T1_VWAP_ENABLE"])):
        return False, rs_v, vw_v, 0.0

    obs_h = float(cfg.get("B_T1_VWAP_OBS_HOURS", DEFAULT_STRATEGY_CONFIG["B_T1_VWAP_OBS_HOURS"]))
    if float(hold_hours) < obs_h - 1e-9:
        return False, rs_v, vw_v, 0.0

    ep = float(entry_price)
    pk = float(cur_peak)
    c_val = float(bar_close_5m)
    e_atr = float(entry_atr_1h)
    if not (ep > 0.0 and pk > 0.0 and c_val > 0.0 and np.isfinite(e_atr) and e_atr > 0.0):
        return False, rs_v, vw_v, 0.0

    sl_mult_b = float(cfg.get("B_SL_ATR_1H_MULT", DEFAULT_STRATEGY_CONFIG["B_SL_ATR_1H_MULT"]))
    unit_risk_pct = max(100.0 * sl_mult_b * e_atr / ep, float(fee_pct) * 1.5)
    fric_pct = float(fee_pct) + 200.0 * float(slip_in)

    cur_net_pct = 100.0 * (c_val - ep) / ep - fric_pct
    if cur_net_pct <= 0.0:
        return False, rs_v, vw_v, 0.0

    mfe_net_pct = 100.0 * (pk - ep) / ep - fric_pct
    mfe_r = max(0.0, mfe_net_pct) / max(unit_risk_pct, 1e-8)
    min_mfe_r = float(cfg.get("B_T1_VWAP_MIN_MFE_R", DEFAULT_STRATEGY_CONFIG["B_T1_VWAP_MIN_MFE_R"]))
    if mfe_r < min_mfe_r:
        return False, rs_v, vw_v, mfe_r

    if not (np.isfinite(rs_v) and np.isfinite(vw_v)):
        return False, rs_v, vw_v, mfe_r

    rs_thr = float(cfg.get("B_T1_VWAP_RS_BTC_24_MIN", DEFAULT_STRATEGY_CONFIG["B_T1_VWAP_RS_BTC_24_MIN"]))
    vw_thr = float(cfg.get("B_T1_VWAP_24_Z_MIN", DEFAULT_STRATEGY_CONFIG["B_T1_VWAP_24_Z_MIN"]))
    return bool(rs_v >= rs_thr and vw_v >= vw_thr), rs_v, vw_v, float(mfe_r)


def resolve_engine_b_cooldown_sec(exit_code_or_msg="", cfg=None, cooldown_b_sec_override=None, cooldown_b_be_sec_override=None):
    """
    Единый расчет кулдауна Engine B (100% паритет live <-> backtest):
      - Для микро-безубытка B_BE возвращает короткий B_BE_COOLDOWN_SEC (по умолчанию 1800с = 30 мин),
        чтобы пропустить шум ближайшего часа, но не блокировать 2-ю волну ралли на следующем часе.
      - Для остальных выходов Engine B (B_SL, B_STAG, B_TRAIL, B_BRUSS_5M, B_TIME) возвращает полный B_COOLDOWN_SEC (21600с = 6ч).
    Принимает как чистый exit_code ("B_BE"), так и строку сообщения выхода ("--SELL.--EXIT.[B_BE:...]").
    """
    cfg = cfg or DEFAULT_STRATEGY_CONFIG
    raw = str(exit_code_or_msg or "").strip().upper()
    is_b_be = (raw == "B_BE") or ("EXIT.[B_BE:" in raw) or ("EXIT.[B_BE]" in raw) or ("[B_BE:" in raw)
    if is_b_be:
        val = cooldown_b_be_sec_override if cooldown_b_be_sec_override is not None else cfg.get("B_BE_COOLDOWN_SEC", DEFAULT_STRATEGY_CONFIG["B_BE_COOLDOWN_SEC"])
        return max(0.0, float(val))
    val = cooldown_b_sec_override if cooldown_b_sec_override is not None else cfg.get("B_COOLDOWN_SEC", DEFAULT_STRATEGY_CONFIG["B_COOLDOWN_SEC"])
    return max(0.0, float(val))


# =========================================================================
# РИСК-САЙЗИНГ (POTENTIAL VOLCAP + ALTBREADTH) И АВТО-ПЛАН БАЛАНСОВ
# =========================================================================

def calc_engine_b_potential_score(ret6h_atr, vol_regime_6h, tb_share_6h, natr1h_pct, funding_rate_pct=None):
    """Непрерывный безразмерный скор статистического потенциала лидера ралли [0.0 .. 1.0]."""
    r_atr = float(ret6h_atr) if (ret6h_atr is not None and np.isfinite(ret6h_atr)) else 4.0
    vr = float(vol_regime_6h) if (vol_regime_6h is not None and np.isfinite(vol_regime_6h)) else 6.0
    tb = float(tb_share_6h) if (tb_share_6h is not None and np.isfinite(tb_share_6h)) else 0.58
    natr = float(natr1h_pct) if (natr1h_pct is not None and np.isfinite(natr1h_pct)) else 2.0
    fr = 0.005
    if funding_rate_pct not in ("", None):
        try:
            fr_f = float(funding_rate_pct)
            if np.isfinite(fr_f):
                fr = fr_f
        except (TypeError, ValueError):
            fr = 0.005
    s_fresh = float(np.clip(1.0 - max(0.0, r_atr - 3.6) / 3.2, 0.0, 1.0))
    s_vol = float(np.clip(1.0 - max(0.0, vr - 7.0) / 14.0, 0.0, 1.0))
    s_tb = float(np.clip((tb - 0.55) / 0.12, 0.0, 1.0))
    s_natr = float(np.clip(1.0 - max(0.0, natr - 2.2) / 2.0, 0.0, 1.0))
    s_fr = 1.0 if (0.000 <= fr <= 0.016) else (0.55 if (-0.010 <= fr < 0.000 or 0.016 < fr <= 0.020) else 0.20)
    return round(0.30 * s_fresh + 0.25 * s_vol + 0.20 * s_tb + 0.15 * s_natr + 0.10 * s_fr, 4)


def calc_engine_a_alloc(
    base_alloc_pct, os_pct=None, cfg=None,
    mode_override=None, alloc_min_override=None, alloc_max_override=None,
    os_lo_override=None, os_hi_override=None, os_thr_override=None,
):
    """
    Итер. 112 Final (C4): адаптивный сайзинг Engine A по глубине рыночного каскада OS% (0% look-ahead).
      - "continuous": w_min + (w_max - w_min) * clip((OS - os_lo) / (os_hi - os_lo), 0, 1)
                      по умолчанию OS[20..70%] -> [20..40%] на каждый из 2 слотов A.
      - "step": w_max при OS >= os_thr, иначе w_min.
      - "flat" / "off": фиксированный base_alloc_pct (эталон Iter 111 = 25%).
    """
    cfg = cfg or DEFAULT_STRATEGY_CONFIG
    mode = str(mode_override if mode_override is not None else cfg.get("A_OS_SIZING_MODE", "continuous")).lower()
    if mode in ("flat", "off", "none", "false", "0") or os_pct is None or not np.isfinite(os_pct):
        return max(0.0, min(1.0, float(base_alloc_pct)))
    os_v = float(os_pct)
    w_min = float(alloc_min_override if alloc_min_override is not None else cfg.get("A_ALLOC_MIN", 0.20))
    w_max = float(alloc_max_override if alloc_max_override is not None else cfg.get("A_ALLOC_MAX", 0.40))
    if w_max < w_min:
        w_min, w_max = w_max, w_min
    if mode == "step":
        thr = float(os_thr_override if os_thr_override is not None else cfg.get("A_OS_THR", 50.0))
        return max(0.0, min(1.0, w_max if os_v >= thr else w_min))
    os_lo = float(os_lo_override if os_lo_override is not None else cfg.get("A_OS_LO", 20.0))
    os_hi = float(os_hi_override if os_hi_override is not None else cfg.get("A_OS_HI", 70.0))
    frac = float(np.clip((os_v - os_lo) / max(os_hi - os_lo, 1.0), 0.0, 1.0))
    return max(0.0, min(1.0, float(w_min + (w_max - w_min) * frac)))


def calc_alt_breadth_scale(
    alt_breadth_ema50, cfg=None,
    mode_override=None, thr_override=None, scale_override=None
):
    """
    Итер. 110 (G3 / G5): макро-масштаб риска Engine B по ширине альткоинов > EMA50_1h (0% look-ahead).
      - "step" (G3): при alt_breadth_ema50 < thr (40%) -> scale (0.70x), иначе 1.0x
      - "continuous" (G5): clip(cont_min + (1 - cont_min) * (ab50 / cont_ref), cont_min, 1.0)
      - "off": всегда 1.0x
    """
    if alt_breadth_ema50 is None or not np.isfinite(alt_breadth_ema50):
        return 1.0
    cfg = cfg or DEFAULT_STRATEGY_CONFIG
    mode = str(mode_override if mode_override is not None else cfg.get("B_ALT_BREADTH_MODE", "step")).lower()
    if mode in ("off", "none", "false", "0"):
        return 1.0
    ab50 = float(alt_breadth_ema50)
    if mode == "continuous":
        c_min = float(cfg.get("B_ALT_BREADTH_CONT_MIN", 0.60))
        c_ref = max(1.0, float(cfg.get("B_ALT_BREADTH_CONT_REF", 50.0)))
        return float(np.clip(c_min + (1.0 - c_min) * (ab50 / c_ref), c_min, 1.0))
    thr = float(thr_override) if thr_override is not None else float(cfg.get("B_ALT_BREADTH_THR", 40.0))
    sc = float(scale_override) if scale_override is not None else float(cfg.get("B_ALT_BREADTH_SCALE", 0.70))
    return max(0.0, min(1.0, sc)) if ab50 < thr else 1.0



# =========================================================================
# ПРИЧИННЫЙ МОДУЛЬ PURE BOCPD (RMT AR1 + DFA HURST + ADAMS-MACKAY BOCPD)
# =========================================================================

_BOCPD_DFA_SCALES = (6, 12, 24, 48)
_BOCPD_DFA_LOG_S = np.log(np.asarray(_BOCPD_DFA_SCALES, dtype=np.float64))
_BOCPD_DFA_LOG_S_C = _BOCPD_DFA_LOG_S - np.mean(_BOCPD_DFA_LOG_S)
_BOCPD_DFA_LOG_S_DEN = float(np.sum(_BOCPD_DFA_LOG_S_C * _BOCPD_DFA_LOG_S_C))
_BOCPD_DFA_X_C = {s: (np.arange(s, dtype=np.float64) - 0.5 * (s - 1)) for s in _BOCPD_DFA_SCALES}
_BOCPD_DFA_X_DEN = {s: float(np.sum(_BOCPD_DFA_X_C[s] * _BOCPD_DFA_X_C[s])) for s in _BOCPD_DFA_SCALES}


def compute_dfa_hurst_1d(rets_window):
    """Показатель Херста H через DFA-1 на окне доходностей длины >= 48 (0% look-ahead)."""
    r = np.asarray(rets_window, dtype=np.float64)
    n = len(r)
    if n < 48 or not np.all(np.isfinite(r)):
        return np.nan
    if float(np.std(r)) <= 1e-12:
        return 0.50
    y = np.cumsum(r - float(np.mean(r)))
    log_f = np.empty(len(_BOCPD_DFA_SCALES), dtype=np.float64)
    for idx_s, s in enumerate(_BOCPD_DFA_SCALES):
        n_seg = n // s
        if n_seg < 2:
            return np.nan
        seg = y[n - n_seg * s :].reshape(n_seg, s)
        seg_mean = np.mean(seg, axis=1, keepdims=True)
        xc = _BOCPD_DFA_X_C[s]
        slope = np.sum((seg - seg_mean) * xc[None, :], axis=1, keepdims=True) / _BOCPD_DFA_X_DEN[s]
        resid = (seg - seg_mean) - slope * xc[None, :]
        log_f[idx_s] = math.log(max(float(np.sqrt(np.mean(resid * resid))), 1e-12))
    h = float(np.sum(_BOCPD_DFA_LOG_S_C * (log_f - float(np.mean(log_f)))) / _BOCPD_DFA_LOG_S_DEN)
    return float(np.clip(h, 0.05, 0.95))


def rolling_dfa_hurst_1d(lrets, window=96):
    n = len(lrets)
    out = np.full(n, np.nan, dtype=np.float64)
    w = int(window)
    for t in range(w - 1, n):
        out[t] = compute_dfa_hurst_1d(lrets[t - w + 1 : t + 1])
    return out


def compute_bocpd_adams_mackay(signal_1d, hazard_lambda=72.0, max_rl=168, cp_horizon=6):
    """Точный причинный Adams-MacKay BOCPD (Student-t predictive, NIG prior) на чистом NumPy."""
    y = np.asarray(signal_1d, dtype=np.float64)
    n = len(y)
    cp_prob = np.full(n, np.nan, dtype=np.float64)
    exp_rl = np.full(n, np.nan, dtype=np.float64)

    h = 1.0 / max(float(hazard_lambda), 2.0)
    mu0, kappa0, alpha0, beta0 = 0.0, 1.0, 2.0, 0.5
    lg_a = np.array([math.lgamma(alpha0 + 0.5 * r) for r in range(max_rl + 2)], dtype=np.float64)
    lg_a_half = np.array([math.lgamma(alpha0 + 0.5 * (r + 1)) for r in range(max_rl + 2)], dtype=np.float64)

    R = np.array([1.0], dtype=np.float64)
    mu = np.array([mu0], dtype=np.float64)
    kappa = np.array([kappa0], dtype=np.float64)
    alpha = np.array([alpha0], dtype=np.float64)
    beta = np.array([beta0], dtype=np.float64)
    seen_finite = False

    for t in range(n):
        xt = float(y[t])
        if not np.isfinite(xt):
            if seen_finite:
                cp_prob[t] = float(np.sum(R[: min(len(R), cp_horizon + 1)]))
                exp_rl[t] = float(np.sum(np.arange(len(R), dtype=np.float64) * R))
            continue
        seen_finite = True
        k_len = len(R)
        df = 2.0 * alpha
        scale_sq = beta * (kappa + 1.0) / (alpha * kappa)
        diff = xt - mu
        log_pred = (
            lg_a_half[:k_len]
            - lg_a[:k_len]
            - 0.5 * np.log(df * math.pi * scale_sq)
            - 0.5 * (df + 1.0) * np.log1p((diff * diff) / (df * scale_sq))
        )
        pred = np.exp(log_pred - float(np.max(log_pred)))
        growth = R * pred * (1.0 - h)
        cp = float(np.sum(R * pred) * h)

        R_new = np.empty(min(k_len + 1, max_rl + 1), dtype=np.float64)
        R_new[0] = cp
        if k_len < max_rl + 1:
            R_new[1:] = growth
        else:
            R_new[1:-1] = growth[:-2]
            R_new[-1] = growth[-2] + growth[-1]
        s_r = float(np.sum(R_new))
        R = (R_new / s_r) if s_r > 1e-18 else np.array([1.0], dtype=np.float64)

        kappa_new = kappa + 1.0
        mu_new = (kappa * mu + xt) / kappa_new
        alpha_new = alpha + 0.5
        beta_new = beta + (kappa * diff * diff) / (2.0 * kappa_new)
        L = len(R) - 1
        mu = np.concatenate(([mu0], mu_new[:L]))
        kappa = np.concatenate(([kappa0], kappa_new[:L]))
        alpha = np.concatenate(([alpha0], alpha_new[:L]))
        beta = np.concatenate(([beta0], beta_new[:L]))

        cp_prob[t] = float(np.sum(R[: min(len(R), cp_horizon + 1)]))
        exp_rl[t] = float(np.sum(np.arange(len(R), dtype=np.float64) * R))

    return cp_prob, exp_rl


def compute_bocpd_regime_series(lret_mat, qv_mat, alt_breadth_ema50_1h, cfg=None):
    """Единый расчет 1h рядов RMT AR1, Market Hurst DFA и BOCPD (100% паритет ботов и бэктестеров)."""
    cfg = cfg or DEFAULT_STRATEGY_CONFIG
    W = int(cfg.get("B_BOCPD_RMT_WIN", 72))
    top_n = int(cfg.get("B_BOCPD_RMT_TOP_N", 60))
    hurst_w = int(cfg.get("B_BOCPD_HURST_WIN", 96))
    lam = float(cfg.get("B_BOCPD_LAMBDA", 72.0))
    hor = int(cfg.get("B_BOCPD_HORIZON", 6))

    T1h = int(lret_mat.shape[1]) if lret_mat.ndim == 2 else 0
    if T1h == 0 or lret_mat.shape[0] < 10:
        z = np.full(T1h, np.nan, dtype=np.float64)
        return {"bocpd_cp_prob": z, "bocpd_expected_rl": z.copy(), "rmt_ar1": z.copy(), "mkt_hurst_dfa": z.copy()}

    mkt_ret_1h = np.zeros(T1h, dtype=np.float64)
    for t in range(T1h):
        col = lret_mat[:, t]
        fin = col[np.isfinite(col)]
        if len(fin) >= 5:
            mkt_ret_1h[t] = float(np.median(fin))
    mkt_hurst = rolling_dfa_hurst_1d(mkt_ret_1h, window=hurst_w)

    rmt_ar1 = np.full(T1h, np.nan, dtype=np.float64)
    cs_qv = np.cumsum(np.pad(qv_mat, ((0, 0), (1, 0))), axis=1)
    for t in range(W - 1, T1h):
        sub = lret_mat[:, t - W + 1 : t + 1]
        valid_mask = np.all(np.isfinite(sub), axis=1)
        if int(np.sum(valid_mask)) < 10:
            continue
        cand_rows = np.flatnonzero(valid_mask)
        stds = np.std(sub[cand_rows], axis=1)
        cand_rows = cand_rows[stds > 1e-10]
        if len(cand_rows) < 10:
            continue
        qv_w = cs_qv[cand_rows, t + 1] - cs_qv[cand_rows, t + 1 - W]
        sel_rows = cand_rows[np.argpartition(qv_w, -top_n)[-top_n:]] if len(cand_rows) > top_n else cand_rows
        X = lret_mat[sel_rows, t - W + 1 : t + 1]
        Z = (X - np.mean(X, axis=1, keepdims=True)) / np.maximum(np.std(X, axis=1, keepdims=True), 1e-12)
        evals = np.maximum(np.linalg.eigvalsh((Z @ Z.T) / float(W))[::-1], 0.0)
        tot_e = float(np.sum(evals))
        if tot_e > 1e-12:
            rmt_ar1[t] = float(evals[0] / tot_e)

    ab = np.asarray(alt_breadth_ema50_1h, dtype=np.float64)
    comp_sig = np.where(
        np.isfinite(rmt_ar1) & np.isfinite(mkt_hurst) & np.isfinite(ab),
        ((ab / 100.0 - 0.50) - (rmt_ar1 - 0.40) + 0.50 * (mkt_hurst - 0.50)) / 0.30,
        np.nan,
    )
    cp_prob, exp_rl = compute_bocpd_adams_mackay(comp_sig, hazard_lambda=lam, max_rl=168, cp_horizon=hor)
    return {
        "bocpd_cp_prob": cp_prob,
        "bocpd_expected_rl": exp_rl,
        "rmt_ar1": rmt_ar1,
        "mkt_hurst_dfa": mkt_hurst,
    }


def compute_live_hourly_bocpd(scan_results, master_1h_open_times, cfg=None):
    """Вычисляет текущий BOCPD cp_prob в живом боте по 200 закрытым 1h-свечам сканера (0 доп. API-запросов)."""
    cfg = cfg or DEFAULT_STRATEGY_CONFIG
    master_ot = np.asarray(master_1h_open_times, dtype=np.int64)
    T1h = len(master_ot)
    usdt_rows = sorted(
        [r for r in scan_results if str(r.get("pair", "")).upper().endswith("USDT") and "_1h_open_times" in r],
        key=lambda x: str(x["pair"]).upper(),
    )
    if T1h < 100 or len(usdt_rows) < 10:
        return {"bocpd_cp_prob": np.nan, "bocpd_expected_rl": np.nan, "rmt_ar1": np.nan, "mkt_hurst_dfa": np.nan, "valid_pairs": len(usdt_rows)}

    P = len(usdt_rows)
    lret_mat = np.full((P, T1h), np.nan, dtype=np.float64)
    qv_mat = np.zeros((P, T1h), dtype=np.float64)
    alt_liq = np.zeros(T1h, dtype=np.float64)
    alt_above = np.zeros(T1h, dtype=np.float64)

    for r_i, r in enumerate(usdt_rows):
        ot = np.asarray(r["_1h_open_times"], dtype=np.int64)
        c = np.asarray(r["_1h_closes"], dtype=np.float64)
        qv = np.asarray(r["_1h_qv_usdt"], dtype=np.float64)
        idx = np.searchsorted(master_ot, ot)
        ok = (idx < T1h) & (master_ot[np.minimum(idx, T1h - 1)] == ot)
        if int(np.sum(ok)) < 10:
            continue
        pos = idx[ok]
        c_ok = c[ok]
        qv_mat[r_i, pos] = qv[ok]
        lr = np.full(len(c_ok), np.nan, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            v_ok = (c_ok[1:] > 0.0) & (c_ok[:-1] > 0.0)
            lr[1:] = np.where(v_ok, np.log(c_ok[1:] / c_ok[:-1]), np.nan)
        lret_mat[r_i, pos] = lr
        if "_1h_has_ema50" in r and "_1h_above_ema50" in r:
            he = np.asarray(r["_1h_has_ema50"], dtype=bool)[ok]
            ae = np.asarray(r["_1h_above_ema50"], dtype=bool)[ok]
            if "_1h_is_liq_ab" in r:
                la = np.asarray(r["_1h_is_liq_ab"], dtype=bool)[ok]
                mask_e = he & la
            else:
                mask_e = he
            if np.any(mask_e):
                alt_liq[pos[mask_e]] += 1.0
                alt_above[pos[mask_e & ae]] += 1.0

    ab_1h = np.where(alt_liq > 0.0, (alt_above / np.maximum(alt_liq, 1.0)) * 100.0, 50.0)
    res = compute_bocpd_regime_series(lret_mat, qv_mat, ab_1h, cfg=cfg)
    return {
        "bocpd_cp_prob": float(res["bocpd_cp_prob"][-1]) if np.isfinite(res["bocpd_cp_prob"][-1]) else np.nan,
        "bocpd_expected_rl": float(res["bocpd_expected_rl"][-1]) if np.isfinite(res["bocpd_expected_rl"][-1]) else np.nan,
        "rmt_ar1": float(res["rmt_ar1"][-1]) if np.isfinite(res["rmt_ar1"][-1]) else np.nan,
        "mkt_hurst_dfa": float(res["mkt_hurst_dfa"][-1]) if np.isfinite(res["mkt_hurst_dfa"][-1]) else np.nan,
        "valid_pairs": P,
    }


def is_bocpd_veto(bocpd_cp_prob, cfg=None, mode_override=None, thr_override=None):
    """Возвращает True только в режиме B_BOCPD_MODE='veto' при превышении порога (fail-open при NaN)."""
    cfg = cfg or DEFAULT_STRATEGY_CONFIG
    mode = str(mode_override if mode_override is not None else cfg.get("B_BOCPD_MODE", "off")).lower()
    if mode != "veto" or bocpd_cp_prob is None:
        return False
    try:
        v = float(bocpd_cp_prob)
    except (TypeError, ValueError):
        return False
    if not np.isfinite(v):
        return False
    thr = float(thr_override if thr_override is not None else cfg.get("B_BOCPD_THR", 0.08))
    return v > thr


def calc_bocpd_scale(bocpd_cp_prob, cfg=None, mode_override=None, thr_override=None, scale_override=None):
    """Возвращает множитель сайзинга Engine B по BOCPD [0.0..1.0] (fail-open = 1.0 при NaN/None)."""
    cfg = cfg or DEFAULT_STRATEGY_CONFIG
    mode = str(mode_override if mode_override is not None else cfg.get("B_BOCPD_MODE", "off")).lower()
    if mode in ("off", "none", "false", "0") or bocpd_cp_prob is None:
        return 1.0
    try:
        v = float(bocpd_cp_prob)
    except (TypeError, ValueError):
        return 1.0
    if not np.isfinite(v):
        return 1.0
    thr = float(thr_override if thr_override is not None else cfg.get("B_BOCPD_THR", 0.08))
    if mode == "veto":
        return 0.0 if v > thr else 1.0
    if mode == "step":
        sc = float(scale_override if scale_override is not None else cfg.get("B_BOCPD_SCALE", 0.50))
        return max(0.0, min(1.0, sc)) if v > thr else 1.0
    if mode == "continuous":
        lo = float(cfg.get("B_BOCPD_CONT_LO", 0.06))
        hi = float(cfg.get("B_BOCPD_CONT_HI", 0.16))
        s_min = float(cfg.get("B_BOCPD_CONT_MIN", 0.40))
        if v <= lo:
            return 1.0
        if v >= hi:
            return max(0.0, min(1.0, s_min))
        frac = (v - lo) / max(hi - lo, 1e-9)
        return float(1.0 - frac * (1.0 - s_min))
    return 1.0


def compute_vol_time_entropy_5m(qv5_window, win_bars=72):
    """
    Нормированная временная энтропия Шеннона 5m оборота за win_bars закрытых баров в [0, 1] (0% look-ahead).
    Близко к 1.0 => равномерное 6ч органическое накопление; ниже => 1-2-барный флеш-спайк.
    """
    if qv5_window is None:
        return np.nan
    arr = np.asarray(qv5_window, dtype=np.float64)
    w = int(win_bars)
    if w < 12 or len(arr) < w:
        return np.nan
    qv_w = np.maximum(arr[-w:], 0.0)
    qv_sum = float(np.sum(qv_w))
    if not np.isfinite(qv_sum) or qv_sum <= 1e-12:
        return np.nan
    p = qv_w / qv_sum
    p_pos = p[p > 1e-15]
    if len(p_pos) == 0:
        return np.nan
    ent = -float(np.sum(p_pos * np.log(p_pos)))
    return float(np.clip(ent / math.log(float(w)), 0.0, 1.0))


def calc_vol_time_ent_scale(
    vol_time_ent,
    cfg=None,
    mode_override=None,
    thr_override=None,
    hi_scale_override=None,
    lo_scale_override=None,
):
    """
    Возвращает множитель сайзинга Engine B по временной энтропии 5m оборота (fail-open = 1.0 при NaN/None).
    По умолчанию 10_BN_88_120_93: >= 0.88 -> x1.20, < 0.88 -> x0.93.
    """
    cfg = cfg or DEFAULT_STRATEGY_CONFIG
    mode = str(mode_override if mode_override is not None else cfg.get("B_VOL_ENT_MODE", "off")).lower()
    if mode in ("off", "none", "false", "0") or vol_time_ent is None:
        return 1.0
    try:
        v = float(vol_time_ent)
    except (TypeError, ValueError):
        return 1.0
    if not np.isfinite(v):
        return 1.0
    hi_sc = float(hi_scale_override if hi_scale_override is not None else cfg.get("B_VOL_ENT_HI_SCALE", 1.20))
    lo_sc = float(lo_scale_override if lo_scale_override is not None else cfg.get("B_VOL_ENT_LO_SCALE", 0.93))
    if mode == "step":
        thr = float(thr_override if thr_override is not None else cfg.get("B_VOL_ENT_THR", 0.88))
        return max(0.0, hi_sc) if v >= thr else max(0.0, lo_sc)
    if mode == "continuous":
        lo_x = float(cfg.get("B_VOL_ENT_CONT_LO", 0.84))
        hi_x = float(cfg.get("B_VOL_ENT_CONT_HI", 0.90))
        frac = float(np.clip((v - lo_x) / max(hi_x - lo_x, 1e-9), 0.0, 1.0))
        return max(0.0, float(lo_sc + frac * (hi_sc - lo_sc)))
    return 1.0


_MFDFA_QR_CACHE = {}


def _get_mfdfa_poly_qr(seg_len, poly_order=1):
    key = (int(seg_len), int(poly_order))
    q_mat = _MFDFA_QR_CACHE.get(key)
    if q_mat is None:
        t_grid = np.linspace(-1.0, 1.0, int(seg_len), dtype=np.float64)
        v_mat = np.vstack([t_grid ** k for k in range(int(poly_order) + 1)]).T
        q_mat, _ = np.linalg.qr(v_mat)
        _MFDFA_QR_CACHE[key] = q_mat
    return q_mat


def _resolve_mfdfa_scales(win_bars):
    w = int(win_bars)
    if w == 144:
        return (4, 6, 9, 14, 22, 36)
    if w == 72:
        return (4, 6, 9, 12, 18)
    if w == 288:
        return (5, 8, 13, 21, 36, 60)
    hi_s = max(12, w // 4)
    raw_s = np.unique(np.round(np.geomspace(4, hi_s, 6)).astype(np.int64))
    return tuple(int(x) for x in raw_s if 4 <= int(x) <= w // 3)


def compute_mfdfa_dh2_5m(closes_5m_window, win_bars=144, poly_order=1):
    """
    Каузальная ширина мультифрактального спектра MF-DFA Δh2 = h(-2) - h(+2)
    по win_bars 5m лог-доходностям (требуется win_bars + 1 закрытых цен, 0% look-ahead, 0% scipy).
    Узкий спектр => гладкий органический тренд; экстремальный хвост (>0.60) => рывковый памп с перемежаемостью.
    """
    if closes_5m_window is None:
        return np.nan
    arr = np.asarray(closes_5m_window, dtype=np.float64)
    w = int(win_bars)
    if w < 32 or len(arr) < w + 1:
        return np.nan
    c_sl = arr[-(w + 1):]
    if np.any(c_sl <= 0.0) or not np.all(np.isfinite(c_sl)):
        return np.nan
    r = np.diff(np.log(c_sl))
    r_std = float(np.std(r))
    if not np.isfinite(r_std) or r_std <= 1e-12:
        return np.nan

    y = np.cumsum((r - float(np.mean(r))) / r_std)
    scales = _resolve_mfdfa_scales(w)
    valid_scales = [int(s) for s in scales if int(s) >= (int(poly_order) + 3) and int(s) <= w // 3]
    if len(valid_scales) < 4:
        return np.nan

    fq_m2 = np.empty(len(valid_scales), dtype=np.float64)
    fq_p2 = np.empty(len(valid_scales), dtype=np.float64)
    log_s = np.log(np.asarray(valid_scales, dtype=np.float64))

    for idx_s, s in enumerate(valid_scales):
        n_seg = w // s
        segs = np.vstack([y[: n_seg * s].reshape(n_seg, s), y[w - n_seg * s :].reshape(n_seg, s)])
        q_mat = _get_mfdfa_poly_qr(s, poly_order=poly_order)
        resid = segs - (segs @ q_mat) @ q_mat.T
        f2 = np.mean(resid * resid, axis=1)
        f2_med = float(np.median(f2))
        floor_v = max(1e-10, 0.01 * f2_med) if f2_med > 1e-12 else 1e-10
        f2_safe = np.maximum(f2, floor_v)
        fq_m2[idx_s] = float(np.mean(1.0 / f2_safe)) ** (-0.5)
        fq_p2[idx_s] = float(np.mean(f2_safe)) ** 0.5

    ls_c = log_s - float(np.mean(log_s))
    ls_var = max(float(np.sum(ls_c * ls_c)), 1e-12)
    h_m2 = float(np.dot(np.log(np.maximum(fq_m2, 1e-15)), ls_c) / ls_var)
    h_p2 = float(np.dot(np.log(np.maximum(fq_p2, 1e-15)), ls_c) / ls_var)
    dh2 = h_m2 - h_p2
    return float(dh2) if np.isfinite(dh2) else np.nan


def is_mfdfa_veto(mf_dh2, cfg=None, mode_override=None, thr_override=None):
    """Возвращает True только в режиме B_MFDFA_MODE='veto' при mf_dh2 > thr (fail-open при NaN/None)."""
    cfg = cfg or DEFAULT_STRATEGY_CONFIG
    mode = str(mode_override if mode_override is not None else cfg.get("B_MFDFA_MODE", "off")).lower()
    if mode != "veto" or mf_dh2 is None:
        return False
    try:
        v = float(mf_dh2)
    except (TypeError, ValueError):
        return False
    if not np.isfinite(v):
        return False
    thr = float(thr_override if thr_override is not None else cfg.get("B_MFDFA_THR", 0.60))
    return bool(v > thr)


def calc_mfdfa_dh2_scale(
    mf_dh2,
    cfg=None,
    mode_override=None,
    thr_override=None,
    scale_override=None,
):
    """
    Возвращает множитель сайзинга Engine B по ширине мультифрактального спектра MF-DFA Δh2
    (fail-open = 1.0 при NaN/None). По умолчанию (4_DH2_60_D50): mf_dh2 > 0.60 -> x0.50.
    """
    cfg = cfg or DEFAULT_STRATEGY_CONFIG
    mode = str(mode_override if mode_override is not None else cfg.get("B_MFDFA_MODE", "off")).lower()
    if mode in ("off", "none", "false", "0") or mf_dh2 is None:
        return 1.0
    try:
        v = float(mf_dh2)
    except (TypeError, ValueError):
        return 1.0
    if not np.isfinite(v):
        return 1.0
    thr = float(thr_override if thr_override is not None else cfg.get("B_MFDFA_THR", 0.60))
    if mode == "veto":
        return 0.0 if v > thr else 1.0
    if mode == "step":
        sc = float(scale_override if scale_override is not None else cfg.get("B_MFDFA_SCALE", 0.50))
        return max(0.0, min(1.0, sc)) if v > thr else 1.0
    if mode == "ramp":
        lo_x = float(cfg.get("B_MFDFA_RAMP_LO", 0.50))
        hi_x = float(cfg.get("B_MFDFA_RAMP_HI", 0.75))
        s_min = float(scale_override if scale_override is not None else cfg.get("B_MFDFA_RAMP_MIN", 0.40))
        if v <= lo_x:
            return 1.0
        frac = float(np.clip((v - lo_x) / max(hi_x - lo_x, 1e-9), 0.0, 1.0))
        return max(0.0, min(1.0, float(1.0 - frac * (1.0 - s_min))))
    return 1.0


_ZBNS_MU1_INV2 = math.pi / 2.0
_ZBNS_MU43 = (2.0 ** (2.0 / 3.0)) * math.gamma(7.0 / 6.0) / math.gamma(0.5)
_ZBNS_MU43_INV3 = 1.0 / (_ZBNS_MU43 ** 3)
_ZBNS_THETA = (math.pi / 2.0) ** 2 + math.pi - 5.0


def compute_jump_z_bns_5m(closes_5m_window, win_bars=144):
    """
    Безразмерная причинная BNS/Huang-Tauchen ratio Jump Z-статистика по win_bars 5m лог-доходностям
    (требуется win_bars + 1 закрытых 5m цен, 0% look-ahead, 0% scipy; асимптотически N(0,1) при диффузии).
    Высокий Z_BNS (>3.00) выявляет скачкообразный (jump-dominated) памп вместо гладкого диффузионного накопления.
    """
    if closes_5m_window is None:
        return np.nan
    arr = np.asarray(closes_5m_window, dtype=np.float64)
    w = int(win_bars)
    if w < 24 or len(arr) < w + 1:
        return np.nan
    c_sl = arr[-(w + 1):]
    if np.any(c_sl <= 0.0) or not np.all(np.isfinite(c_sl)):
        return np.nan
    r = np.diff(np.log(c_sl))
    n = len(r)
    if n < 24 or not np.all(np.isfinite(r)):
        return np.nan
    rv = float(np.sum(r * r))
    if rv <= 1e-14:
        return np.nan
    ar = np.abs(r)
    bv = _ZBNS_MU1_INV2 * (n / float(n - 1)) * float(np.sum(ar[1:] * ar[:-1]))
    ar43 = ar ** (4.0 / 3.0)
    tq = float(n) * _ZBNS_MU43_INV3 * (n / float(n - 2)) * float(np.sum(ar43[2:] * ar43[1:-1] * ar43[:-2]))
    ratio_tq = max(1.0, tq / max(bv * bv, 1e-24))
    z_bns = float((1.0 - bv / rv) / max(math.sqrt(_ZBNS_THETA * ratio_tq / float(n)), 1e-12))
    return float(np.clip(z_bns, -10.0, 20.0)) if np.isfinite(z_bns) else np.nan


def is_zbns_veto(jump_zbns, cfg=None, mode_override=None, thr_override=None):
    """Возвращает True только в режиме B_ZBNS_MODE='veto' при jump_zbns > thr (fail-open при NaN/None)."""
    cfg = cfg or DEFAULT_STRATEGY_CONFIG
    mode = str(mode_override if mode_override is not None else cfg.get("B_ZBNS_MODE", "off")).lower()
    if mode != "veto" or jump_zbns is None:
        return False
    try:
        v = float(jump_zbns)
    except (TypeError, ValueError):
        return False
    if not np.isfinite(v):
        return False
    thr = float(thr_override if thr_override is not None else cfg.get("B_ZBNS_THR", 3.00))
    return bool(v > thr)


def calc_zbns_scale(
    jump_zbns,
    cfg=None,
    mode_override=None,
    thr_override=None,
    scale_override=None,
):
    """
    Возвращает множитель сайзинга Engine B по Jump Z_BNS (fail-open = 1.0 при NaN/None).
    По умолчанию (2_ZBNS144_30_VETO): mode='veto' (0.0 при z > 3.00, иначе 1.0).
    """
    cfg = cfg or DEFAULT_STRATEGY_CONFIG
    mode = str(mode_override if mode_override is not None else cfg.get("B_ZBNS_MODE", "off")).lower()
    if mode in ("off", "none", "false", "0") or jump_zbns is None:
        return 1.0
    try:
        v = float(jump_zbns)
    except (TypeError, ValueError):
        return 1.0
    if not np.isfinite(v):
        return 1.0
    thr = float(thr_override if thr_override is not None else cfg.get("B_ZBNS_THR", 3.00))
    if mode == "veto":
        return 0.0 if v > thr else 1.0
    if mode == "step":
        sc = float(scale_override if scale_override is not None else cfg.get("B_ZBNS_SCALE", 0.50))
        return max(0.0, min(1.0, sc)) if v > thr else 1.0
    if mode == "ramp":
        lo_x = float(cfg.get("B_ZBNS_RAMP_LO", 2.40))
        hi_x = float(cfg.get("B_ZBNS_RAMP_HI", 3.60))
        s_min = float(scale_override if scale_override is not None else cfg.get("B_ZBNS_RAMP_MIN", 0.40))
        if v <= lo_x:
            return 1.0
        frac = float(np.clip((v - lo_x) / max(hi_x - lo_x, 1e-9), 0.0, 1.0))
        return max(0.0, min(1.0, float(1.0 - frac * (1.0 - s_min))))
    return 1.0


def calc_engine_b_volcap_details(
    base_alloc_pct, natr1h_pct, cfg=None, btc_bull_regime=True,
    risk_cap_override=None, bear_scale_override=None,
    vol_regime_6h=None, conv_mode_override=None,
    ret6h_atr=None, tb_share_6h=None, funding_rate_pct=None,
    alt_breadth_ema50=None, alt_breadth_mode_override=None,
    alt_breadth_thr_override=None, alt_breadth_scale_override=None,
    bocpd_cp_prob=None, bocpd_mode_override=None,
    bocpd_thr_override=None, bocpd_scale_override=None,
    vol_time_ent=None, vol_ent_mode_override=None,
    vol_ent_thr_override=None, vol_ent_hi_scale_override=None,
    vol_ent_lo_scale_override=None, vol_ent_cap_override=None,
    mf_dh2=None, mfdfa_mode_override=None,
    mfdfa_thr_override=None, mfdfa_scale_override=None,
    jump_zbns=None, zbns_mode_override=None,
    zbns_thr_override=None, zbns_scale_override=None,
):
    """
    Полный расчет адаптивного VolCap-сайзинга Engine B с возвратом прозрачной диагностики
    (итоговая доля, эффективный risk_cap%, potential_score, bear_scale, alt_breadth_scale).
    """
    cfg = cfg or DEFAULT_STRATEGY_CONFIG
    w_cap = max(0.0, min(1.0, float(base_alloc_pct)))
    if risk_cap_override is not None:
        risk_cap = float(risk_cap_override)
    else:
        rc_raw = cfg.get("B_RISK_CAP_PCT", 0.0)
        risk_cap = float(rc_raw) if rc_raw is not None else 0.0

    pot_score = None
    if risk_cap > 0.0:
        conv_mode = str(conv_mode_override if conv_mode_override is not None else cfg.get("B_CONVICTION_VOLCAP_MODE", "off")).lower()
        if conv_mode == "potential":
            pot_score = calc_engine_b_potential_score(
                ret6h_atr=ret6h_atr, vol_regime_6h=vol_regime_6h,
                tb_share_6h=tb_share_6h, natr1h_pct=natr1h_pct,
                funding_rate_pct=funding_rate_pct,
            )
            pot_lo = float(cfg.get("B_POT_MIN_RISK_PCT", 2.0))
            pot_hi = float(cfg.get("B_POT_MAX_RISK_PCT", 3.4))
            frac = float(np.clip((pot_score - 0.30) / 0.55, 0.0, 1.0))
            risk_cap = pot_lo + frac * max(0.0, pot_hi - pot_lo)
        elif vol_regime_6h is not None and np.isfinite(vol_regime_6h) and float(vol_regime_6h) > 0.0:
            vr = float(vol_regime_6h)
            min_rc = float(cfg.get("B_CONV_MIN_RISK_PCT", 2.5))
            max_rc = float(cfg.get("B_CONV_MAX_RISK_PCT", 4.8))
            if conv_mode == "step":
                low_vr = float(cfg.get("B_CONV_LOW_VR", 5.5))
                high_vr = float(cfg.get("B_CONV_HIGH_VR", 8.5))
                low_m = float(cfg.get("B_CONV_LOW_MULT", 0.70))
                high_m = float(cfg.get("B_CONV_HIGH_MULT", 1.15))
                mult = low_m if vr < low_vr else (high_m if vr >= high_vr else 1.00)
                risk_cap = float(np.clip(risk_cap * mult, min_rc, max_rc))
            elif conv_mode == "sqrt":
                risk_cap = float(np.clip(risk_cap * np.sqrt(max(vr, 1.0) / 6.5), min_rc, max_rc))

    if risk_cap > 0.0 and natr1h_pct is not None and np.isfinite(natr1h_pct) and float(natr1h_pct) > 0.0:
        sl_mult = max(0.5, float(cfg.get("B_SL_ATR_1H_MULT", DEFAULT_STRATEGY_CONFIG["B_SL_ATR_1H_MULT"])))
        sl_pct = max(sl_mult * float(natr1h_pct), 1.0)
        w_eff = min(w_cap, risk_cap / sl_pct)
    else:
        w_eff = w_cap

    bear_scale = 1.0
    if not btc_bull_regime:
        bear_scale = max(0.0, float(bear_scale_override) if bear_scale_override is not None else float(cfg.get("B_BTC_BEAR_SCALE", 1.00)))
        w_eff *= bear_scale

    ab_scale = calc_alt_breadth_scale(
        alt_breadth_ema50, cfg=cfg,
        mode_override=alt_breadth_mode_override,
        thr_override=alt_breadth_thr_override,
        scale_override=alt_breadth_scale_override,
    )
    w_eff *= ab_scale

    bocpd_scale = calc_bocpd_scale(
        bocpd_cp_prob, cfg=cfg,
        mode_override=bocpd_mode_override,
        thr_override=bocpd_thr_override,
        scale_override=bocpd_scale_override,
    )
    w_eff *= bocpd_scale

    ve_mode = str(vol_ent_mode_override if vol_ent_mode_override is not None else cfg.get("B_VOL_ENT_MODE", "off")).lower()
    ve_scale = calc_vol_time_ent_scale(
        vol_time_ent, cfg=cfg,
        mode_override=ve_mode,
        thr_override=vol_ent_thr_override,
        hi_scale_override=vol_ent_hi_scale_override,
        lo_scale_override=vol_ent_lo_scale_override,
    )
    w_eff *= ve_scale
    if ve_mode not in ("off", "none", "false", "0"):
        ve_cap = float(vol_ent_cap_override if vol_ent_cap_override is not None else cfg.get("B_VOL_ENT_CAP", 0.95))
        final_cap = max(0.0, min(1.0, ve_cap))
    else:
        final_cap = w_cap

    w_pre_mf = max(0.0, min(final_cap, float(w_eff)))
    mf_scale = calc_mfdfa_dh2_scale(
        mf_dh2, cfg=cfg,
        mode_override=mfdfa_mode_override,
        thr_override=mfdfa_thr_override,
        scale_override=mfdfa_scale_override,
    )
    zbns_scale = calc_zbns_scale(
        jump_zbns, cfg=cfg,
        mode_override=zbns_mode_override,
        thr_override=zbns_thr_override,
        scale_override=zbns_scale_override,
    )
    return {
        "alloc_pct": max(0.0, min(final_cap, float(w_pre_mf * mf_scale * zbns_scale))),
        "risk_cap_eff": float(risk_cap),
        "potential_score": pot_score,
        "bear_scale": float(bear_scale),
        "alt_breadth_scale": float(ab_scale),
        "bocpd_scale": float(bocpd_scale),
        "vol_ent_scale": float(ve_scale),
        "mfdfa_scale": float(mf_scale),
        "zbns_scale": float(zbns_scale),
    }


def calc_engine_b_volcap_alloc(
    base_alloc_pct, natr1h_pct, cfg=None, btc_bull_regime=True,
    risk_cap_override=None, bear_scale_override=None,
    vol_regime_6h=None, conv_mode_override=None,
    ret6h_atr=None, tb_share_6h=None, funding_rate_pct=None,
    alt_breadth_ema50=None, alt_breadth_mode_override=None,
    alt_breadth_thr_override=None, alt_breadth_scale_override=None,
    bocpd_cp_prob=None, bocpd_mode_override=None,
    bocpd_thr_override=None, bocpd_scale_override=None,
    vol_time_ent=None, vol_ent_mode_override=None,
    vol_ent_thr_override=None, vol_ent_hi_scale_override=None,
    vol_ent_lo_scale_override=None, vol_ent_cap_override=None,
    mf_dh2=None, mfdfa_mode_override=None,
    mfdfa_thr_override=None, mfdfa_scale_override=None,
    jump_zbns=None, zbns_mode_override=None,
    zbns_thr_override=None, zbns_scale_override=None,
):
    """Единая формула адаптивного VolCap-сайзинга Engine B (возвращает долю пула [0.0..1.0])."""
    return calc_engine_b_volcap_details(
        base_alloc_pct=base_alloc_pct,
        natr1h_pct=natr1h_pct,
        cfg=cfg,
        btc_bull_regime=btc_bull_regime,
        risk_cap_override=risk_cap_override,
        bear_scale_override=bear_scale_override,
        vol_regime_6h=vol_regime_6h,
        conv_mode_override=conv_mode_override,
        ret6h_atr=ret6h_atr,
        tb_share_6h=tb_share_6h,
        funding_rate_pct=funding_rate_pct,
        alt_breadth_ema50=alt_breadth_ema50,
        alt_breadth_mode_override=alt_breadth_mode_override,
        alt_breadth_thr_override=alt_breadth_thr_override,
        alt_breadth_scale_override=alt_breadth_scale_override,
        bocpd_cp_prob=bocpd_cp_prob,
        bocpd_mode_override=bocpd_mode_override,
        bocpd_thr_override=bocpd_thr_override,
        bocpd_scale_override=bocpd_scale_override,
        vol_time_ent=vol_time_ent,
        vol_ent_mode_override=vol_ent_mode_override,
        vol_ent_thr_override=vol_ent_thr_override,
        vol_ent_hi_scale_override=vol_ent_hi_scale_override,
        vol_ent_lo_scale_override=vol_ent_lo_scale_override,
        vol_ent_cap_override=vol_ent_cap_override,
        mf_dh2=mf_dh2,
        mfdfa_mode_override=mfdfa_mode_override,
        mfdfa_thr_override=mfdfa_thr_override,
        mfdfa_scale_override=mfdfa_scale_override,
        jump_zbns=jump_zbns,
        zbns_mode_override=zbns_mode_override,
        zbns_thr_override=zbns_thr_override,
        zbns_scale_override=zbns_scale_override,
    )["alloc_pct"]


def compute_balance_trading_plan(
    free_usdt, free_btc_usdt, open_usdt_val=0.0, open_btc_val=0.0,
    locked_usdt=0.0, locked_btc_usdt=0.0, running_pairs=None,
    active_trade_meta=None, cfg=None, default_slot_usdt=10.0
):
    """
    Вычисляет режим торговли (USDT_ONLY / BTC_ONLY / DUAL_QUOTE / EXIT_ONLY),
    количество слотов и доли аллокации раздельно для пулов USDT и BTC.
    """
    cfg = cfg or DEFAULT_STRATEGY_CONFIG
    running_pairs = list(running_pairs or [])
    active_trade_meta = active_trade_meta or {}
    min_ord_usdt = float(cfg.get("MIN_ORDER_USDT", 6.0))
    cfg_slot_usdt = cfg.get("MIN_SLOT_USDT", None)
    s_min_usdt = float(cfg_slot_usdt) if (cfg_slot_usdt is not None and float(cfg_slot_usdt) > 0.0) else float(default_slot_usdt)
    s_min_usdt = max(s_min_usdt, min_ord_usdt)
    auto_mode = bool(cfg.get("AUTO_BALANCE_MODE", True))
    allow_btc_quote = bool(cfg.get("ALLOW_BTC_QUOTE_TRADING", True)) if auto_mode else (not bool(cfg.get("USDT_ONLY", True)))
    max_slots_cap = max(1, int(cfg.get("MAX_SLOTS", 5)))
    max_a_cap = max(1, min(max_slots_cap, int(cfg.get("MAX_A_SLOTS", 2))))
    max_b_cap = max(1, min(max_slots_cap, int(cfg.get("MAX_B_SLOTS", 2))))
    base_a_alloc = float(cfg.get("A_ALLOC_PCT", 0.25))
    base_b_alloc = float(cfg.get("B_ALLOC_PCT", 0.80))
    min_alloc_eq_pct = float(cfg.get("MIN_ALLOC_EQUITY_PCT", 0.05))
    dyn_sizing = bool(cfg.get("DYNAMIC_EQUITY_SIZING", True))

    open_counts = {
        "USDT": {"total": 0, "A": 0, "B": 0},
        "BTC": {"total": 0, "A": 0, "B": 0},
    }
    for rp in running_pairs:
        _, q = split_symbol(rp)
        if q not in open_counts:
            continue
        eng = str(active_trade_meta.get(str(rp).upper(), {}).get("engine", "A")).upper()
        eng = "B" if eng == "B" else "A"
        open_counts[q]["total"] += 1
        open_counts[q][eng] += 1

    def _build_pool(quote, free_val, open_val, locked_val, enabled):
        free_v = max(0.0, float(free_val))
        open_v = max(0.0, float(open_val) + float(locked_val))
        eq_v = free_v + open_v
        oc = open_counts[quote]
        if not enabled:
            return {
                "quote": quote, "enabled": False, "active": False, "profile": "DISABLED",
                "free_usdt": round(free_v, 4), "open_usdt": round(open_v, 4), "equity_usdt": round(eq_v, 4),
                "min_cash_usdt": round(s_min_usdt, 4), "has_cash": False,
                "max_slots": 0, "max_a_slots": 0, "max_b_slots": 0,
                "a_alloc_pct": 0.0, "b_alloc_pct": 0.0,
                "open_slots": oc["total"], "open_a_slots": oc["A"], "open_b_slots": oc["B"],
                "free_slots": 0, "free_a_slots": 0, "free_b_slots": 0,
            }

        if auto_mode:
            n_avail = int(eq_v // s_min_usdt) if eq_v >= s_min_usdt else 0
            if n_avail <= 0:
                return {
                    "quote": quote, "enabled": True, "active": False, "profile": "OFF",
                    "free_usdt": round(free_v, 4), "open_usdt": round(open_v, 4), "equity_usdt": round(eq_v, 4),
                    "min_cash_usdt": round(s_min_usdt, 4), "has_cash": False,
                    "max_slots": 0, "max_a_slots": 0, "max_b_slots": 0,
                    "a_alloc_pct": 0.0, "b_alloc_pct": 0.0,
                    "open_slots": oc["total"], "open_a_slots": oc["A"], "open_b_slots": oc["B"],
                    "free_slots": 0, "free_a_slots": 0, "free_b_slots": 0,
                }
            ms = min(max_slots_cap, n_avail)
            ma = min(max_a_cap, ms)
            mb = min(max_b_cap, ms)
            wa = min(1.0, max(base_a_alloc, 1.0 / float(ms)))
            wb = min(1.0, max(base_b_alloc, 1.0 / float(mb)))
            if ms == 1:
                prof = "MICRO_1"
            elif ms == 2:
                prof = "SMALL_2"
            elif ms < max_slots_cap:
                prof = f"MID_{ms}"
            else:
                prof = f"FULL_{ms}"
            s_min_exec = max(min_ord_usdt, s_min_usdt * 0.95)
            min_cash = max(s_min_exec, eq_v * min_alloc_eq_pct) if dyn_sizing else s_min_exec
        else:
            ms, ma, mb = max_slots_cap, max_a_cap, max_b_cap
            wa, wb = base_a_alloc, base_b_alloc
            prof = f"STATIC_{ms}"
            min_cash = max(min_ord_usdt, eq_v * min_alloc_eq_pct) if (dyn_sizing and eq_v > 0.0) else float(default_slot_usdt)

        free_slots = max(0, ms - oc["total"])
        free_a = max(0, min(free_slots, ma - oc["A"]))
        free_b = max(0, min(free_slots, mb - oc["B"]))
        has_cash = free_v >= min_cash
        active = bool(ms > 0 and (eq_v >= s_min_usdt if auto_mode else True))
        return {
            "quote": quote, "enabled": True, "active": active, "profile": prof,
            "free_usdt": round(free_v, 4), "open_usdt": round(open_v, 4), "equity_usdt": round(eq_v, 4),
            "min_cash_usdt": round(min_cash, 4), "has_cash": has_cash,
            "max_slots": ms, "max_a_slots": ma, "max_b_slots": mb,
            "a_alloc_pct": round(wa, 4), "b_alloc_pct": round(wb, 4),
            "open_slots": oc["total"], "open_a_slots": oc["A"], "open_b_slots": oc["B"],
            "free_slots": free_slots, "free_a_slots": free_a, "free_b_slots": free_b,
        }

    p_usdt = _build_pool("USDT", free_usdt, open_usdt_val, locked_usdt, enabled=True)
    p_btc = _build_pool("BTC", free_btc_usdt, open_btc_val, locked_btc_usdt, enabled=allow_btc_quote)
    active_quotes = []
    if p_usdt["active"]:
        active_quotes.append("USDT")
    if p_btc["active"]:
        active_quotes.append("BTC")
    if active_quotes == ["USDT", "BTC"]:
        mode = "DUAL_QUOTE"
    elif active_quotes == ["USDT"]:
        mode = "USDT_ONLY"
    elif active_quotes == ["BTC"]:
        mode = "BTC_ONLY"
    else:
        mode = "EXIT_ONLY"

    total_equity = (p_usdt["equity_usdt"] if p_usdt["enabled"] else 0.0) + (p_btc["equity_usdt"] if p_btc["enabled"] else 0.0)
    return {
        "auto_mode": auto_mode,
        "mode": mode,
        "s_min_usdt": round(s_min_usdt, 4),
        "active_quotes": active_quotes,
        "total_equity_usdt": round(total_equity, 4),
        "total_max_slots": p_usdt["max_slots"] + p_btc["max_slots"],
        "total_open_slots": p_usdt["open_slots"] + p_btc["open_slots"],
        "total_free_slots": p_usdt["free_slots"] + p_btc["free_slots"],
        "pools": {"USDT": p_usdt, "BTC": p_btc},
    }
