#!/usr/bin/env python3
"""
Bot Sinyal Emas v4 (per sesi + lot tetap + 3 target) -> Telegram
Logika sama dengan script TradingView "Sinyal FX v4":
  0. MAKSIMAL 1 sinyal per sesi: Sydney, Asia, Eropa, US (0 sampai 4 sinyal sehari)
  1. Tunggu >= 2 dari 4 SAKSI setuju dalam 8 candle (timeframe 15 menit):
       EMA 9 x EMA 21 | pantul di support / tolak di resistance |
       tembus puncak/lembah terakhir | RSI menyeberangi 50
  2. Saring: arah tren (1 jam + EMA 200 + struktur), ruang ke level S/R
     berikutnya, tidak mengejar harga, volatilitas wajar,
     jeda setelah 3x kalah beruntun
  3. SL di balik swing. 3 target untuk 3 posisi 0.01 lot:
       TP1 = 1x risiko, TP3 = sebelum level S/R berikutnya, TP2 = di tengahnya.
       TP1 kena -> SL posisi sisanya pindah ke entry; TP2 kena -> SL posisi ke-3 pindah ke TP1.
  4. Lot tetap: tiap sinyal menampilkan rugi/untung untuk 1, 2 dan 3 posisi.
  5. Batas rugi: sinyal dilewati jika 1 posisi saja rugi > MAX_LOSS_USD saat kena SL;
     jumlah posisi yang disarankan dikurangi supaya total rugi tidak melewati batas.
Bot memutar ulang seluruh riwayat setiap kali jalan (sama seperti TradingView),
lalu hanya mengirim kejadian dari candle yang belum pernah dilaporkan.
Bot ini TIDAK membuka posisi di broker. Hanya mengirim sinyal ke Telegram.
Bot tidak menerima perintah; pesan hanya dikirim saat ada sinyal atau posisi ditutup.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import html
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests


def env(name, default):
    v = os.getenv(name)
    return default if v is None or v.strip() == "" else v.strip()


C = {
    "SYMBOL": env("SYMBOL", "XAU/USD"),
    "YAHOO_SYMBOL": env("YAHOO_SYMBOL", "GC=F"),
    "TIMEFRAME": env("TIMEFRAME", "15m"),
    "HTF_TF": env("HTF_TF", "1h"),                # timeframe besar untuk arah tren: "1h" atau "4h"
    "BALANCE": float(env("BALANCE", "100")),
    "LOT_MODE": env("LOT_MODE", "fixed"),         # "fixed" = lot tetap, "risk" = lot dari persen risiko
    "FIXED_LOT": float(env("FIXED_LOT", "0.01")),  # lot per posisi
    "MAX_LOSS_USD": float(env("MAX_LOSS_USD", "10")),  # batas rugi per sinyal (0 = mati)
    "USE_3TP": env("USE_3TP", "1") == "1",         # 3 target (TP1/TP2/TP3) untuk 3 posisi
    "TP1_R": float(env("TP1_R", "1")),             # TP1 = berapa x risiko
    "MAX_TP": float(env("MAX_TP", "10")),          # TP3 maksimal dari entry (gerakan harga $, 0 = mati); TP1 maks separuhnya
    "RISK_PCT": float(env("RISK_PCT", "1")),
    "CONTRACT_SIZE": float(env("CONTRACT_SIZE", "100")),
    # arah tren
    "EMA_TREND": int(env("EMA_TREND", "200")),
    "HTF_FAST": int(env("HTF_FAST", "50")),
    "HTF_SLOW": int(env("HTF_SLOW", "200")),
    # support & resistance
    "PIV_L": int(env("PIV_L", "10")),
    "PIV_R": int(env("PIV_R", "3")),
    "MAX_LV": int(env("MAX_LV", "8")),
    "ZONE": float(env("ZONE_ATR", "0.3")),
    "MERGE": float(env("MERGE_ATR", "0.6")),
    # konfluensi
    "NEED_N": int(env("NEED_N", "2")),
    "WIN": int(env("WIN_BARS", "8")),
    # penyaringan
    "MIN_RR": float(env("MIN_RR", "1.3")),
    "MAX_SL_ATR": float(env("MAX_SL_ATR", "3")),
    "CHASE_ATR": float(env("CHASE_ATR", "1.5")),
    "LOSS_TRIG": int(env("LOSS_TRIG", "3")),
    "COOL_BARS": int(env("COOL_BARS", "12")),
    # keluar
    "SL_BUF": float(env("SL_BUF_ATR", "0.3")),
    "MAX_RR": float(env("MAX_RR", "3")),
    "USE_TRAIL": env("USE_TRAIL", "1") == "1",
    "TRAIL_TRIG": float(env("TRAIL_TRIG", "1")),
    "TRAIL_DROP": float(env("TRAIL_DROP", "0.5")),
    "MAX_HOLD": int(env("MAX_HOLD", "0")),
}

TF_DELTA = {"15m": pd.Timedelta(minutes=15), "1h": pd.Timedelta(hours=1)}
HTF_DELTA = {"1h": pd.Timedelta(hours=1), "4h": pd.Timedelta(hours=4)}

# Sesi (jam UTC, tidak tumpang-tindih). Desember: WIB = UTC+7.
#   Sydney 21-24 UTC = 04:00-07:00 WIB   | Asia 00-07 UTC = 07:00-14:00 WIB
#   Eropa  07-12 UTC = 14:00-19:00 WIB   | US   12-21 UTC = 19:00-04:00 WIB
SESSIONS = [("Sydney", 21, 24, "04:00-07:00 WIB"), ("Asia", 0, 7, "07:00-14:00 WIB"),
            ("Eropa", 7, 12, "14:00-19:00 WIB"), ("US", 12, 21, "19:00-04:00 WIB")]


def session_of(t):
    for name, a, b, label in SESSIONS:
        if a <= t.hour < b:
            return name, label, f"{t.strftime('%Y-%m-%d')}-{name}"
    return None, None, None
STATE_FILE = Path(__file__).with_name("state.json")
WIB = dt.timezone(dt.timedelta(hours=7))


# --------------------------------------------------------------------------
# Data harga
# --------------------------------------------------------------------------

def fetch_twelvedata(symbol, interval, n, key):
    r = requests.get("https://api.twelvedata.com/time_series", timeout=30, params={
        "symbol": symbol, "interval": interval, "outputsize": n,
        "apikey": key, "timezone": "UTC", "order": "ASC"})
    j = r.json()
    if j.get("status") == "error" or "values" not in j:
        raise RuntimeError(f"Twelve Data error: {j.get('message', j)}")
    df = pd.DataFrame(j["values"])
    df.index = pd.to_datetime(df["datetime"], utc=True)
    return df[["open", "high", "low", "close"]].astype(float).sort_index()


def fetch_yahoo(symbol, interval, rng):
    last_err = None
    for attempt, host in enumerate(("query1", "query2", "query1")):
        try:
            r = requests.get(f"https://{host}.finance.yahoo.com/v8/finance/chart/{symbol}", timeout=30,
                             params={"interval": interval, "range": rng}, headers={"User-Agent": "Mozilla/5.0"})
            res = r.json()["chart"]["result"][0]
            break
        except Exception as e:  # mis. 429 terlalu banyak permintaan -> tunggu lalu coba lagi
            last_err = f"{getattr(r, 'status_code', '?') if 'r' in locals() else '?'} {e}"
            time.sleep(3 * (attempt + 1))
    else:
        raise RuntimeError(f"Yahoo gagal: {last_err}")
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close")},
                      index=pd.to_datetime(res["timestamp"], unit="s", utc=True))
    return df.dropna().astype(float).sort_index()


def resample_4h(df):
    return df.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()


def load_data():
    tf = C["TIMEFRAME"]
    key = os.getenv("TWELVEDATA_API_KEY", "").strip()
    td_error = None
    if key:
        try:
            return _load_twelvedata(tf, key)
        except Exception as e:  # mis. emas tidak termasuk paket gratis -> pakai Yahoo
            td_error = str(e)[:120]
            print("Twelve Data gagal, beralih ke Yahoo:", td_error)
    ltf = fetch_yahoo(C["YAHOO_SYMBOL"], {"15m": "15m", "1h": "60m"}[tf], {"15m": "45d", "1h": "180d"}[tf])
    h60 = fetch_yahoo(C["YAHOO_SYMBOL"], "60m", "400d" if C["HTF_TF"] == "4h" else "120d")
    h60 = h60[h60.index == h60.index.floor("1h")]
    htf = resample_4h(h60) if C["HTF_TF"] == "4h" else h60
    src = f"{C['YAHOO_SYMBOL']} futures (Yahoo; bisa beda beberapa dolar dari broker)"
    if td_error:
        src += f" — Twelve Data ditolak: {td_error}"
    src = html.escape(src, quote=False)
    return ltf, htf, src


def _load_twelvedata(tf, key):
    if True:
        ltf = fetch_twelvedata(C["SYMBOL"], {"15m": "15min", "1h": "1h"}[tf], 3000, key)
        htf = fetch_twelvedata(C["SYMBOL"], C["HTF_TF"], 800, key)
        return ltf, htf, f"{C['SYMBOL']} spot (Twelve Data)"


# --------------------------------------------------------------------------
# Indikator (rumus sama dengan TradingView)
# --------------------------------------------------------------------------

def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rma(s, n):
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def true_range(df):
    pc = df["close"].shift()
    return pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)


def rsi(c, n=14):
    d = c.diff()
    up, dn = rma(d.clip(lower=0), n), rma(-d.clip(upper=0), n)
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def indicators(ltf, htf):
    df = ltf.copy()
    df["atr"] = rma(true_range(df), 14)
    df["atr_avg"] = df["atr"].rolling(100).mean()
    df["ema9"], df["ema21"] = ema(df.close, 9), ema(df.close, 21)
    df["emaT"] = ema(df.close, C["EMA_TREND"])
    df["rsi"] = rsi(df.close)
    h = htf.copy()
    h["f"], h["s"], h["c"] = ema(h.close, C["HTF_FAST"]), ema(h.close, C["HTF_SLOW"]), h.close
    h["avail"] = h.index + HTF_DELTA[C["HTF_TF"]]     # hanya candle timeframe besar yang sudah close
    m = pd.merge_asof(pd.DataFrame({"t": df.index}), h[["avail", "f", "s", "c"]].sort_values("avail"),
                      left_on="t", right_on="avail", direction="backward")
    df["htf_up"] = ((m["c"] > m["s"]) & (m["f"] > m["s"])).values
    df["htf_dn"] = ((m["c"] < m["s"]) & (m["f"] < m["s"])).values
    df["sess_key"] = [session_of(t)[2] for t in df.index]
    return df


# --------------------------------------------------------------------------
# Putar ulang riwayat: S/R, struktur, saksi, sinyal, posisi, jeda
# --------------------------------------------------------------------------

def replay(df):
    o, hi, lo, cl = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    atr, atr_avg = df.atr.to_numpy(), df.atr_avg.to_numpy()
    e9, e21, eT, rs = df.ema9.to_numpy(), df.ema21.to_numpy(), df.emaT.to_numpy(), df.rsi.to_numpy()
    htf_up, htf_dn, sess = df.htf_up.to_numpy(), df.htf_dn.to_numpy(), df.sess_key.to_numpy()
    L, R, W = C["PIV_L"], C["PIV_R"], C["WIN"]
    n = len(df)

    levels, touches = [], []
    lastPH = prevPH = lastPL = prevPL = None
    prev_lastPH = prev_lastPL = None
    ev = {k: None for k in ("uC", "uB", "uS", "uM", "dC", "dB", "dS", "dM")}
    last_sig = -10 ** 9
    last_sig_sess = None          # sesi terakhir yang sudah dapat sinyal (maks. 1 sinyal per sesi)
    loss_streak, cool_until = 0, 0
    pos = None
    events = []      # (bar_index, dict)
    snap = {}

    def recent(k, i):
        return ev[k] is not None and i - ev[k] < W

    for i in range(n):
        a = atr[i]
        # ---- 1) kelola posisi yang sedang berjalan (mulai candle setelah entry) ----
        if pos and i >= pos["fill_bar"] and C["USE_3TP"]:
            if i == pos["fill_bar"]:
                pos["entry"] = o[i]
            done = manage_3tp(pos, i, o[i], hi[i], lo[i], cl[i], events)
            if done:
                loss_streak = loss_streak + 1 if sum(pos["legs"]) < 0 else 0
                if C["LOSS_TRIG"] > 0 and loss_streak >= C["LOSS_TRIG"]:
                    cool_until = i + C["COOL_BARS"]
                    loss_streak = 0
                    events.append((i, {"type": "cool", "until": cool_until}))
                pos = None
        elif pos and i >= pos["fill_bar"]:
            if i == pos["fill_bar"]:
                pos["entry"] = o[i]
            long = pos["side"] == "BELI"
            stop = pos["sl"] if pos["tstop"] is None else (max(pos["sl"], pos["tstop"]) if long else min(pos["sl"], pos["tstop"]))
            exit_px, why = None, None
            if long and lo[i] <= stop:
                exit_px, why = min(o[i], stop), ("TRAILING" if pos["tstop"] is not None and pos["tstop"] > pos["sl"] else "SL")
            elif (not long) and hi[i] >= stop:
                exit_px, why = max(o[i], stop), ("TRAILING" if pos["tstop"] is not None and pos["tstop"] < pos["sl"] else "SL")
            elif long and hi[i] >= pos["tp"]:
                exit_px, why = max(o[i], pos["tp"]), "TP"
            elif (not long) and lo[i] <= pos["tp"]:
                exit_px, why = min(o[i], pos["tp"]), "TP"
            elif C["MAX_HOLD"] > 0 and i - pos["sig_bar"] >= C["MAX_HOLD"]:
                exit_px, why = cl[i], "WAKTU"
            if exit_px is None and C["USE_TRAIL"]:
                pos["peak"] = max(pos["peak"], hi[i]) if long else min(pos["peak"], lo[i])
                active = pos["peak"] >= pos["trail_px"] if long else pos["peak"] <= pos["trail_px"]
                if active:
                    pos["tstop"] = pos["peak"] - pos["offset"] if long else pos["peak"] + pos["offset"]
            if exit_px is not None:
                pnl = (exit_px - pos["entry"]) if long else (pos["entry"] - exit_px)
                r_mult = pnl / pos["risk"] if pos["risk"] > 0 else 0
                events.append((i, {"type": "exit", "why": why, "pos": dict(pos), "exit": exit_px, "r": r_mult}))
                loss_streak = loss_streak + 1 if pnl < 0 else 0
                if C["LOSS_TRIG"] > 0 and loss_streak >= C["LOSS_TRIG"]:
                    cool_until = i + C["COOL_BARS"]
                    loss_streak = 0
                    events.append((i, {"type": "cool", "until": cool_until}))
                pos = None

        # ---- 2) pivot -> struktur & level S/R ----
        prev_lastPH, prev_lastPL = lastPH, lastPL
        j = i - R
        if j - L >= 0 and not np.isnan(a):
            if hi[j] > hi[j - L:j].max() and hi[j] >= hi[j + 1:i + 1].max():
                prevPH, lastPH = lastPH, hi[j]
                add_level(levels, touches, hi[j], a * C["MERGE"])
            if lo[j] < lo[j - L:j].min() and lo[j] <= lo[j + 1:i + 1].min():
                prevPL, lastPL = lastPL, lo[j]
                add_level(levels, touches, lo[j], a * C["MERGE"])
        struct_up = None not in (lastPH, prevPH, lastPL, prevPL) and lastPH > prevPH and lastPL > prevPL
        struct_dn = None not in (lastPH, prevPH, lastPL, prevPL) and lastPH < prevPH and lastPL < prevPL
        trend_up = bool(htf_up[i] and cl[i] > eT[i] and not struct_dn)
        trend_dn = bool(htf_dn[i] and cl[i] < eT[i] and not struct_up)
        sup = max((v for v in levels if v < cl[i]), default=None)
        res = min((v for v in levels if v > cl[i]), default=None)

        if i == 0 or np.isnan(a):
            continue
        zw = a * C["ZONE"]
        rng = hi[i] - lo[i]
        body_lo, body_hi = min(o[i], cl[i]), max(o[i], cl[i])
        # ---- 3) saksi ----
        if e9[i] > e21[i] and e9[i - 1] <= e21[i - 1]:
            ev["uC"] = i
        if e9[i] < e21[i] and e9[i - 1] >= e21[i - 1]:
            ev["dC"] = i
        if sup is not None and lo[i] <= sup + zw and cl[i] > o[i] and (body_lo - lo[i]) >= 0.3 * rng:
            ev["uB"] = i
        if res is not None and hi[i] >= res - zw and cl[i] < o[i] and (hi[i] - body_hi) >= 0.3 * rng:
            ev["dB"] = i
        if lastPH is not None and prev_lastPH is not None and cl[i] > lastPH and cl[i - 1] <= prev_lastPH:
            ev["uS"] = i
        if lastPL is not None and prev_lastPL is not None and cl[i] < lastPL and cl[i - 1] >= prev_lastPL:
            ev["dS"] = i
        if rs[i] > 50 and rs[i - 1] <= 50:
            ev["uM"] = i
        if rs[i] < 50 and rs[i - 1] >= 50:
            ev["dM"] = i
        votes_up = [nm for k, nm in (("uC", "EMA"), ("uB", "Pantul-S"), ("uS", "Tembus-Puncak"), ("uM", "RSI")) if recent(k, i)]
        votes_dn = [nm for k, nm in (("dC", "EMA"), ("dB", "Tolak-R"), ("dS", "Tembus-Lembah"), ("dM", "RSI")) if recent(k, i)]

        # ---- 4) penyaringan & sinyal ----
        lo_w, hi_w = lo[max(0, i - W + 1):i + 1].min(), hi[max(0, i - W + 1):i + 1].max()
        sl_b = min(lo_w - C["SL_BUF"] * a, cl[i] - 0.8 * a)
        risk_b = cl[i] - sl_b
        tp_b = cl[i] + risk_b * C["MAX_RR"] if res is None else min(res - zw, cl[i] + risk_b * C["MAX_RR"])
        rr_b = (tp_b - cl[i]) / risk_b if risk_b > 0 else 0
        sl_s = max(hi_w + C["SL_BUF"] * a, cl[i] + 0.8 * a)
        risk_s = sl_s - cl[i]
        tp_s = cl[i] - risk_s * C["MAX_RR"] if sup is None else max(sup + zw, cl[i] - risk_s * C["MAX_RR"])
        rr_s = (cl[i] - tp_s) / risk_s if risk_s > 0 else 0
        vol_ok = np.isnan(atr_avg[i]) or a <= atr_avg[i] * 2.5
        sess_ok = sess[i] is not None and sess[i] != last_sig_sess
        base = sess_ok and pos is None and i >= cool_until and vol_ok and (i - last_sig > W)
        buy = base and safe_n(risk_b) >= 1 and trend_up and len(votes_up) >= C["NEED_N"] and (cl[i] - e21[i]) <= C["CHASE_ATR"] * a \
            and risk_b <= C["MAX_SL_ATR"] * a and rr_b >= C["MIN_RR"]
        sell = base and safe_n(risk_s) >= 1 and trend_dn and len(votes_dn) >= C["NEED_N"] and (e21[i] - cl[i]) <= C["CHASE_ATR"] * a \
            and risk_s <= C["MAX_SL_ATR"] * a and rr_s >= C["MIN_RR"]
        if buy or sell:
            side = "BELI" if buy else "JUAL"
            sl, tp, risk = (sl_b, tp_b, risk_b) if buy else (sl_s, tp_s, risk_s)
            rr = rr_b if buy else rr_s
            tps = three_tps(cl[i], risk, rr, 1 if buy else -1)
            tp = tps[2]                     # target tunggal (mode tanpa 3 TP) ikut dibatasi MAX_TP
            pos = {"side": side, "sig_bar": i, "fill_bar": i + 1, "signal_px": cl[i], "entry": cl[i],
                   "sl": sl, "tp": tp, "risk": risk, "tstop": None, "peak": cl[i],
                   "trail_px": cl[i] + risk * C["TRAIL_TRIG"] if buy else cl[i] - risk * C["TRAIL_TRIG"],
                   "offset": risk * C["TRAIL_DROP"],
                   "tps": tps, "n_ok": safe_n(risk), "stage": 0, "stop": sl, "legs": [None, None, None]}
            last_sig = i
            last_sig_sess = sess[i]
            name, label, _ = session_of(df.index[i])
            events.append((i, {"type": "signal", "side": side, "close": cl[i], "sl": sl, "tp": tp, "risk": risk,
                               "tps": tps, "n_ok": safe_n(risk),
                               "session": name, "session_label": label,
                               "rr": rr_b if buy else rr_s, "votes": votes_up if buy else votes_dn,
                               "sup": sup, "res": res}))
        snap = {"pos": pos}
    return events, snap


def safe_n(risk):
    """Jumlah posisi lot tetap yang total ruginya (jika SL kena) tidak melewati MAX_LOSS_USD. 0 = lewati sinyal."""
    if C["LOT_MODE"] != "fixed" or C["MAX_LOSS_USD"] <= 0:
        return 3
    per = usd(risk)
    return 3 if per <= 0 else int(min(3, math.floor(C["MAX_LOSS_USD"] / per + 1e-9)))


def three_tps(px, risk, rr, d):
    """TP1 = TP1_R x risiko, TP3 = target S/R (tp lama), TP2 = di tengah TP1 dan TP3."""
    t1, t3 = risk * min(C["TP1_R"], rr * 0.8), risk * rr
    if C["MAX_TP"] > 0:
        t3, t1 = min(t3, C["MAX_TP"]), min(t1, C["MAX_TP"] / 2)
    t1 = min(t1, t3)
    return [px + d * t for t in (t1, (t1 + t3) / 2, t3)]


def manage_3tp(pos, i, o, h, l, c, events):
    """Kelola 3 posisi (masing-masing FIXED_LOT). Kembalikan True jika semua posisi sudah tertutup."""
    long = pos["side"] == "BELI"
    d = 1 if long else -1
    e = pos["entry"]
    stop = pos["stop"]
    # 1) stop dicek dulu (anggapan paling hati-hati jika SL dan TP kena di candle yang sama)
    if (long and l <= stop) or ((not long) and h >= stop):
        px = min(o, stop) if long else max(o, stop)
        for k in range(pos["stage"], 3):
            pos["legs"][k] = (px - e) * d
        why = ("SL", "BE", "LOCK")[pos["stage"]]
        events.append((i, {"type": "exit3", "why": why, "pos": dict(pos, legs=list(pos["legs"])), "exit": px}))
        return True
    # 2) target satu per satu
    while pos["stage"] < 3:
        k = pos["stage"]
        tpx = pos["tps"][k]
        if not ((long and h >= tpx) or ((not long) and l <= tpx)):
            break
        px = max(o, tpx) if long else min(o, tpx)
        pos["legs"][k] = (px - e) * d
        pos["stage"] += 1
        if k < 2:
            pos["stop"] = e if k == 0 else pos["tps"][0]   # berlaku mulai candle berikutnya
            events.append((i, {"type": "tp", "k": k + 1, "pos": dict(pos, legs=list(pos["legs"])), "exit": px}))
        else:
            events.append((i, {"type": "exit3", "why": "TP3", "pos": dict(pos, legs=list(pos["legs"])), "exit": px}))
            return True
    # 3) tutup paksa karena waktu
    if C["MAX_HOLD"] > 0 and i - pos["sig_bar"] >= C["MAX_HOLD"]:
        for k in range(pos["stage"], 3):
            pos["legs"][k] = (c - e) * d
        events.append((i, {"type": "exit3", "why": "WAKTU", "pos": dict(pos, legs=list(pos["legs"])), "exit": c}))
        return True
    return False


def add_level(levels, touches, p, dist):
    for k, v in enumerate(levels):
        if abs(v - p) <= dist:
            levels[k] = (v * touches[k] + p) / (touches[k] + 1)
            touches[k] += 1
            return
    levels.append(p)
    touches.append(1)
    if len(levels) > C["MAX_LV"]:
        levels.pop(0)
        touches.pop(0)


# --------------------------------------------------------------------------
# Pesan Telegram
# --------------------------------------------------------------------------

def send(text):
    token, chat = os.getenv("TELEGRAM_TOKEN", "").strip(), os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat:
        print("---- (TELEGRAM_TOKEN / TELEGRAM_CHAT_ID belum diisi, pesan hanya dicetak) ----\n" + text)
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    r = requests.post(url, timeout=30, json={"chat_id": chat, "text": text, "parse_mode": "HTML",
                                             "disable_web_page_preview": True})
    if not r.ok and "parse" in r.text.lower():      # format HTML rusak -> kirim sebagai teks biasa
        plain = re.sub(r"</?b>", "", text)
        r = requests.post(url, timeout=30, json={"chat_id": chat, "text": plain, "disable_web_page_preview": True})
    if not r.ok:
        raise RuntimeError(f"Gagal kirim Telegram: {r.status_code} {r.text[:300]}")


def p(x):
    return "-" if x is None else f"{x:,.2f}"


def wib(ts):
    return ts.tz_convert(WIB).strftime("%d %b %H:%M WIB")


def lot_line(risk):
    risk_usd = C["BALANCE"] * C["RISK_PCT"] / 100
    per_lot = risk * C["CONTRACT_SIZE"]
    lots = math.floor(risk_usd / per_lot * 100) / 100 if per_lot > 0 else 0
    if lots >= 0.01:
        return f"Lot: <b>{lots:.2f}</b> (rugi jika kena SL ±${lots * per_lot:.2f}, batas ${risk_usd:.2f})"
    return f"Lot: <b>modal terlalu kecil</b> (0.01 lot = rugi ±${0.01 * per_lot:.2f} jika kena SL, batas ${risk_usd:.2f})"


def usd(px_dist):
    """Jarak harga -> dolar untuk 1 posisi lot tetap (akun standar: 0.01 lot emas = $1 per $1)."""
    return px_dist * C["FIXED_LOT"] * C["CONTRACT_SIZE"]


def money(x):
    return f"{'+' if x >= 0 else '−'}${abs(x):,.2f}"


def fixed_lot_block(e):
    bal = C["BALANCE"]
    loss1 = usd(e["risk"])
    gains = [usd(abs(t - e["close"])) for t in e["tps"]]
    lot = f"{C['FIXED_LOT']:.2f}"
    n_ok = e.get("n_ok", 3)
    lines = [f"<b>Lot tetap {lot} per posisi</b> (saldo ${bal:,.0f}, rugi jika SL kena sebelum TP1):"]
    for n in (1, 2, 3):
        if n > n_ok:
            lines.append(f"• {n} posisi: ✖ melewati batas rugi ${C['MAX_LOSS_USD']:,.2f} (−${loss1 * n:,.2f})")
            continue
        loss = loss1 * n
        pct = loss / bal * 100 if bal > 0 else 0
        mark = " ⛔ melebihi saldo" if pct >= 100 else " ⚠️" if pct >= 50 else ""
        tgt = "TP1" if n == 1 else f"TP1-TP{n}"
        lines.append(f"• {n} posisi: rugi maks <b>−${loss:,.2f}</b> ({pct:.0f}% saldo){mark} · "
                     f"untung jika {tgt} kena {money(sum(gains[:n]))}")
    if C["MAX_LOSS_USD"] > 0:
        lines.append(f"👉 <b>Disarankan maksimal {n_ok} posisi</b> (batas rugi ${C['MAX_LOSS_USD']:,.2f} per sinyal)")
    return "\n".join(lines)


def msg_signal(e, close_t, src):
    if C["USE_3TP"]:
        return msg_signal_3tp(e, close_t, src)
    icon = "🟢" if e["side"] == "BELI" else "🔴"
    tren = "NAIK" if e["side"] == "BELI" else "TURUN"
    return (f"{icon} <b>SINYAL {e['side']}</b> {C['SYMBOL']} ({C['TIMEFRAME']}) · v3\n"
            f"Sesi <b>{e['session']}</b> ({e['session_label']}) · sinyal ke-1 dan terakhir untuk sesi ini\n"
            f"Candle close: {wib(close_t)}\n\n"
            f"Entry ±: <b>{p(e['close'])}</b>\n"
            f"Stop loss: <b>{p(e['sl'])}</b>  (jarak {e['risk']:.2f})\n"
            f"Target: <b>{p(e['tp'])}</b>  (±{e['rr']:.1f}x risiko)\n"
            f"{lot_line(e['risk'])}\n"
            f"Trailing: aktif setelah untung {C['TRAIL_TRIG']:g}x risiko\n\n"
            f"Arah tren: {tren} · Saksi ({len(e['votes'])}/4): {', '.join(e['votes'])}\n"
            f"Support terdekat: {p(e['sup'])} · Resistance terdekat: {p(e['res'])}\n"
            f"Sumber harga: {src}\n\n"
            f"⚠️ Hitung ulang SL/TP dari harga broker Anda (pakai jarak yang sama). "
            f"Cek kalender berita. Sinyal otomatis, bukan saran investasi.")


def msg_signal_3tp(e, close_t, src):
    icon = "🟢" if e["side"] == "BELI" else "🔴"
    tren = "NAIK" if e["side"] == "BELI" else "TURUN"
    r = [abs(t - e["close"]) / e["risk"] for t in e["tps"]]
    lot_txt = fixed_lot_block(e) if C["LOT_MODE"] == "fixed" else lot_line(e["risk"])
    return (f"{icon} <b>SINYAL {e['side']}</b> {C['SYMBOL']} ({C['TIMEFRAME']}) · v4\n"
            f"Sesi <b>{e['session']}</b> ({e['session_label']}) · sinyal ke-1 dan terakhir untuk sesi ini\n"
            f"Candle close: {wib(close_t)}\n\n"
            f"Entry ±: <b>{p(e['close'])}</b>\n"
            f"Stop loss: <b>{p(e['sl'])}</b>  (jarak {e['risk']:.2f})\n"
            f"TP1: <b>{p(e['tps'][0])}</b> ({r[0]:.1f}x) → tutup posisi ke-1\n"
            f"TP2: <b>{p(e['tps'][1])}</b> ({r[1]:.1f}x) → tutup posisi ke-2\n"
            f"TP3: <b>{p(e['tps'][2])}</b> ({r[2]:.1f}x) → tutup posisi ke-3\n"
            f"Aturan: TP1 kena → SL posisi sisanya pindah ke entry. TP2 kena → SL posisi ke-3 pindah ke TP1.\n\n"
            f"{lot_txt}\n\n"
            f"Arah tren: {tren} · Saksi ({len(e['votes'])}/4): {', '.join(e['votes'])}\n"
            f"Support terdekat: {p(e['sup'])} · Resistance terdekat: {p(e['res'])}\n"
            f"Sumber harga: {src}\n\n"
            f"⚠️ Hitung ulang SL/TP dari harga broker Anda (pakai jarak yang sama). "
            f"Cek kalender berita dan margin. Sinyal otomatis, bukan saran investasi.")


def msg_tp(e, close_t):
    pos, k = e["pos"], e["k"]
    gain = usd(pos["legs"][k - 1])
    n_ok = pos.get("n_ok", 3)
    if k >= n_ok:
        move = (f"Jika Anda membuka {n_ok} posisi sesuai saran, semua posisi sudah selesai. ✅"
                + (f"\n(Untuk posisi tambahan: " + ("SL ke entry" if k == 1 else "SL ke TP1") + ")" if n_ok < 3 else ""))
    elif k == 1:
        move = (f"👉 <b>Pindahkan SL posisi ke-2 dan ke-3 ke harga entry Anda</b> (± {p(pos['entry'])}).\n"
                f"Sisa target: TP2 {p(pos['tps'][1])} · TP3 {p(pos['tps'][2])}")
    else:
        move = (f"👉 <b>Pindahkan SL posisi ke-3 ke TP1: {p(pos['tps'][0])}</b>.\n"
                f"Sisa target: TP3 {p(pos['tps'][2])}")
    return (f"✅ <b>TP{k} tercapai</b> · {pos['side']} {C['SYMBOL']} ({wib(close_t)})\n"
            f"Tutup posisi ke-{k}: hasil {money(gain)} per {C['FIXED_LOT']:.2f} lot.\n"
            f"{move}")


def msg_exit3(e, close_t):
    pos = e["pos"]
    head = {"TP3": "🏁 <b>TP3 tercapai</b>, semua posisi selesai",
            "SL": "❌ <b>STOP LOSS kena</b> sebelum TP1",
            "BE": "➖ <b>Posisi sisa kena SL di entry</b> (setelah TP1)",
            "LOCK": "🔒 <b>Posisi ke-3 kena SL di TP1</b> (setelah TP2)",
            "WAKTU": "⏱ <b>Posisi sisa ditutup (waktu habis)</b>"}[e["why"]]
    legs = [usd(x) for x in pos["legs"]]
    lines = [f"{head} · {pos['side']} {C['SYMBOL']}",
             f"Entry {p(pos['entry'])} → terakhir keluar {p(e['exit'])} ({wib(close_t)})",
             f"Hasil per jumlah posisi ({C['FIXED_LOT']:.2f} lot per posisi):"]
    n_ok = pos.get("n_ok", 3)
    for n in range(1, n_ok + 1):
        lines.append(f"• {n} posisi: <b>{money(sum(legs[:n]))}</b>" + (" (sesuai saran)" if n == n_ok and n_ok < 3 else ""))
    return "\n".join(lines)


def msg_exit(e, close_t):
    pos = e["pos"]
    head = {"TP": "✅ <b>TARGET tercapai</b>", "SL": "❌ <b>STOP LOSS kena</b>",
            "TRAILING": "🔒 <b>Ditutup oleh trailing</b>", "WAKTU": "⏱ <b>Ditutup (waktu habis)</b>"}[e["why"]]
    return (f"{head} · {pos['side']} {C['SYMBOL']}\n"
            f"Entry {p(pos['entry'])} → keluar {p(e['exit'])} ({wib(close_t)})\n"
            f"Hasil: <b>{e['r']:+.2f}x risiko</b>")


def msg_health(events, df, delta, src, pos):
    """Pesan singkat saat tombol Run workflow ditekan: hanya memastikan bot hidup, tanpa analisa pasar."""
    sigs = [(i, e) for i, e in events if e["type"] == "signal"]
    if sigs:
        i, e = sigs[-1]
        last_sig = f"{'🟢' if e['side'] == 'BELI' else '🔴'} {e['side']} sesi {e['session']} ({wib(df.index[i] + delta)})"
    else:
        last_sig = "belum ada"
    lines = [f"✅ <b>Bot sinyal berjalan normal</b> · {C['SYMBOL']} ({C['TIMEFRAME']})",
             f"Candle terakhir diperiksa: {wib(df.index[-1] + delta)}",
             f"Sinyal terakhir: {last_sig}",
             f"Posisi dari sinyal yang sedang dipantau: "
             + ((f"{pos['side']} (SL sekarang {p(pos['stop'])}, TP1 {p(pos['tps'][0])}, "
                 f"TP2 {p(pos['tps'][1])}, TP3 {p(pos['tps'][2])}, sudah kena {pos['stage']} target)")
                if pos and C["USE_3TP"] else
                f"{pos['side']} (SL {p(pos['sl'])}, TP {p(pos['tp'])})" if pos else "tidak ada"),
             (f"Lot tetap {C['FIXED_LOT']:.2f} per posisi · saldo ${C['BALANCE']:,.0f} · 3 target · "
              f"batas rugi per sinyal ${C['MAX_LOSS_USD']:,.2f}"
              if C["LOT_MODE"] == "fixed" else f"Lot dari risiko {C['RISK_PCT']:g}% · saldo ${C['BALANCE']:,.0f}"),
             f"Sumber harga: {src}",
             "",
             "Sesi (maks. 1 sinyal per sesi): " + " · ".join(f"{n} {l}" for n, _, _, l in SESSIONS),
             "Bot hanya mengirim pesan saat ada SINYAL BELI/JUAL atau saat posisi dari sinyal ditutup."]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def last_closed_bar_open(now, delta):
    return now.floor(delta) - delta


def run(now=None, data=None):
    tf = C["TIMEFRAME"]
    if tf not in TF_DELTA:
        sys.exit("TIMEFRAME harus '1h' atau '15m'")
    delta = TF_DELTA[tf]
    now = now or pd.Timestamp.now(tz="UTC")
    state = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
    manual = os.getenv("MANUAL_RUN", "").lower() == "true"

    # Belum ada candle baru -> selesai tanpa unduh data
    checked = state.get("checked_until") or state.get("last_bar")
    has_new_bar = not checked or pd.Timestamp(checked) < last_closed_bar_open(now, delta)
    if not has_new_bar and not manual and data is None:
        print("Belum ada candle baru.")
        return []

    ltf, htf, src = data or load_data()
    ltf = ltf[ltf.index == ltf.index.floor(delta)]            # buang baris "tick" yang jamnya tidak pas
    ltf = ltf[ltf.index + delta <= now]                       # hanya candle yang sudah close
    htf = htf[htf.index == htf.index.floor(HTF_DELTA[C["HTF_TF"]])]
    htf = htf[htf.index + HTF_DELTA[C["HTF_TF"]] <= now]
    if len(ltf) < C["EMA_TREND"] + 100:
        raise RuntimeError(f"Data terlalu sedikit ({len(ltf)} candle)")
    df = indicators(ltf, htf)
    events, snap = replay(df)

    # Versi/timeframe baru -> jangan kirim ulang sinyal lama, mulai dari candle terakhir saja
    fresh = state.get("version") != 4 or state.get("timeframe") != tf or not state.get("last_bar")
    last = df.index[-2] if fresh else pd.Timestamp(state["last_bar"])
    since = last if fresh else pd.Timestamp(state.get("since", state["last_bar"]))
    messages = []
    for i, e in events:
        t = df.index[i]
        if t <= last:
            continue
        close_t = t + delta
        if e["type"] == "signal":
            messages.append(msg_signal(e, close_t, src))
        elif e["type"] in ("exit", "exit3", "tp"):
            if df.index[e["pos"]["sig_bar"]] > since:      # hanya posisi dari sinyal yang pernah dikirim
                fn = {"exit": msg_exit, "exit3": msg_exit3, "tp": msg_tp}[e["type"]]
                messages.append(fn(e, close_t))
        elif e["type"] == "cool":
            messages.append(f"⏸ <b>Bot jeda</b> {C['COOL_BARS']} candle setelah {C['LOSS_TRIG']}x kalah beruntun "
                            f"(seperti cooldown Meridian).")
    if manual:
        messages.append(msg_health(events, df, delta, src, snap.get("pos")))

    for m in messages:
        send(m)
    STATE_FILE.write_text(json.dumps({"last_bar": df.index[-1].isoformat(), "version": 4, "timeframe": tf,
                                      "since": since.isoformat(),
                                      "checked_until": last_closed_bar_open(now, delta).isoformat()}, indent=2))
    print(f"Selesai. Pesan terkirim: {len(messages)}")
    return events


if __name__ == "__main__":
    run()
