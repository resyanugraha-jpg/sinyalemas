#!/usr/bin/env python3
"""
Bot Sinyal Emas v2 -> Telegram
Logika sama dengan script TradingView "Sinyal FX v2" (konfluensi ala Meridian):
  1. Tunggu >= 2 dari 4 SAKSI setuju dalam 6 candle:
       EMA 9 x EMA 21 | pantul di support / tolak di resistance |
       tembus puncak/lembah terakhir | RSI menyeberangi 50
  2. Saring: arah tren (4 jam + EMA 200 + struktur), ruang ke level S/R
     berikutnya, jam aktif, tidak mengejar harga, volatilitas wajar,
     jeda setelah 3x kalah beruntun
  3. SL di balik swing, TP sebelum level S/R berikutnya, trailing take profit
Bot memutar ulang seluruh riwayat setiap kali jalan (sama seperti TradingView),
lalu hanya mengirim kejadian dari candle yang belum pernah dilaporkan.
Bot ini TIDAK membuka posisi di broker. Hanya mengirim sinyal ke Telegram.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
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
    "TIMEFRAME": env("TIMEFRAME", "1h"),
    "BALANCE": float(env("BALANCE", "20")),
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
    "WIN": int(env("WIN_BARS", "6")),
    # penyaringan
    "MIN_RR": float(env("MIN_RR", "1.5")),
    "MAX_SL_ATR": float(env("MAX_SL_ATR", "3")),
    "CHASE_ATR": float(env("CHASE_ATR", "1.5")),
    "USE_SESSION": env("USE_SESSION", "1") == "1",
    "SESS_START": int(env("SESSION_START_UTC", "7")),
    "SESS_END": int(env("SESSION_END_UTC", "20")),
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
    r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}", timeout=30,
                     params={"interval": interval, "range": rng}, headers={"User-Agent": "Mozilla/5.0"})
    res = r.json()["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close")},
                      index=pd.to_datetime(res["timestamp"], unit="s", utc=True))
    df = df.dropna().astype(float).sort_index()
    meta = res.get("meta", {})
    if meta.get("regularMarketPrice"):
        df.attrs["live_price"] = float(meta["regularMarketPrice"])
        if meta.get("regularMarketTime"):
            df.attrs["live_time"] = pd.Timestamp(meta["regularMarketTime"], unit="s", tz="UTC")
    return df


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
    htf = resample_4h(fetch_yahoo(C["YAHOO_SYMBOL"], "60m", "400d"))
    src = f"{C['YAHOO_SYMBOL']} futures (Yahoo; bisa beda beberapa dolar dari broker)"
    if td_error:
        src += f" — Twelve Data ditolak: {td_error}"
    return ltf, htf, src


def _load_twelvedata(tf, key):
    if True:
        ltf = fetch_twelvedata(C["SYMBOL"], {"15m": "15min", "1h": "1h"}[tf], 3000, key)
        htf = fetch_twelvedata(C["SYMBOL"], "4h", 800, key)
        try:
            j = requests.get("https://api.twelvedata.com/price", timeout=20,
                             params={"symbol": C["SYMBOL"], "apikey": key}).json()
            if "price" in j:
                ltf.attrs["live_price"] = float(j["price"])
                ltf.attrs["live_time"] = pd.Timestamp.now(tz="UTC")
        except Exception as e:  # harga live hanya pelengkap
            print("Harga live Twelve Data gagal:", e)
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
    h["avail"] = h.index + pd.Timedelta(hours=4)       # hanya candle 4 jam yang sudah close
    m = pd.merge_asof(pd.DataFrame({"t": df.index}), h[["avail", "f", "s", "c"]].sort_values("avail"),
                      left_on="t", right_on="avail", direction="backward")
    df["htf_up"] = ((m["c"] > m["s"]) & (m["f"] > m["s"])).values
    df["htf_dn"] = ((m["c"] < m["s"]) & (m["f"] < m["s"])).values
    df["in_sess"] = [(not C["USE_SESSION"]) or (C["SESS_START"] <= t.hour < C["SESS_END"]) for t in df.index]
    return df


# --------------------------------------------------------------------------
# Putar ulang riwayat: S/R, struktur, saksi, sinyal, posisi, jeda
# --------------------------------------------------------------------------

def replay(df):
    o, hi, lo, cl = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    atr, atr_avg = df.atr.to_numpy(), df.atr_avg.to_numpy()
    e9, e21, eT, rs = df.ema9.to_numpy(), df.ema21.to_numpy(), df.emaT.to_numpy(), df.rsi.to_numpy()
    htf_up, htf_dn, sess = df.htf_up.to_numpy(), df.htf_dn.to_numpy(), df.in_sess.to_numpy()
    L, R, W = C["PIV_L"], C["PIV_R"], C["WIN"]
    n = len(df)

    levels, touches = [], []
    lastPH = prevPH = lastPL = prevPL = None
    prev_lastPH = prev_lastPL = None
    ev = {k: None for k in ("uC", "uB", "uS", "uM", "dC", "dB", "dS", "dM")}
    last_sig = -10 ** 9
    loss_streak, cool_until = 0, 0
    pos = None
    events = []      # (bar_index, dict)
    snap = {}

    def recent(k, i):
        return ev[k] is not None and i - ev[k] < W

    for i in range(n):
        a = atr[i]
        # ---- 1) kelola posisi yang sedang berjalan (mulai candle setelah entry) ----
        if pos and i >= pos["fill_bar"]:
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
        base = bool(sess[i]) and pos is None and i >= cool_until and vol_ok and (i - last_sig > W)
        buy = base and trend_up and len(votes_up) >= C["NEED_N"] and (cl[i] - e21[i]) <= C["CHASE_ATR"] * a \
            and risk_b <= C["MAX_SL_ATR"] * a and rr_b >= C["MIN_RR"]
        sell = base and trend_dn and len(votes_dn) >= C["NEED_N"] and (e21[i] - cl[i]) <= C["CHASE_ATR"] * a \
            and risk_s <= C["MAX_SL_ATR"] * a and rr_s >= C["MIN_RR"]
        if buy or sell:
            side = "BELI" if buy else "JUAL"
            sl, tp, risk = (sl_b, tp_b, risk_b) if buy else (sl_s, tp_s, risk_s)
            pos = {"side": side, "sig_bar": i, "fill_bar": i + 1, "signal_px": cl[i], "entry": cl[i],
                   "sl": sl, "tp": tp, "risk": risk, "tstop": None, "peak": cl[i],
                   "trail_px": cl[i] + risk * C["TRAIL_TRIG"] if buy else cl[i] - risk * C["TRAIL_TRIG"],
                   "offset": risk * C["TRAIL_DROP"]}
            last_sig = i
            events.append((i, {"type": "signal", "side": side, "close": cl[i], "sl": sl, "tp": tp, "risk": risk,
                               "rr": rr_b if buy else rr_s, "votes": votes_up if buy else votes_dn,
                               "sup": sup, "res": res}))
        snap = {"trend_up": trend_up, "trend_dn": trend_dn, "htf_up": bool(htf_up[i]), "htf_dn": bool(htf_dn[i]),
                "above_ema": bool(cl[i] > eT[i]), "struct_up": struct_up, "struct_dn": struct_dn,
                "sup": sup, "res": res, "votes_up": votes_up, "votes_dn": votes_dn,
                "in_sess": bool(sess[i]), "cool": i < cool_until, "pos": pos, "close": cl[i],
                "levels": list(levels)}
    return events, snap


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
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", timeout=30,
                      json={"chat_id": chat, "text": text, "parse_mode": "HTML", "disable_web_page_preview": True})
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


def msg_signal(e, close_t, src):
    icon = "🟢" if e["side"] == "BELI" else "🔴"
    tren = "NAIK" if e["side"] == "BELI" else "TURUN"
    return (f"{icon} <b>SINYAL {e['side']}</b> {C['SYMBOL']} ({C['TIMEFRAME']}) · v2\n"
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


def msg_exit(e, close_t):
    pos = e["pos"]
    head = {"TP": "✅ <b>TARGET tercapai</b>", "SL": "❌ <b>STOP LOSS kena</b>",
            "TRAILING": "🔒 <b>Ditutup oleh trailing</b>", "WAKTU": "⏱ <b>Ditutup (waktu habis)</b>"}[e["why"]]
    return (f"{head} · {pos['side']} {C['SYMBOL']}\n"
            f"Entry {p(pos['entry'])} → keluar {p(e['exit'])} ({wib(close_t)})\n"
            f"Hasil: <b>{e['r']:+.2f}x risiko</b>")


def live_info(raw, delta, now):
    """Harga terbaru + candle yang sedang berjalan (belum close)."""
    if raw is None or len(raw) == 0:
        return None
    # Yahoo menambahkan 1 baris "tick" terakhir yang jamnya tidak pas (mis. 17:07);
    # gabungkan semua baris sejak awal candle yang sedang berjalan.
    start = now.floor(delta)
    forming = raw[raw.index >= start]
    price = raw.attrs.get("live_price", float(raw["close"].iloc[-1]))
    t = raw.attrs.get("live_time", raw.index[-1])
    info = {"price": price, "time": t, "bar": None}
    if len(forming):
        info["bar"] = {"start": start, "open": float(forming["open"].iloc[0]),
                       "high": float(forming["high"].max()), "low": float(forming["low"].min())}
    return info


def live_lines(live, snap):
    if not live:
        return []
    px = live["price"]
    age = (pd.Timestamp.now(tz="UTC") - live["time"]).total_seconds() / 60
    lines = [f"⚡ <b>Harga live: {p(px)}</b> (data pukul {wib(live['time'])}"
             + (f", ±{age:.0f} menit lalu)" if age >= 1 else ")")]
    b = live["bar"]
    if b:
        arah = "naik" if px > b["open"] else "turun" if px < b["open"] else "datar"
        lines.append(f"Candle berjalan (mulai {wib(b['start'])}): buka {p(b['open'])}, "
                     f"tertinggi {p(max(b['high'], px))}, terendah {p(min(b['low'], px))}, sejauh ini {arah} "
                     f"{px - b['open']:+.2f}")
    lv = snap.get("levels") or []
    res_l = min((v for v in lv if v > px), default=None)
    sup_l = max((v for v in lv if v < px), default=None)
    lines.append("Resistance dari harga live: " + (f"{p(res_l)} (+{res_l - px:.2f})" if res_l else "-")
                 + " · Support: " + (f"{p(sup_l)} (-{px - sup_l:.2f})" if sup_l else "-"))
    if snap.get("res") and px > snap["res"]:
        lines.append(f"⚠️ Harga live sudah menembus resistance {p(snap['res'])} (belum dikonfirmasi candle close)")
    if snap.get("sup") and px < snap["sup"]:
        lines.append(f"⚠️ Harga live sudah menembus support {p(snap['sup'])} (belum dikonfirmasi candle close)")
    q = snap.get("pos")
    if q:
        r_now = ((px - q["entry"]) if q["side"] == "BELI" else (q["entry"] - px)) / q["risk"] if q["risk"] else 0
        lines.append(f"Posisi {q['side']} saat ini: {r_now:+.2f}x risiko")
    return lines


def msg_status(snap, last_close_t, src, live=None):
    s = snap
    tr = "NAIK" if s["trend_up"] else "TURUN" if s["trend_dn"] else "SIDEWAYS (jangan entry)"
    st = ("JEDA (habis kalah beruntun)" if s["cool"] else
          f"Tren naik: tunggu {C['NEED_N']} saksi BELI" if s["trend_up"] else
          f"Tren turun: tunggu {C['NEED_N']} saksi JUAL" if s["trend_dn"] else "TUNGGU: tren tidak jelas")
    struct = "puncak & lembah naik" if s["struct_up"] else "puncak & lembah turun" if s["struct_dn"] else "campur"
    lines = [f"🤖 <b>Bot sinyal v2 aktif</b> · {C['SYMBOL']} ({C['TIMEFRAME']})"]
    lines += live_lines(live, s)
    lines += ["",
             f"📊 <b>Analisa candle close terakhir</b> ({wib(last_close_t)}, harga {p(s['close'])})",
             f"Arah tren: <b>{tr}</b>",
             f"  · 4 jam: {'naik' if s['htf_up'] else 'turun' if s['htf_dn'] else 'campur'}"
             f" · EMA {C['EMA_TREND']}: {'di atas' if s['above_ema'] else 'di bawah'} · struktur: {struct}",
             f"Resistance terdekat: {p(s['res'])}",
             f"Support terdekat: {p(s['sup'])}",
             f"Saksi BELI {len(s['votes_up'])}/4: {', '.join(s['votes_up']) or '-'}",
             f"Saksi JUAL {len(s['votes_dn'])}/4: {', '.join(s['votes_dn']) or '-'}",
             f"Jam aktif: {'ya' if s['in_sess'] else 'tidak'}",
             f"Status: <b>{st}</b>"]
    if s["pos"]:
        q = s["pos"]
        lines.append(f"Posisi dipantau: {q['side']} entry {p(q['entry'])}, SL {p(q['sl'])}, TP {p(q['tp'])}")
    lines.append(f"Saldo {C['BALANCE']:g} USD · risiko {C['RISK_PCT']:g}% · kontrak/lot {C['CONTRACT_SIZE']:g}")
    lines.append(f"Sumber harga: {src}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Perintah dari Telegram (dicek setiap kali bot jalan)
# --------------------------------------------------------------------------

STATUS_WORDS = {"cek status", "status", "cek", "cekstatus", "cek_status", "kondisi", "pasar"}
HELP_WORDS = {"start", "help", "bantuan", "menu", "perintah"}

HELP_TEXT = ("🤖 <b>Perintah bot sinyal</b>\n"
             "• <b>cek status</b> (atau /status): kondisi pasar terbaru, tren, support/resistance, saksi, posisi\n"
             "• <b>bantuan</b> (atau /help): daftar perintah ini\n\n"
             "Bot memeriksa pesan Anda setiap ±5 menit, jadi balasan bisa butuh 5-15 menit.\n"
             "Sinyal BELI/JUAL tetap dikirim otomatis tanpa perlu perintah.")


def get_commands(offset):
    """Ambil pesan baru untuk bot. Hanya dari TELEGRAM_CHAT_ID Anda; pesan orang lain diabaikan."""
    token, chat = os.getenv("TELEGRAM_TOKEN", "").strip(), os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat:
        return [], offset
    params = {"timeout": 0, "allowed_updates": json.dumps(["message"])}
    if offset is not None:
        params["offset"] = offset
    r = requests.get(f"https://api.telegram.org/bot{token}/getUpdates", params=params, timeout=30)
    data = r.json()
    if not data.get("ok"):
        print("getUpdates gagal:", data)
        return [], offset
    cmds = []
    for u in data.get("result", []):
        offset = u["update_id"] + 1
        msg = u.get("message") or {}
        if str(msg.get("chat", {}).get("id")) != chat:
            continue
        text = (msg.get("text") or "").strip().lower().lstrip("/").split("@")[0].strip()
        if text in STATUS_WORDS:
            cmds.append("status")
        elif text in HELP_WORDS:
            cmds.append("help")
    return cmds, offset


def last_closed_bar_open(now, delta):
    return now.floor(delta) - delta


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def run(now=None, data=None):
    tf = C["TIMEFRAME"]
    if tf not in TF_DELTA:
        sys.exit("TIMEFRAME harus '1h' atau '15m'")
    delta = TF_DELTA[tf]
    now = now or pd.Timestamp.now(tz="UTC")
    state = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
    cmds, new_offset = get_commands(state.get("tg_offset"))
    manual = os.getenv("MANUAL_RUN", "").lower() == "true"
    want_status = manual or "status" in cmds

    # Tidak ada candle baru dan tidak ada perintah -> selesai tanpa unduh data
    checked = state.get("checked_until") or state.get("last_bar")
    has_new_bar = not checked or pd.Timestamp(checked) < last_closed_bar_open(now, delta)
    if not has_new_bar and not want_status and data is None:
        if "help" in cmds:
            send(HELP_TEXT)
        if new_offset != state.get("tg_offset"):
            state["tg_offset"] = new_offset
            STATE_FILE.write_text(json.dumps(state, indent=2))
        print(f"Tidak ada candle baru. Perintah: {cmds or '-'}")
        return []

    ltf, htf, src = data or load_data()
    live = live_info(ltf, delta, now)
    ltf = ltf[ltf.index == ltf.index.floor(delta)]            # buang baris "tick" yang jamnya tidak pas
    ltf = ltf[ltf.index + delta <= now]                       # hanya candle yang sudah close
    htf = htf[htf.index + pd.Timedelta(hours=4) <= now]
    if len(ltf) < C["EMA_TREND"] + 100:
        raise RuntimeError(f"Data terlalu sedikit ({len(ltf)} candle)")
    df = indicators(ltf, htf)
    events, snap = replay(df)

    last = pd.Timestamp(state["last_bar"]) if state.get("last_bar") else df.index[-2]
    messages = []
    for i, e in events:
        t = df.index[i]
        if t <= last:
            continue
        close_t = t + delta
        if e["type"] == "signal":
            messages.append(msg_signal(e, close_t, src))
        elif e["type"] == "exit":
            messages.append(msg_exit(e, close_t))
        elif e["type"] == "cool":
            messages.append(f"⏸ <b>Bot jeda</b> {C['COOL_BARS']} candle setelah {C['LOSS_TRIG']}x kalah beruntun "
                            f"(seperti cooldown Meridian).")
    if want_status:
        messages.append(msg_status(snap, df.index[-1] + delta, src, live))
    if "help" in cmds:
        messages.append(HELP_TEXT)

    for m in messages:
        send(m)
    STATE_FILE.write_text(json.dumps({"last_bar": df.index[-1].isoformat(), "version": 2,
                                      "checked_until": last_closed_bar_open(now, delta).isoformat(),
                                      "tg_offset": new_offset}, indent=2))
    print(f"Selesai. Pesan terkirim: {len(messages)}")
    return events


if __name__ == "__main__":
    run()
