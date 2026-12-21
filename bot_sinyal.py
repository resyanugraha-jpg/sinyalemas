#!/usr/bin/env python3
"""
Bot Sinyal Forex & Emas -> Telegram
Logika sama dengan script TradingView "Sinyal FX":
  BELI  = harga > EMA200 (dan tren 4 jam naik) + RSI > 50 + ADX >= 20 + jam aktif
          + EMA 9 memotong EMA 21 ke atas
  JUAL  = kebalikannya
  SL    = 1.5 x ATR, TP = 2 x jarak SL, lot dihitung dari saldo & risiko %
Dijalankan otomatis oleh GitHub Actions (lihat .github/workflows/sinyal.yml).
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


CFG = {
    "SYMBOL": env("SYMBOL", "XAU/USD"),          # simbol Twelve Data (harga spot)
    "YAHOO_SYMBOL": env("YAHOO_SYMBOL", "GC=F"),  # cadangan tanpa API key (harga futures emas)
    "TIMEFRAME": env("TIMEFRAME", "1h"),          # "1h" atau "15m"
    "BALANCE": float(env("BALANCE", "20")),       # saldo akun (USD)
    "RISK_PCT": float(env("RISK_PCT", "1")),      # risiko per trade (%)
    "CONTRACT_SIZE": float(env("CONTRACT_SIZE", "100")),  # emas standar = 100, akun cent = 1
    "FAST": int(env("EMA_FAST", "9")),
    "SLOW": int(env("EMA_SLOW", "21")),
    "TREND": int(env("EMA_TREND", "200")),
    "RSI_LEN": 14,
    "ADX_MIN": float(env("ADX_MIN", "20")),
    "ATR_LEN": 14,
    "SL_MULT": float(env("SL_MULT", "1.5")),
    "RR": float(env("RR", "2")),
    "USE_HTF": env("USE_HTF", "1") == "1",
    "USE_SESSION": env("USE_SESSION", "1") == "1",
    "SESSION_START_UTC": int(env("SESSION_START_UTC", "7")),   # 07:00 UTC = 14:00 WIB
    "SESSION_END_UTC": int(env("SESSION_END_UTC", "20")),      # 20:00 UTC = 03:00 WIB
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
                     params={"interval": interval, "range": rng},
                     headers={"User-Agent": "Mozilla/5.0"})
    res = r.json()["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close")},
                      index=pd.to_datetime(res["timestamp"], unit="s", utc=True))
    return df.dropna().astype(float).sort_index()


def resample_4h(df):
    return df.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()


def load_data():
    """Kembalikan (data timeframe utama, data 4 jam, nama sumber)."""
    tf = CFG["TIMEFRAME"]
    key = os.getenv("TWELVEDATA_API_KEY", "").strip()
    if key:
        ltf = fetch_twelvedata(CFG["SYMBOL"], {"15m": "15min", "1h": "1h"}[tf], 1500, key)
        htf = fetch_twelvedata(CFG["SYMBOL"], "4h", 500, key)
        return ltf, htf, f"{CFG['SYMBOL']} (spot, Twelve Data)"
    ltf = fetch_yahoo(CFG["YAHOO_SYMBOL"], {"15m": "15m", "1h": "60m"}[tf], {"15m": "30d", "1h": "120d"}[tf])
    htf = resample_4h(fetch_yahoo(CFG["YAHOO_SYMBOL"], "60m", "300d"))
    return ltf, htf, f"{CFG['YAHOO_SYMBOL']} (futures emas, Yahoo; bisa beda beberapa dolar dari broker)"


def closed_only(df, delta, now):
    """Buang candle yang belum close."""
    return df[df.index + delta <= now]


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


def rsi(c, n):
    d = c.diff()
    up, dn = rma(d.clip(lower=0), n), rma(-d.clip(upper=0), n)
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def adx(df, n=14):
    up, dn = df["high"].diff(), -df["low"].diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    trr = rma(true_range(df), n)
    pdi, mdi = 100 * rma(plus, n) / trr, 100 * rma(minus, n) / trr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return rma(dx.fillna(0), n)


def build(ltf, htf, delta):
    c = CFG
    df = ltf.copy()
    df["fast"], df["slow"], df["trend"] = ema(df.close, c["FAST"]), ema(df.close, c["SLOW"]), ema(df.close, c["TREND"])
    df["rsi"] = rsi(df.close, c["RSI_LEN"])
    df["adx"] = adx(df)
    df["atr"] = rma(true_range(df), c["ATR_LEN"])
    # Tren 4 jam dari candle 4 jam yang SUDAH close (tidak repaint)
    h = htf.copy()
    h["htf_ema"] = ema(h.close, c["TREND"])
    h["htf_close"] = h.close
    h["avail"] = h.index + pd.Timedelta(hours=4)
    left = pd.DataFrame({"t": df.index}).sort_values("t")
    right = h[["avail", "htf_close", "htf_ema"]].sort_values("avail")
    m = pd.merge_asof(left, right, left_on="t", right_on="avail", direction="backward")
    df["htf_close"], df["htf_ema"] = m["htf_close"].values, m["htf_ema"].values
    df["in_sess"] = [(not c["USE_SESSION"]) or (c["SESSION_START_UTC"] <= t.hour < c["SESSION_END_UTC"]) for t in df.index]
    htf_up = (~pd.Series(c["USE_HTF"], index=df.index)) | (df.htf_close > df.htf_ema)
    htf_dn = (~pd.Series(c["USE_HTF"], index=df.index)) | (df.htf_close < df.htf_ema)
    df["trend_up"] = (df.close > df.trend) & htf_up
    df["trend_dn"] = (df.close < df.trend) & htf_dn
    df["strong"] = df.adx >= c["ADX_MIN"]
    pf, ps = df.fast.shift(), df.slow.shift()
    df["cross_up"] = (df.fast > df.slow) & (pf <= ps)
    df["cross_dn"] = (df.fast < df.slow) & (pf >= ps)
    df["buy"] = df.cross_up & df.trend_up & (df.rsi > 50) & df.strong & df.in_sess
    df["sell"] = df.cross_dn & df.trend_dn & (df.rsi < 50) & df.strong & df.in_sess
    return df


def lot_size(sl_dist):
    risk_usd = CFG["BALANCE"] * CFG["RISK_PCT"] / 100
    loss_per_lot = sl_dist * CFG["CONTRACT_SIZE"]
    lots = math.floor((risk_usd / loss_per_lot) * 100) / 100 if loss_per_lot > 0 else 0.0
    return lots, risk_usd, loss_per_lot * 0.01


# --------------------------------------------------------------------------
# Telegram
# --------------------------------------------------------------------------

def send(text):
    token, chat = os.getenv("TELEGRAM_TOKEN", "").strip(), os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat:
        print("---- (TELEGRAM_TOKEN / TELEGRAM_CHAT_ID belum diisi, pesan hanya dicetak) ----\n" + text)
        return
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", timeout=30,
                      json={"chat_id": chat, "text": text, "parse_mode": "HTML",
                            "disable_web_page_preview": True})
    if not r.ok:
        raise RuntimeError(f"Gagal kirim Telegram: {r.status_code} {r.text[:300]}")


def p(x):
    return f"{x:,.2f}"


def wib(ts):
    return ts.tz_convert(WIB).strftime("%d %b %H:%M WIB")


def ok(b):
    return "✅" if b else "❌"


def signal_text(side, row, t, close_t, src):
    sl_dist = row.atr * CFG["SL_MULT"]
    if side == "BELI":
        sl, tp = row.close - sl_dist, row.close + sl_dist * CFG["RR"]
    else:
        sl, tp = row.close + sl_dist, row.close - sl_dist * CFG["RR"]
    lots, risk_usd, loss_001 = lot_size(sl_dist)
    if lots >= 0.01:
        lot_line = f"Lot: <b>{lots:.2f}</b> (rugi jika kena SL ±${lots * sl_dist * CFG['CONTRACT_SIZE']:.2f}, batas ${risk_usd:.2f})"
    else:
        lot_line = (f"Lot: <b>modal terlalu kecil</b> (0.01 lot = rugi ±${loss_001:.2f} jika kena SL, "
                    f"batas risiko Anda ${risk_usd:.2f})")
    icon = "🟢" if side == "BELI" else "🔴"
    trend_ok = row.trend_up if side == "BELI" else row.trend_dn
    mom_ok = row.rsi > 50 if side == "BELI" else row.rsi < 50
    text = (f"{icon} <b>SINYAL {side}</b> {CFG['SYMBOL']} ({CFG['TIMEFRAME']})\n"
            f"Candle close: {wib(close_t)}\n\n"
            f"Entry ±: <b>{p(row.close)}</b>\n"
            f"Stop loss: <b>{p(sl)}</b>\n"
            f"Target: <b>{p(tp)}</b>\n"
            f"{lot_line}\n\n"
            f"Syarat: tren {ok(trend_ok)} · RSI {row.rsi:.0f} {ok(mom_ok)} · ADX {row.adx:.0f} {ok(row.strong)} · jam aktif {ok(row.in_sess)}\n"
            f"Sumber harga: {src}\n\n"
            f"⚠️ Cek kalender berita sebelum entry. Sinyal otomatis, bukan saran investasi.")
    pos = {"side": side, "entry": row.close, "sl": sl, "tp": tp, "opened": t.isoformat()}
    return text, pos


def status_text(df, src, pos):
    r = df.iloc[-1]
    ready_buy = r.trend_up and r.rsi > 50 and r.strong and r.in_sess
    ready_sell = r.trend_dn and r.rsi < 50 and r.strong and r.in_sess
    st = ("SIAP BELI (tunggu EMA 9 memotong EMA 21 ke atas)" if ready_buy else
          "SIAP JUAL (tunggu EMA 9 memotong EMA 21 ke bawah)" if ready_sell else "TUNGGU (belum ada setup)")
    tr = "NAIK" if r.trend_up else "TURUN" if r.trend_dn else "CAMPUR"
    lines = [f"🤖 <b>Bot sinyal aktif</b> · {CFG['SYMBOL']} ({CFG['TIMEFRAME']})",
             f"Harga terakhir: <b>{p(r.close)}</b> ({wib(df.index[-1] + TF_DELTA[CFG['TIMEFRAME']])})",
             f"Tren: {tr} · RSI {r.rsi:.0f} · ADX {r.adx:.0f} · jam aktif {ok(r.in_sess)}",
             f"Status: <b>{st}</b>"]
    if pos:
        lines.append(f"Posisi dipantau: {pos['side']} dari {p(pos['entry'])}, SL {p(pos['sl'])}, TP {p(pos['tp'])}")
    lines.append(f"Saldo {CFG['BALANCE']:g} USD · risiko {CFG['RISK_PCT']:g}% · kontrak/lot {CFG['CONTRACT_SIZE']:g}")
    lines.append(f"Sumber harga: {src}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def run(now=None, data=None):
    tf = CFG["TIMEFRAME"]
    if tf not in TF_DELTA:
        sys.exit("TIMEFRAME harus '1h' atau '15m'")
    delta = TF_DELTA[tf]
    now = now or pd.Timestamp.now(tz="UTC")
    ltf, htf, src = data or load_data()
    ltf, htf = closed_only(ltf, delta, now), closed_only(htf, pd.Timedelta(hours=4), now)
    if len(ltf) < CFG["TREND"] + 50:
        raise RuntimeError(f"Data terlalu sedikit ({len(ltf)} candle)")
    df = build(ltf, htf, delta)

    state = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
    pos = state.get("position")
    last = pd.Timestamp(state["last_bar"]) if state.get("last_bar") else df.index[-2]
    new = df[df.index > last]
    messages = []

    for t, row in new.iterrows():
        close_t = t + delta
        # 1) cek posisi yang sedang dipantau
        if pos and t > pd.Timestamp(pos["opened"]):
            long = pos["side"] == "BELI"
            hit_sl = row.low <= pos["sl"] if long else row.high >= pos["sl"]
            hit_tp = row.high >= pos["tp"] if long else row.low <= pos["tp"]
            if hit_sl or hit_tp:
                if hit_sl:  # jika keduanya tersentuh di candle yang sama, anggap SL dulu (lebih aman)
                    messages.append(f"❌ <b>STOP LOSS kena</b> · {pos['side']} {CFG['SYMBOL']}\n"
                                    f"Entry {p(pos['entry'])} → SL {p(pos['sl'])} ({wib(close_t)})")
                else:
                    messages.append(f"✅ <b>TARGET tercapai</b> · {pos['side']} {CFG['SYMBOL']}\n"
                                    f"Entry {p(pos['entry'])} → TP {p(pos['tp'])} ({wib(close_t)})")
                pos = None
        # 2) cari sinyal baru jika tidak ada posisi
        if not pos and (row.buy or row.sell):
            text, pos = signal_text("BELI" if row.buy else "JUAL", row, t, close_t, src)
            messages.append(text)

    if os.getenv("MANUAL_RUN", "").lower() == "true":
        messages.append(status_text(df, src, pos))

    for m in messages:
        send(m)
    STATE_FILE.write_text(json.dumps({"last_bar": df.index[-1].isoformat(), "position": pos}, indent=2))
    print(f"Selesai. Candle baru diperiksa: {len(new)}, pesan terkirim: {len(messages)}")


if __name__ == "__main__":
    run()
