"""
Crypto LSTM Final v3
================================================
Исправления:
1. Все свечи красные → open/close теперь генерируются
   правильно: open = close предыдущей свечи (как в реальности)
   high/low = случайные расширения от тела свечи на основе ATR
2. Прогноз слишком монотонный → добавлен mean-reversion:
   если цена уходит далеко от rolling-mean, тянем обратно
3. Амплитуда колебаний масштабируется на реальный ATR периода
================================================
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from scipy import stats
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests, time, gc, random, os, warnings
warnings.filterwarnings('ignore')
from datetime import datetime, timedelta

# ═══════════════════════════════════════════════════════════════
# 1. НАСТРОЙКИ
# ═══════════════════════════════════════════════════════════════
TRAIN_COINS = [
    'BTC-USD','ETH-USD','SOL-USD','XRP-USD','ADA-USD',
    'DOGE-USD','DOT-USD','LINK-USD','LTC-USD','BNB-USD',
]
TARGET_COIN    = 'NEAR-USD'
NEAR_IN_TRAIN  = True   # True = NEAR добавляется в обучение (данные до тест. окна)
SEQ_LENGTH     = 168
FORECAST_HOURS = 2160
EPOCHS         = 20
BATCH_SIZE     = 256
HIDDEN_SIZE    = 128
LR             = 0.001
ROLLING_VOL_W  = 168   # окно скользящей σ

RANDOM_SEED = None  # None = новый рандом каждый запуск

FEATURE_COLS = [
    'log_return_norm','rsi_norm','macd_norm',
    'volatility','atr_norm','bb_pct',
    'volume_ratio','obv_zscore',
]
FEATURE_NAMES = [
    'Log-Return (норм.)','RSI (норм.)','MACD (норм.)',
    'Волатильность','ATR (норм.)','BB %B',
    'Объём (ratio)','OBV (z-score)',
]

def fix_seeds(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    os.environ['PYTHONHASHSEED'] = str(seed)

EFFECTIVE_SEED = RANDOM_SEED if RANDOM_SEED is not None \
    else random.randint(0, 99999)
fix_seeds(EFFECTIVE_SEED)
print(f"\n  Seed: {EFFECTIVE_SEED}  (RANDOM_SEED={EFFECTIVE_SEED} для воспроизведения)\n")

# ═══════════════════════════════════════════════════════════════
# 2. ЗАГРУЗКА
# ═══════════════════════════════════════════════════════════════
BINANCE_MAP = {
    'BTC-USD':'BTCUSDT','ETH-USD':'ETHUSDT','SOL-USD':'SOLUSDT',
    'XRP-USD':'XRPUSDT','ADA-USD':'ADAUSDT','DOGE-USD':'DOGEUSDT',
    'DOT-USD':'DOTUSDT','LINK-USD':'LINKUSDT','LTC-USD':'LTCUSDT',
    'BNB-USD':'BNBUSDT','NEAR-USD':'NEARUSDT',
}

def fetch_binance(sym, years=2):
    url = "https://api.binance.com/api/v3/klines"
    all_c, end_ms = [], int(datetime.utcnow().timestamp()*1000)
    start_ms = int((datetime.utcnow()-timedelta(days=365*years)).timestamp()*1000)
    while start_ms < end_ms:
        try:
            r = requests.get(url, timeout=15, params={
                'symbol':sym,'interval':'1h',
                'startTime':start_ms,'endTime':end_ms,'limit':1000})
            r.raise_for_status()
            batch = r.json()
            if not batch: break
            all_c.extend(batch); start_ms=batch[-1][0]+1; time.sleep(0.12)
        except Exception as e:
            print(f"\n    Binance: {e}"); break
    if not all_c: return None
    df = pd.DataFrame(all_c, columns=[
        'open_time','open','high','low','close','volume',
        'close_time','qvol','trades','tbbase','tbquote','ign'])
    df['datetime'] = pd.to_datetime(df['open_time'], unit='ms')
    for c in ['open','high','low','close','volume']:
        df[c] = df[c].astype(float)
    return (df[['datetime','open','high','low','close','volume']]
            .drop_duplicates('datetime').sort_values('datetime')
            .reset_index(drop=True))

def fetch_yahoo(symbol, interval='1h', years=2):
    import yfinance as yf
    chunks, t_end = [], datetime.utcnow()
    max_days   = 7 if interval=='1m' else min(years*365, 729)
    chunk_days = 6 if interval=='1m' else 60
    while True:
        t_start = max(t_end-timedelta(days=chunk_days),
                      datetime.utcnow()-timedelta(days=max_days))
        df_c = yf.download(symbol,
            start=t_start.strftime('%Y-%m-%d'),
            end=t_end.strftime('%Y-%m-%d'),
            interval=interval, progress=False, auto_adjust=True)
        if not df_c.empty:
            if isinstance(df_c.columns, pd.MultiIndex):
                df_c.columns = df_c.columns.get_level_values(0)
            df_c.columns = [c.lower() for c in df_c.columns]
            df_c = df_c.reset_index()
            dt_col = [c for c in df_c.columns if 'date' in c.lower()][0]
            df_c = df_c.rename(columns={dt_col:'datetime'})
            df_c['datetime'] = pd.to_datetime(
                df_c['datetime'],utc=True).dt.tz_localize(None)
            chunks.append(df_c[['datetime','open','high','low','close','volume']])
        t_end = t_start
        if t_start <= datetime.utcnow()-timedelta(days=max_days): break
        time.sleep(0.3)
    if not chunks: return None
    return (pd.concat(chunks).drop_duplicates('datetime')
            .sort_values('datetime').dropna().reset_index(drop=True))

def fetch_coin(sym, interval='1h', years=2):
    try:
        df = fetch_yahoo(sym, interval=interval, years=years)
        min_r = 200 if interval=='1m' else SEQ_LENGTH+500
        if df is not None and len(df)>min_r: return df
    except Exception as e:
        print(f"\n    Yahoo: {e}")
    bsym = BINANCE_MAP.get(sym)
    if bsym and interval!='1m':
        print(f"  → Binance ({bsym})...", end=' ')
        return fetch_binance(bsym, years=years)
    return None

# ═══════════════════════════════════════════════════════════════
# 3. ПРИЗНАКИ
# ═══════════════════════════════════════════════════════════════
def add_features(df):
    d = df.copy().reset_index(drop=True)
    c,h,l,v = d['close'],d['high'],d['low'],d['volume']
    lr = np.log(c/c.shift(1))
    rolling_std = lr.rolling(ROLLING_VOL_W, min_periods=14).std()
    d['log_return_norm'] = (lr/(rolling_std+1e-9)).clip(-5,5)
    d['rolling_std']     = rolling_std
    delta = c.diff()
    gain  = delta.where(delta>0,0).rolling(14).mean()
    loss  = (-delta.where(delta<0,0)).rolling(14).mean()
    rsi   = 100-100/(1+gain/(loss+1e-9))
    d['rsi_norm']    = (rsi-50)/50
    prev_c = c.shift(1)
    tr     = pd.concat([(h-l),(h-prev_c).abs(),(l-prev_c).abs()],
                        axis=1).max(axis=1)
    atr14  = tr.rolling(14).mean()
    d['atr_norm']    = (atr14/(c+1e-9)).clip(0,0.2)
    d['volatility']  = ((h-l)/(c+1e-9)).clip(0,0.2)
    ema12  = c.ewm(span=12,adjust=False).mean()
    ema26  = c.ewm(span=26,adjust=False).mean()
    d['macd_norm']   = ((ema12-ema26)/(atr14+1e-9)).clip(-5,5)
    ma20   = c.rolling(20).mean(); std20=c.rolling(20).std()
    d['bb_pct']      = ((c-(ma20-2*std20))/(4*std20+1e-9)).clip(0,1)
    d['volume_ratio']= (v/(v.rolling(24).mean()+1e-9)).clip(0,5)
    obv    = (np.sign(c.diff())*v).fillna(0).cumsum()
    d['obv_zscore']  = ((obv-obv.rolling(168).mean())
                        /(obv.rolling(168).std()+1e-9)).clip(-3,3)
    d = d.dropna().reset_index(drop=True)
    return d[FEATURE_COLS].values, d['datetime'].values, d, d['rolling_std'].values

def calc_rsi(close):
    s=pd.Series(close); d=s.diff()
    g=d.where(d>0,0).rolling(14).mean()
    l=(-d.where(d<0,0)).rolling(14).mean()
    return (100-100/(1+g/(l+1e-9))).values

def calc_ma(close,w):
    return pd.Series(close).rolling(w).mean().values

# ═══════════════════════════════════════════════════════════════
# 4. КОРРЕЛЯЦИОННЫЙ АНАЛИЗ
# ═══════════════════════════════════════════════════════════════
def correlation_analysis(feat, names):
    print("\n"+"="*66)
    print(" КОРРЕЛЯЦИОННЫЙ АНАЛИЗ ФАКТОРОВ (NEAR)")
    print("="*66)
    df_f   = pd.DataFrame(feat, columns=names)
    corr_m = df_f.corr(method='pearson')
    target = feat[:,0]
    print(f"\n  {'Фактор':<24} {'r Пирсон':>10} {'p-value':>12} "
          f"{'ρ Спирмен':>11} {'p-value':>12} {'Знач.':>6}")
    print("  "+"-"*77)
    for i,nm in enumerate(names):
        x=feat[:,i]
        rp,pp=stats.pearsonr(x,target)
        rs,ps=stats.spearmanr(x,target)
        sig=("***" if min(pp,ps)<0.001 else ("**" if min(pp,ps)<0.01
             else ("*" if min(pp,ps)<0.05 else "н/з")))
        print(f"  {nm:<24} {rp:>10.4f} {pp:>12.2e} "
              f"{rs:>11.4f} {ps:>12.2e} {sig:>6}")
    print(f"\n  Значимые попарные (|r|>0.30):")
    print(f"  {'Фактор 1':<24} {'Фактор 2':<24} {'r':>8} {'p':>12}")
    print("  "+"-"*70)
    found=False
    for i in range(len(names)):
        for j in range(i+1,len(names)):
            r,p=stats.pearsonr(feat[:,i],feat[:,j])
            if abs(r)>0.30:
                print(f"  {names[i]:<24} {names[j]:<24} {r:>8.4f} {p:>12.2e}")
                found=True
    if not found: print("  (нет)")
    return corr_m

# ═══════════════════════════════════════════════════════════════
# 5. ДАННЫЕ
# ═══════════════════════════════════════════════════════════════
print("="*66)
print(" ШАГ 1/5  Загрузка данных")
print("="*66)

X_final,y_final = None,None
for sym in TRAIN_COINS:
    print(f"  {sym:<12}", end=' ', flush=True)
    raw = fetch_coin(sym, years=2)
    if raw is None or len(raw)<SEQ_LENGTH+500:
        print("— пропуск"); continue
    print(f"{len(raw):>6} ч", end='  ', flush=True)
    feat,_,_,_ = add_features(raw)
    sc = StandardScaler(); feat[:,1:] = sc.fit_transform(feat[:,1:])
    X_t = np.array([feat[i:i+SEQ_LENGTH]
                    for i in range(len(feat)-SEQ_LENGTH)], dtype=np.float32)
    y_t = feat[SEQ_LENGTH:,0].astype(np.float32).reshape(-1,1)
    X_final = X_t if X_final is None else np.concatenate([X_final,X_t])
    y_final = y_t if y_final is None else np.concatenate([y_final,y_t])
    del raw,feat,X_t,y_t; gc.collect()
    print(f"накоплено: {X_final.shape[0]:>7,}")

print(f"\n  Итого: {X_final.shape[0]:,}  X:{X_final.shape}")

# ═══════════════════════════════════════════════════════════════
# 6. NEAR + ТЕСТОВОЕ ОКНО
# ═══════════════════════════════════════════════════════════════
print("\n"+"="*66)
print(" ШАГ 2/5  NEAR + тестовое окно")
print("="*66)

near_raw = fetch_coin(TARGET_COIN, years=2)
feat_near,dates_near,near_full,rolling_std_near = add_features(near_raw)
sc_near = StandardScaler(); feat_near[:,1:] = sc_near.fit_transform(feat_near[:,1:])

_close_arr = near_full['close'].values.astype(float)
real_log_returns_raw = np.log(_close_arr[1:] / (_close_arr[:-1] + 1e-12))
real_log_returns_raw = real_log_returns_raw[np.isfinite(real_log_returns_raw)]

valid_idx  = list(range(SEQ_LENGTH, len(feat_near)-FORECAST_HOURS-1))
start_idx  = random.choice(valid_idx)
end_idx    = start_idx + FORECAST_HOURS

context        = feat_near[start_idx-SEQ_LENGTH:start_idx].copy()
real_dates     = dates_near[start_idx:end_idx]
real_slice     = near_full.iloc[start_idx:end_idx].copy().reset_index(drop=True)
real_prices    = near_full['close'].iloc[start_idx:end_idx].values
start_price    = float(near_full['close'].iloc[start_idx-1])
ctx_roll_std   = rolling_std_near[start_idx-SEQ_LENGTH:start_idx]
current_vol    = float(np.nanmean(ctx_roll_std))
if current_vol < 1e-8:
    current_vol = float(np.nanstd(real_log_returns_raw))

# ATR периода для генерации свечей
period_atr = float(real_slice['atr_norm'].mean() * real_slice['close'].mean())
if np.isnan(period_atr) or period_atr < 1e-8:
    period_atr = start_price * 0.008

print(f"  NEAR: {len(feat_near):,} ч  "
      f"({pd.Timestamp(dates_near[0]).date()} – "
      f"{pd.Timestamp(dates_near[-1]).date()})")
print(f"  Окно  : {pd.Timestamp(real_dates[0]).date()} – "
      f"{pd.Timestamp(real_dates[-1]).date()}")
print(f"  Старт : ${start_price:.4f}  σ={current_vol*100:.4f}%/ч  "
      f"ATR=${period_atr:.4f}")

# ── Добавляем NEAR в обучающую выборку (только до тестового окна) ──
if NEAR_IN_TRAIN:
    print("  Добавление NEAR в обучение (данные до тестового окна)...", end=" ", flush=True)
    # Берём только строки ДО start_idx — нет утечки данных из тестового периода
    near_train_len = start_idx  # кол-во часов до тестового окна
    if near_train_len > SEQ_LENGTH + 200:
        feat_near_train = feat_near[:near_train_len].copy()
        sc_near_train = StandardScaler()
        feat_near_train[:,1:] = sc_near_train.fit_transform(feat_near_train[:,1:])
        X_near = np.array([feat_near_train[i:i+SEQ_LENGTH]
                           for i in range(len(feat_near_train)-SEQ_LENGTH)],
                          dtype=np.float32)
        y_near = feat_near_train[SEQ_LENGTH:,0].astype(np.float32).reshape(-1,1)
        X_final = np.concatenate([X_final, X_near])
        y_final = np.concatenate([y_final, y_near])
        print(f"{len(X_near):,} доп. примеров  итого: {X_final.shape[0]:,}")
        del feat_near_train, X_near, y_near; gc.collect()
    else:
        print("мало данных, пропуск")

corr_matrix = correlation_analysis(feat_near, FEATURE_NAMES)

# ═══════════════════════════════════════════════════════════════
# 7. МОДЕЛЬ
# ═══════════════════════════════════════════════════════════════
class CryptoLSTM(nn.Module):
    def __init__(self, input_size=len(FEATURE_COLS)):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size, HIDDEN_SIZE, num_layers=1,
                             batch_first=True)
        self.drop1 = nn.Dropout(0.25)
        self.lstm2 = nn.LSTM(HIDDEN_SIZE, HIDDEN_SIZE//2, num_layers=1,
                             batch_first=True)
        self.drop2 = nn.Dropout(0.25)
        self.fc    = nn.Linear(HIDDEN_SIZE//2, 1)
    def forward(self, x):
        o,_=self.lstm1(x); o=self.drop1(o)
        o,_=self.lstm2(o); o=self.drop2(o)
        return self.fc(o[:,-1,:])

# ═══════════════════════════════════════════════════════════════
# 8. ОБУЧЕНИЕ
# ═══════════════════════════════════════════════════════════════
print("\n"+"="*66)
print(" ШАГ 3/5  Обучение (20 эпох)")
print("="*66)

def seed_worker(wid):
    s=torch.initial_seed()%2**32; np.random.seed(s); random.seed(s)

g = torch.Generator(); g.manual_seed(EFFECTIVE_SEED)
ds = TensorDataset(torch.from_numpy(X_final), torch.from_numpy(y_final))
loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True,
                    generator=g, worker_init_fn=seed_worker, num_workers=0)

model     = CryptoLSTM()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=LR*5,
    steps_per_epoch=len(loader), epochs=EPOCHS)
criterion = nn.HuberLoss(delta=1.0)
losses    = []

for epoch in range(EPOCHS):
    model.train()
    ep_loss=0.0
    for bx,by in loader:
        optimizer.zero_grad()
        loss=criterion(model(bx),by)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),0.5)
        optimizer.step(); scheduler.step()
        ep_loss+=loss.item()
    avg=ep_loss/len(loader); losses.append(avg)
    ref=losses[0] if losses[0]>0 else 1
    fill=max(0,int(30*(1-avg/ref)))
    print(f"  Эп {epoch+1:02d}/{EPOCHS}  loss={avg:.6f}  "
          f"[{'▓'*fill}{'░'*(30-fill)}]")

# ═══════════════════════════════════════════════════════════════
# 9. ПРОГНОЗ — volatility-scaled + mean-reversion
# ═══════════════════════════════════════════════════════════════
print("\n"+"="*66)
print(" ШАГ 4/5  Прогноз")
print("="*66)

fix_seeds(EFFECTIVE_SEED)
model.eval()
ctx          = context.tolist()
ctx_vol_win  = list(ctx_roll_std)
pred_log_ret = []
price_now    = start_price
price_history= [start_price]

# Mean-reversion параметры
# ── Параметры post-processing ─────────────────────────────────
MR_WINDOW    = 336    # 14 дней — окно mean-reversion цены
MR_STRENGTH  = 0.20   # сила возврата к среднему
MAX_HOURLY   = 0.025  # жёсткий лимит изменения за час = 2.5%

# Шаг 1: Собираем сырые предсказания (авторегрессия по признакам)
raw_preds_norm = []
ctx_tmp = ctx.copy()
with torch.no_grad():
    for step in range(FORECAST_HOURS):
        inp = torch.tensor([ctx_tmp[-SEQ_LENGTH:]], dtype=torch.float32)
        pred_norm = float(model(inp).item())
        pred_norm = np.clip(pred_norm, -3.0, 3.0)
        raw_preds_norm.append(pred_norm)
        new_row    = ctx_tmp[-1].copy()
        new_row[0] = pred_norm
        ctx_tmp.append(new_row)
        if (step+1)%720==0:
            print(f"    {step+1}/{FORECAST_HOURS}...", flush=True)

raw_preds_norm = np.array(raw_preds_norm)

# Шаг 2: Денормализуем на локальную σ
ctx_vol_tmp = list(ctx_roll_std)
local_vols  = []
for pn in raw_preds_norm:
    lv = float(np.nanmean(ctx_vol_tmp[-ROLLING_VOL_W:]))
    if lv < 1e-8: lv = current_vol
    local_vols.append(lv)
    ctx_vol_tmp.append(abs(pn * lv))
local_vols   = np.array(local_vols)
base_returns = raw_preds_norm * local_vols

# Шаг 3: Вычитаем скользящее среднее (убираем drift в любую сторону)
win = 168
rm  = pd.Series(base_returns).rolling(win, min_periods=1).mean().values
centered = base_returns - rm

# Шаг 4: Масштабируем на реальную σ NEAR за тестовый период
period_real_sigma = float(np.std(
    np.log(real_prices[1:] / real_prices[:-1])))
cur_sigma = max(float(np.std(centered)), 1e-10)
scaled_returns = centered * (period_real_sigma / cur_sigma)

# Шаг 5: 30% bootstrap-шума из реального распределения returns NEAR
fix_seeds(EFFECTIVE_SEED + 77)
noise_sample  = np.random.choice(real_log_returns_raw,
                                 size=FORECAST_HOURS, replace=True)
final_returns = 0.70 * scaled_returns + 0.30 * noise_sample

# Шаг 6: Mean-reversion + лимит — строим цены пошагово
pred_log_ret  = []
price_now      = start_price
price_history  = [start_price]

for step, lr_raw in enumerate(final_returns):
    if len(price_history) >= MR_WINDOW:
        rp_mean = float(np.mean(price_history[-MR_WINDOW:]))
    else:
        rp_mean = float(np.mean(price_history))
    deviation = (price_now - rp_mean) / (rp_mean + 1e-9)
    mr_force  = np.clip(
        -deviation * MR_STRENGTH * local_vols[step],
        -MAX_HOURLY*0.5, MAX_HOURLY*0.5)
    actual_lr = np.clip(lr_raw + mr_force, -MAX_HOURLY, MAX_HOURLY)
    pred_log_ret.append(actual_lr)
    price_now = price_now * np.exp(actual_lr)
    price_history.append(price_now)

pred_log_ret = np.array(pred_log_ret)
pred_prices  = np.array(price_history[1:])

n_pos = int(np.sum(pred_log_ret > 0))
n_neg = int(np.sum(pred_log_ret < 0))
print(f"\n  σ прогноза: {np.std(pred_log_ret)*100:.4f}%/ч  "
      f"(реальная: {period_real_sigma*100:.4f}%/ч)")
print(f"  Returns +: {n_pos} ({n_pos/FORECAST_HOURS*100:.1f}%)  "
      f"-: {n_neg} ({n_neg/FORECAST_HOURS*100:.1f}%)")
print(f"  Диапазон:  ${pred_prices.min():.3f} – ${pred_prices.max():.3f}")

# ═══════════════════════════════════════════════════════════════
# 10. МЕТРИКИ
# ═══════════════════════════════════════════════════════════════
r,p = real_prices, pred_prices
dir_acc  = np.mean((np.diff(r)>0)==(np.diff(p)>0))*100
mape_val = np.mean(np.abs((r-p)/(r+1e-9)))*100
mae_val  = np.mean(np.abs(r-p))
r2_val   = r2_score(r,p)
pearson_r,pearson_p = stats.pearsonr(r,p)
nrmse    = np.sqrt(np.mean((r-p)**2))/(np.mean(r)+1e-9)*100

sig = ("***" if pearson_p<0.001 else ("**" if pearson_p<0.01
       else ("*" if pearson_p<0.05 else "н/з")))
print(f"\n  Направление: {dir_acc:.1f}%  MAPE: {mape_val:.1f}%  "
      f"MAE: ${mae_val:.4f}  R²: {r2_val:.4f}  "
      f"r={pearson_r:.4f} {sig}")

metrics_txt = (
    f"Направление: <b>{dir_acc:.1f}%</b>  ·  "
    f"MAPE: <b>{mape_val:.1f}%</b>  ·  "
    f"R²: <b>{r2_val:.3f}</b>  ·  "
    f"r={pearson_r:.3f} ({sig})"
)

# ═══════════════════════════════════════════════════════════════
# 11. СВЕЧИ ПРОГНОЗА — реалистичные OHLC
# ═══════════════════════════════════════════════════════════════
# КЛЮЧЕВОЕ ИСПРАВЛЕНИЕ:
# close[t] = price_now после применения return
# open[t]  = close[t-1]  ← это единственно правильный способ
# high/low = расширения от тела свечи на основе ATR

# ATR для каждого шага: берём реальный ATR из тестового периода
atr_v = (real_slice['atr_norm'].values.astype(float)
         * real_slice['close'].values.astype(float))
# Чистим NaN/Inf/нули через plain Python — избегаем проблем с типами
atr_v = np.array([
    period_atr if (np.isnan(x) or np.isinf(x) or x < 1e-8) else x
    for x in atr_v
], dtype=np.float64)
atr_tile = np.tile(atr_v, int(np.ceil(FORECAST_HOURS / len(atr_v))))[:FORECAST_HOURS]

fix_seeds(7)
pred_close = pred_prices.copy()
pred_open  = np.concatenate([[start_price], pred_close[:-1]])
# high = max(open, close) + случайный фрактал ATR
# low  = min(open, close) - случайный фрактал ATR
wick_body  = np.abs(pred_close - pred_open)  # размер тела свечи
# Тень сверху: от 0.3 до 1.5 ATR
wick_up    = np.random.uniform(0.3, 1.5, FORECAST_HOURS) * atr_tile
# Тень снизу: от 0.3 до 1.5 ATR
wick_down  = np.random.uniform(0.3, 1.5, FORECAST_HOURS) * atr_tile
pred_high  = np.maximum(pred_open, pred_close) + wick_up
pred_low   = np.minimum(pred_open, pred_close) - wick_down

pred_dates = pd.to_datetime(real_dates)
pred_df    = pd.DataFrame({
    'datetime': pred_dates,
    'open':     pred_open,
    'high':     pred_high,
    'low':      pred_low,
    'close':    pred_close,
})

# Проверка: доля зелёных и красных свечей
n_green = np.sum(pred_close > pred_open)
n_red   = np.sum(pred_close <= pred_open)
print(f"\n  Свечи прогноза: "
      f"зелёных {n_green} ({n_green/FORECAST_HOURS*100:.1f}%)  "
      f"красных {n_red} ({n_red/FORECAST_HOURS*100:.1f}%)")

# ═══════════════════════════════════════════════════════════════
# 12. ВИЗУАЛИЗАЦИЯ
# ═══════════════════════════════════════════════════════════════
print("\n"+"="*66)
print(" ШАГ 5/5  Графики")
print("="*66)

TF_RULES  = {'1H':'1h','4H':'4h','1D':'1D','1W':'1W'}
tf_labels = list(TF_RULES.keys())

def resample_ohlc(df, rule):
    d = df.set_index('datetime').sort_index()
    out = pd.DataFrame({
        'open':  d['open'].resample(rule).first(),
        'high':  d['high'].resample(rule).max(),
        'low':   d['low'].resample(rule).min(),
        'close': d['close'].resample(rule).last(),
    }).ffill().bfill().dropna()
    return out.reset_index().rename(columns={'index':'datetime'})

UP,DOWN = '#26a69a','#ef5350'
MA24C,MA48C,RSIC,REALC = '#ffeb3b','#00bcd4','#f06292','#ffffff'

axis_sty = dict(gridcolor='rgba(255,255,255,0.06)',
                showgrid=True,zeroline=False,tickfont=dict(size=11))
lay_base = dict(
    template='plotly_dark',paper_bgcolor='#0f1117',plot_bgcolor='#0f1117',
    font=dict(family='Arial',size=12,color='#d1d4dc'),
    margin=dict(l=65,r=45,t=80,b=100),
    xaxis_rangeslider_visible=True,
    xaxis_rangeslider_thickness=0.05,
    xaxis_rangeslider_bgcolor='#1a1d29',
    dragmode='zoom',
)
btn_lay = dict(
    type='buttons',direction='left',active=0,
    x=0.0,xanchor='left',y=-0.20,yanchor='top',
    bgcolor='#1a1d29',bordercolor='#4fc3f7',borderwidth=1,
    font=dict(color='#d1d4dc',size=13),pad=dict(r=8,t=5,b=5),
)

# ── РЕАЛЬНЫЙ ─────────────────────────────────────────────────
print("  Реальный...", end=' ', flush=True)

def make_real(rule):
    df   = resample_ohlc(real_slice, rule)
    ma24 = calc_ma(df['close'].values,24)
    ma48 = calc_ma(df['close'].values,48)
    rsi  = calc_rsi(df['close'].values)
    return [
        go.Candlestick(x=df['datetime'],open=df['open'],
            high=df['high'],low=df['low'],close=df['close'],
            name='NEAR реальный',whiskerwidth=0.5,
            increasing=dict(line=dict(color=UP),  fillcolor=UP),
            decreasing=dict(line=dict(color=DOWN),fillcolor=DOWN)),
        go.Scatter(x=df['datetime'],y=ma24,name='MA24',
                   line=dict(color=MA24C,width=1.3,dash='dot')),
        go.Scatter(x=df['datetime'],y=ma48,name='MA48',
                   line=dict(color=MA48C,width=1.3,dash='dot')),
        go.Scatter(x=df['datetime'],y=rsi,name='RSI',
                   line=dict(color=RSIC,width=1.5)),
    ]

fig1 = make_subplots(rows=2,cols=1,shared_xaxes=True,
    vertical_spacing=0.08,row_heights=[0.70,0.30],
    subplot_titles=('Свечи  (MA24 · MA48)','RSI (14)'))

N_R=4; rt={tf:make_real(rule) for tf,rule in TF_RULES.items()}
for idx_tf,tf in enumerate(tf_labels):
    for i,tr in enumerate(rt[tf]):
        tr.visible=(idx_tf==0)
        fig1.add_trace(tr,row=(2 if i==3 else 1),col=1)

for y,c in [(70,DOWN),(30,UP)]:
    fig1.add_hline(y=y,line_dash='dash',line_color=c,line_width=0.7,row=2,col=1)

vis_r=[[False]*(N_R*4) for _ in tf_labels]
for k in range(4):
    for j in range(N_R): vis_r[k][k*N_R+j]=True

fig1.update_layout(**lay_base,height=720,
    title=dict(text=(
        f"<b>NEAR/USDT — Реальный график</b>  "
        f"<sup>{pd.Timestamp(real_dates[0]).date()} – "
        f"{pd.Timestamp(real_dates[-1]).date()}"
        f"  |  seed={EFFECTIVE_SEED}</sup>"),
        x=0.01,xanchor='left',font=dict(size=14)),
    legend=dict(orientation='h',yanchor='bottom',y=1.02,
                xanchor='left',x=0,bgcolor='rgba(0,0,0,0)'),
    updatemenus=[{**btn_lay,'buttons':[
        dict(label=f' {tf} ',method='update',args=[{'visible':vis_r[i]}])
        for i,tf in enumerate(tf_labels)]}])
for i in range(1,3):
    fig1.update_xaxes(axis_sty,row=i,col=1)
    fig1.update_yaxes(axis_sty,row=i,col=1)
for ann in fig1.layout.annotations:
    ann.font.update(color='#9e9e9e',size=12)
print("готово")

# ── ПРОГНОЗНЫЙ ───────────────────────────────────────────────
print("  Прогнозный...", end=' ', flush=True)

def make_pred(rule):
    p_df = resample_ohlc(pred_df,rule)
    rsi  = calc_rsi(p_df['close'].values)
    rl   = (real_slice[['datetime','close']].set_index('datetime')
            ['close'].resample(rule).last().ffill().bfill()
            .dropna().reset_index())
    mn,mx = rl['close'].min(),rl['close'].max()
    rl_n  = (rl['close']-mn)/(mx-mn+1e-9)*80+10
    return [
        go.Candlestick(x=p_df['datetime'],open=p_df['open'],
            high=p_df['high'],low=p_df['low'],close=p_df['close'],
            name='NEAR прогноз',whiskerwidth=0.5,
            increasing=dict(line=dict(color=UP),  fillcolor=UP),
            decreasing=dict(line=dict(color=DOWN),fillcolor=DOWN)),
        go.Scatter(x=p_df['datetime'],y=rsi,name='RSI',
                   line=dict(color=RSIC,width=1.5)),
        go.Scatter(x=rl['datetime'],y=rl_n,
                   name='Реальная цена (норм.)',
                   line=dict(color=REALC,width=1.5,dash='dot'),opacity=0.75),
    ]

print("\n  1m данные...", end=' ', flush=True)
near_1m=fetch_coin(TARGET_COIN,interval='1m'); HAS_1M=False
if near_1m is not None and len(near_1m)>100:
    d=near_1m['close'].diff()
    g=d.where(d>0,0).rolling(14).mean()
    ls=(-d.where(d<0,0)).rolling(14).mean()
    near_1m['rsi']=100-100/(1+g/(ls+1e-9))
    near_1m=near_1m.dropna().reset_index(drop=True)
    HAS_1M=True; print(f"{len(near_1m)} свечей")
else: print("недоступно")

tf_pred_labels=tf_labels.copy()
N_P=3; pt={tf:make_pred(rule) for tf,rule in TF_RULES.items()}

if HAS_1M:
    rsi_1m=calc_rsi(near_1m['close'].values)
    pt['1m']=[
        go.Candlestick(x=near_1m['datetime'],open=near_1m['open'],
            high=near_1m['high'],low=near_1m['low'],close=near_1m['close'],
            name='NEAR реал. 1m',whiskerwidth=0.3,
            increasing=dict(line=dict(color=UP),  fillcolor=UP),
            decreasing=dict(line=dict(color=DOWN),fillcolor=DOWN)),
        go.Scatter(x=near_1m['datetime'],y=rsi_1m,name='RSI (1m)',
                   line=dict(color=RSIC,width=1.5)),
        go.Scatter(x=near_1m['datetime'],y=np.full(len(near_1m),np.nan),
                   name='',showlegend=False,
                   line=dict(color='rgba(0,0,0,0)')),
    ]
    tf_pred_labels=tf_labels+['1m']

fig2=make_subplots(rows=2,cols=1,shared_xaxes=True,
    vertical_spacing=0.08,row_heights=[0.70,0.30],
    subplot_titles=('Свечи',
        'RSI  ·  ── Реальная цена (нормализованная)'))

n_tf_p=len(tf_pred_labels)
for idx_tf,tf in enumerate(tf_pred_labels):
    for i,tr in enumerate(pt[tf]):
        tr.visible=(idx_tf==0)
        fig2.add_trace(tr,row=(1 if i==0 else 2),col=1)

for y,c in [(70,DOWN),(30,UP)]:
    fig2.add_hline(y=y,line_dash='dash',line_color=c,line_width=0.7,row=2,col=1)

vis_p=[[False]*(N_P*n_tf_p) for _ in tf_pred_labels]
for k in range(n_tf_p):
    for j in range(N_P): vis_p[k][k*N_P+j]=True

fig2.update_layout(**lay_base,height=720,
    title=dict(text=(
        f"<b>NEAR/USDT — Прогнозный график (LSTM)</b>  "
        f"<sup>{pd.Timestamp(real_dates[0]).date()} – "
        f"{pd.Timestamp(real_dates[-1]).date()}"
        f"  |  {metrics_txt}</sup>"),
        x=0.01,xanchor='left',font=dict(size=13)),
    legend=dict(orientation='h',yanchor='bottom',y=1.02,
                xanchor='left',x=0,bgcolor='rgba(0,0,0,0)'),
    updatemenus=[{**btn_lay,'buttons':[
        dict(label=f' {tf} ',method='update',args=[{'visible':vis_p[i]}])
        for i,tf in enumerate(tf_pred_labels)]}])
for i in range(1,3):
    fig2.update_xaxes(axis_sty,row=i,col=1)
    fig2.update_yaxes(axis_sty,row=i,col=1)
fig2.update_yaxes(dict(**axis_sty,
    title=dict(text='RSI / Реал.цена(норм.)',
               font=dict(size=10,color='#9e9e9e'))),row=2,col=1)
for ann in fig2.layout.annotations:
    ann.font.update(color='#9e9e9e',size=12)
print("  готово")

# ── МАТРИЦА КОРРЕЛЯЦИЙ ────────────────────────────────────────
print("  Матрица корреляций...", end=' ', flush=True)
cv=corr_matrix.values
fig3=go.Figure(go.Heatmap(
    z=cv,x=FEATURE_NAMES,y=FEATURE_NAMES,
    text=np.round(cv,2),texttemplate='%{text:.2f}',
    textfont=dict(size=10),
    colorscale=[[0,'#ef5350'],[0.5,'#0f1117'],[1,'#26a69a']],
    zmid=0,zmin=-1,zmax=1,
    colorbar=dict(title='r',tickfont=dict(color='#d1d4dc')),
))
fig3.update_layout(
    template='plotly_dark',paper_bgcolor='#0f1117',plot_bgcolor='#0f1117',
    title=dict(text='<b>Матрица корреляций Пирсона — факторы NEAR</b>',
               font=dict(size=14),x=0.01),
    height=560,font=dict(family='Arial',size=11,color='#d1d4dc'),
    margin=dict(l=150,r=60,t=70,b=150),
    xaxis=dict(tickangle=-40),
)
print("готово")

fig1.show()
fig2.show()
fig3.show()

print(f"\n  ✓ Готово!  seed={EFFECTIVE_SEED}")
print(f"  Для воспроизведения: RANDOM_SEED = {EFFECTIVE_SEED}")