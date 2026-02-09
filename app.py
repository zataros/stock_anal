import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.fft import rfft, rfftfreq, irfft
from scipy.stats import entropy, linregress, percentileofscore
from sklearn.mixture import GaussianMixture
import os
import sqlite3
from datetime import datetime, timedelta
import time
import requests
import io
import re

# --- 페이지 설정 ---
st.set_page_config(layout="wide", page_title="Global Quant: Trinity Ultimate")

# --- 스타일 설정 ---
st.markdown("""
    <style>
    .big-font { font-size:20px !important; font-weight: bold; }
    .stAlert { border-radius: 10px; }
    .detail-box { background-color: #262730; padding: 15px; border-radius: 5px; margin-bottom: 10px; border-left: 5px solid #ff4b4b; }
    .stock-header { font-size: 40px; font-weight: 700; margin-bottom: 10px; }
    .price-info { font-size: 30px; font-weight: 600; margin-bottom: 20px; }
    .ai-outlook { font-size: 24px; font-weight: normal; color: #cccccc; margin-top: -10px; margin-bottom: 30px; }
    div.stButton > button { border-radius: 5px; width: 100%; height: 45px; }
    button[key^="del_"] { color: #ff4b4b !important; border-color: #ff4b4b !important; }
    .metric-label { font-size: 22px !important; font-weight: bold; color: #ffffff; margin-bottom: 5px; }
    .metric-value { font-size: 18px !important; color: #00FF00; font-weight: normal; }
    .row-text { font-size: 16px; padding-top: 12px; }
    .tis-table { width: 100%; border-collapse: collapse; font-size: 14px; background-color: #1e1e1e; border-radius: 5px; overflow: hidden; margin-bottom: 10px; }
    .tis-table th, .tis-table td { border: 1px solid #444; padding: 8px; text-align: center; vertical-align: middle; }
    .tis-table th { background-color: #333; color: #ffd700; font-weight: bold; }
    .attention-card { background-color: #1e1e1e; padding: 20px; border-radius: 10px; border: 1px solid #444; margin-bottom: 10px; }
    .guide-box { background-color: #161b22; padding: 20px; border-radius: 10px; border-left: 5px solid #ffd700; margin-bottom: 30px; border-right: 1px solid #444; border-top: 1px solid #444; border-bottom: 1px solid #444; }
    .tis-display { background-color: #262730; padding: 5px 10px; border-radius: 5px; color: #ffd700; font-weight: bold; border: 1px solid #ffd700; display: inline-block; margin-top: 5px; }
    </style>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------
# 1. Ultimate Math Engine
# ---------------------------------------------------------

def ricker_wavelet(points, a):
    A = 2 / (np.sqrt(3 * a) * (np.pi**0.25))
    wsq = a**2
    vec = np.arange(0, points) - (points - 1.0) / 2
    xsq = vec**2
    mod = (1 - xsq / wsq)
    gauss = np.exp(-xsq / (2 * wsq))
    return A * mod * gauss

def calculate_wavelet_shock(data, widths=np.arange(1, 11)):
    try:
        shock_matrix = []
        for width in widths:
            wavelet = ricker_wavelet(min(len(data), 50), width)
            convolved = np.convolve(data, wavelet, mode='same')
            shock_matrix.append(np.abs(convolved))
        return np.mean(shock_matrix, axis=0)
    except:
        return np.zeros(len(data))

def calculate_hurst(series, lags=range(10, 50)):
    tau = []; lagvec = []
    try:
        ts = np.array(series)
        for lag in lags:
            if len(ts) < lag: break
            n_chunks = len(ts) // lag
            chunks = np.array_split(ts[:n_chunks * lag], n_chunks)
            rs_values = [ (np.max(np.cumsum(c - np.mean(c))) - np.min(np.cumsum(c - np.mean(c)))) / np.std(c) for c in chunks if np.std(c) > 0]
            if rs_values: tau.append(np.mean(rs_values)); lagvec.append(lag)
        if len(lagvec) < 2: return 0.5
        return np.polyfit(np.log(lagvec), np.log(tau), 1)[0]
    except:
        return 0.5

def calculate_lyapunov(data):
    try:
        x = np.array(data); n = len(x)
        if n < 50: return 0
        divergence = []
        for i in range(1, min(n//2, 20)):
            diff = np.abs(x[i:] - x[:-i])
            diff = diff[diff > 1e-10] 
            if len(diff) > 0: 
                divergence.append(np.mean(np.log(diff)) / i)
        return np.mean(divergence) if divergence else 0
    except:
        return 0

def get_polynomial_fourier_projection(data, forecast_days=20, n_harmonics=10, poly_degree=1):
    n = len(data); t = np.arange(n)
    coeffs = np.polyfit(t, data, poly_degree)
    detrended = data - np.polyval(coeffs, t)
    yf_fft = rfft(detrended); xf_fft = rfftfreq(n, 1.0)
    indices = np.argsort(np.abs(yf_fft))[-n_harmonics:]
    t_future = np.arange(n + forecast_days); restored_sig = np.zeros(len(t_future))
    for idx in indices:
        val = yf_fft[idx]; amp = np.abs(val) / n; phase = np.angle(val); freq = xf_fft[idx] * 2 * np.pi
        if idx == 0: restored_sig += val.real / n
        else: restored_sig += 2 * amp * np.cos(freq * t_future + phase)
    full_model = restored_sig + np.polyval(coeffs, t_future)
    anchored_prediction = np.maximum(full_model + (data[-1] - full_model[n-1]), 0)
    return anchored_prediction[n:], coeffs

def get_trinity_metrics(hist):
    df = hist.copy(); today_dt = pd.Timestamp.now().normalize()
    df = df[df.index >= today_dt - pd.DateOffset(years=2)].copy()
    if len(df) < 150: return None, None, None, None, None
    
    df['Log_Ret'] = np.log(df['Close'] / df['Close'].shift(1))
    df['SMA_10'] = df['Close'].rolling(window=10).mean()
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df = df.dropna()
    
    norm_series = (df['Close'] / df['Close'].iloc[0]) * 1000
    
    future_fourier, trend_coeffs = get_polynomial_fourier_projection(df['Close'].values, 20, 8, 1)
    
    window = 20; entropy_list = [np.nan] * window
    for i in range(window, len(df)):
        hist_data, _ = np.histogram(df['Log_Ret'].iloc[i-window:i], bins=15, density=True)
        hist_data = hist_data[hist_data > 0]
        entropy_list.append(entropy(hist_data))
    df['Entropy'] = entropy_list + [np.nan] * (len(df) - len(entropy_list))
    
    hurst_list = [0.5] * 50
    for i in range(50, len(df)):
        if i % 10 == 0: hurst_list.append(calculate_hurst(df['Close'].iloc[i-50:i]))
        else: hurst_list.append(hurst_list[-1])
    df['Hurst'] = hurst_list + [np.nan] * (len(df) - len(hurst_list))
    
    try:
        gmm = GaussianMixture(n_components=3, random_state=42).fit(df[['Log_Ret']])
        sorted_idx = np.argsort([df['Log_Ret'][gmm.predict(df[['Log_Ret']])==i].mean() for i in range(3)])[::-1]
        mapping = {old: new for new, old in enumerate(sorted_idx)}
        df['Regime'] = [mapping[s] for s in gmm.predict(df[['Log_Ret']])]
        regime_label = {0: '상승', 1: '횡보', 2: '하락'}[df['Regime'].iloc[-1]]
    except:
        df['Regime'] = 1; regime_label = "횡보"

    chaos_list = [0] * 60
    for i in range(60, len(df)):
        if i % 10 == 0: chaos_list.append(calculate_lyapunov(norm_series.iloc[max(0, i-50):i].values))
        else: chaos_list.append(chaos_list[-1])
    df['Chaos'] = chaos_list + [np.nan] * (len(df) - len(chaos_list))
    df['Shock'] = calculate_wavelet_shock(df['Close'].values)
    
    yf_fft = rfft(df['Close'].values); yf_fft[int(len(df) * 0.1):] = 0
    return df, irfft(yf_fft, n=len(df)), future_fourier, regime_label, [df['Log_Ret'].std()]

# ---------------------------------------------------------
# 2. Database System & Helper Functions
# ---------------------------------------------------------

DB_FILE = "stocks.db"
WATCHLIST_FILE = "watchlist.xlsx"

def init_db():
    conn = sqlite3.connect(DB_FILE); c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS stock_history (ticker TEXT, date TEXT, open REAL, high REAL, low REAL, close REAL, volume INTEGER, PRIMARY KEY (ticker, date))''')
    c.execute('''CREATE TABLE IF NOT EXISTS analysis_cache_v9 (ticker TEXT PRIMARY KEY, last_price REAL, predicted_return REAL, entropy REAL, shock REAL, regime TEXT, chaos REAL, updated_at TEXT)''')
    conn.commit(); conn.close()

def load_market_db(filename):
    if not os.path.exists(filename): return pd.DataFrame()
    try:
        df = pd.read_excel(filename, dtype={'Code': str})
        df['Name'] = df['Name'].astype(str)
        return df
    except: return pd.DataFrame()

def update_krx_all_db(filename):
    all_rows = []
    success_source = "KRX KIND"
    
    try:
        url_kind = 'http://kind.krx.co.kr/corpgeneral/corpList.do?method=download&searchType=13'
        res_kind = requests.get(url_kind)
        res_kind.encoding = 'euc-kr' 
        df_kind = pd.read_html(res_kind.text, header=0)[0]
        
        df_kind['종목코드'] = df_kind['종목코드'].astype(str).str.zfill(6)
        df_final = df_kind[['종목코드', '회사명']].copy()
        df_final.columns = ['Code', 'Name']
        df_final.sort_values(by='Name', inplace=True)
        df_final.to_excel(filename, index=False)
        
        return True, f"KRX 전체 종목 {len(df_final)}개 로드 완료 (삼성전자, 하이닉스 등 포함)"
        
    except Exception as e:
        return False, f"KRX KIND 접속 및 다운로드 실패: {str(e)}"

def update_us_db(market_url, filename):
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(market_url, headers=headers); response.raise_for_status()
        df_list = pd.read_html(io.StringIO(response.text))
        
        target_df = None
        for t in df_list:
            cols = [str(c).lower() for c in t.columns]
            if any('symbol' in x for x in cols): target_df = t; break
            if any('ticker' in x for x in cols): target_df = t; break
            
        if target_df is None: return False, "테이블을 찾을 수 없음"
        
        c_map = {c: c for c in target_df.columns}
        for c in target_df.columns:
            cl = str(c).lower()
            if 'symbol' in cl or 'ticker' in cl: c_map[c] = 'Code'
            elif 'security' in cl or 'company' in cl: c_map[c] = 'Name'
            
        df = target_df.rename(columns=c_map)
        if 'Name' not in df.columns: df['Name'] = df['Code']
        
        df = df[['Code', 'Name']]
        df['Code'] = df['Code'].str.replace('.', '-', regex=False)
        
        df.to_excel(filename, index=False)
        return True, len(df)
    except Exception as e:
        return False, str(e)

def get_last_date(ticker):
    conn = sqlite3.connect(DB_FILE); c = conn.cursor()
    try:
        c.execute("SELECT MAX(date) FROM stock_history WHERE ticker = ?", (ticker,))
        res = c.fetchone()[0]
    except: res = None
    conn.close(); return res

def save_to_db(ticker, df):
    if df.empty: return
    conn = sqlite3.connect(DB_FILE); c = conn.cursor(); data = df.reset_index(); data['Date'] = data['Date'].dt.strftime('%Y-%m-%d')
    rows = [(ticker, r['Date'], r['Open'], r['High'], r['Low'], r['Close'], r['Volume']) for _, r in data.iterrows()]
    c.executemany("INSERT OR IGNORE INTO stock_history VALUES (?,?,?,?,?,?,?)", rows); conn.commit(); conn.close()

def cache_analysis_result(ticker, price, pred_ret, entropy, shock, regime, chaos):
    init_db(); conn = sqlite3.connect(DB_FILE); c = conn.cursor(); now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    c.execute('''INSERT OR REPLACE INTO analysis_cache_v9 VALUES (?, ?, ?, ?, ?, ?, ?, ?)''', (ticker, price, pred_ret, entropy, shock, regime, chaos, now))
    conn.commit(); conn.close()

def get_valid_cache(ticker):
    init_db(); conn = sqlite3.connect(DB_FILE); c = conn.cursor(); today_str = datetime.now().strftime('%Y-%m-%d')
    c.execute("SELECT * FROM analysis_cache_v9 WHERE ticker = ? AND updated_at LIKE ?", (ticker, f"{today_str}%"))
    row = c.fetchone(); conn.close()
    if row: return {'ticker': row[0], 'price': row[1], 'pred_ret': row[2], 'entropy': row[3], 'shock': row[4], 'regime': row[5], 'chaos': row[6]}
    return None

def manage_watchlist(action, ticker=None, name=None):
    if not os.path.exists(WATCHLIST_FILE):
        df = pd.DataFrame(columns=['Code', 'Name', 'Added_Date'])
        df.to_excel(WATCHLIST_FILE, index=False)
    
    df = pd.read_excel(WATCHLIST_FILE, dtype={'Code': str})
    
    if action == 'add' and ticker:
        str_ticker = str(ticker).strip()
        if str_ticker not in df['Code'].values:
            new_row = {'Code': str_ticker, 'Name': name if name else str_ticker, 'Added_Date': datetime.now().strftime('%Y-%m-%d')}
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
            df.to_excel(WATCHLIST_FILE, index=False)
    
    elif action == 'delete' and ticker:
        str_ticker = str(ticker).strip()
        df = df[df['Code'] != str_ticker]
        df.to_excel(WATCHLIST_FILE, index=False)
        
    elif action == 'get':
        return list(zip(df['Code'], df['Name'], df['Added_Date']))
        
    return []

def load_data_smart(ticker):
    init_db()
    today = datetime.now().date()
    last_date_str = get_last_date(ticker)
    
    if last_date_str is None or datetime.strptime(last_date_str, '%Y-%m-%d').date() < today - timedelta(days=1):
        try:
            start = (today - timedelta(days=750))
            ticker_str = str(ticker).strip()
            
            if len(ticker_str) == 6:
                new_data = yf.download(ticker_str + ".KS", start=start, end=today + timedelta(days=1), progress=False)
                if new_data.empty:
                    new_data = yf.download(ticker_str + ".KQ", start=start, end=today + timedelta(days=1), progress=False)
                if new_data.empty:
                     new_data = yf.download(ticker_str, start=start, end=today + timedelta(days=1), progress=False)
            else:
                new_data = yf.download(ticker_str, start=start, end=today + timedelta(days=1), progress=False)
                
            if not new_data.empty:
                if isinstance(new_data.columns, pd.MultiIndex): new_data.columns = new_data.columns.droplevel(1)
                save_to_db(ticker, new_data)
        except: pass
        
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql(f"SELECT date, open, high, low, close, volume FROM stock_history WHERE ticker = '{ticker}' AND date >= '{(today - timedelta(days=730)).strftime('%Y-%m-%d')}' ORDER BY date ASC", conn)
    conn.close()
    
    if not df.empty:
        df['date'] = pd.to_datetime(df['date']); df.set_index('date', inplace=True); df.columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        return df, None
    return None, None

def generate_pro_report(ticker, trinity_df, fourier_future, current_regime, regime_vols, current_tis):
    t_str = str(ticker).strip()
    is_kr = len(t_str) == 6
    currency = "원" if is_kr else "$"
    fmt = "{:,.0f}" if is_kr else "{:,.2f}"

    last = trinity_df.iloc[-1]; last_close = last['Close']
    recent_df = trinity_df.iloc[-250:]
    ent_pct = percentileofscore(recent_df['Entropy'].dropna(), last['Entropy'])
    shk_pct = percentileofscore(recent_df['Shock'].dropna(), last['Shock'])
    f_diff_pct = ((fourier_future[-1] - last_close) / last_close) * 100
    
    if f_diff_pct > 0: target_buy_price = fourier_future[-1] / (1 + (f_diff_pct/100) * 1.2)
    else: target_buy_price = last_close * 0.95
    
    ent_desc = "매우 높음" if ent_pct < 10 else "높음" if ent_pct < 30 else "보통"
    shk_desc = "매우 위험" if shk_pct > 90 else "주의" if shk_pct > 70 else "안전"
    
    chaos_val = last['Chaos']
    if chaos_val < 0.008: chaos_desc = "높음 (질서 정연)"
    elif chaos_val < 0.020: chaos_desc = "보통"
    else: chaos_desc = "낮음 (무작위성 강함)"
    
    regime_detail = "상승 탄력이 붙은 구간입니다." if "상승" in current_regime else "방향성을 모색하는 구간입니다." if "횡보" in current_regime else "보수적 접근이 필요한 구간입니다."
    stop_loss_price = last_close - (regime_vols[0] * last_close * 2)
    
    score = 0; report = []; reasons = []
    if f_diff_pct > 3.0: score += 3; report.append(f"📈 상승 파동 감지: 약 **+{f_diff_pct:.1f} %** 상승 궤도.")
    elif f_diff_pct < 0: score -= 3; report.append(f"📉 하락 추세 지속: 약 **{f_diff_pct:.1f} %** 조정 가능성.")
    
    reasons.append(f"**[매매 가이드라인]**")
    reasons.append(f"● **현재가:** {fmt.format(last_close)} {currency}")
    if f_diff_pct > 0:
        reasons.append(f"● **목표 매수가:** {fmt.format(target_buy_price)} {currency} 이하 (눌림목 진입 권장)")
        reasons.append(f"● **목표가:** {fmt.format(fourier_future[-1])} {currency}")
        reasons.append(f"● **손절 기준선:** {fmt.format(stop_loss_price)} {currency}")
    else: reasons.append(f"● **AI 진단:** 하락 추세 종목으로 현재가 기준 매수 부적합 구간입니다.")
    
    reasons.append(f"**[상세 분석 데이터 가이드]**")
    reasons.append(f"● **추세:** **{current_regime}** ({regime_detail})")
    reasons.append(f"● **엔트로피:** **{ent_desc}** (하위 {ent_pct:.1f}% 지점. 낮을수록 응축도가 높고 분출 시 강도가 셉니다.)")
    reasons.append(f"● **위험도(Shock):** **{shk_desc}** (상위 {shk_pct:.1f}% 지점. 수치가 낮을수록 안전한 매매가 가능합니다.)")
    reasons.append(f"● **예측신뢰도(Chaos):** **{chaos_desc}** (수치: {chaos_val:.4f} / 낮을수록 AI 예측 신뢰도가 상승합니다.)")
    
    outlook = "🌟 강력 매수" if score >= 5 else "👀 매수 접근" if score >= 2 else "🤔 관망" if score < 0 else "⚠️ 대기"
    return report, score, outlook, reasons, stop_loss_price, f_diff_pct

# ---------------------------------------------------------
# 4. Main UI Logic & State Management
# ---------------------------------------------------------

if 'selected_ticker' not in st.session_state: st.session_state['selected_ticker'] = "삼성전자"
if 'scan_results' not in st.session_state: st.session_state['scan_results'] = []
if 'is_scanning' not in st.session_state: st.session_state['is_scanning'] = False

st.sidebar.title("⚛️ Global Quant")

df_krx = load_market_db("krx300_list.xlsx")
df_sp500 = load_market_db("sp500_list.xlsx")
df_nasdaq = load_market_db("nasdaq_list.xlsx")
df_watch = load_market_db(WATCHLIST_FILE)

df_all = pd.concat([df_krx, df_sp500, df_nasdaq, df_watch], ignore_index=True)
df_all.drop_duplicates(subset=['Code'], inplace=True)

user_query = st.sidebar.text_input("종목 검색", value=st.session_state['selected_ticker'])
if st.sidebar.button("🔍 검색 실행"): st.session_state['selected_ticker'] = user_query; st.rerun()

watchlist = manage_watchlist('get')
st.sidebar.subheader("⭐ 관심 종목 리스트")

with st.sidebar.expander("➕ 직접 추가"):
    add_code = st.text_input("코드 입력", key="add_w_code")
    add_name = st.text_input("종목명 입력", key="add_w_name")
    if st.button("추가하기"):
        if add_code and add_name:
            manage_watchlist('add', add_code, add_name)
            st.rerun()

if watchlist:
    for t_code, t_name, _ in watchlist:
        c_side1, c_side2 = st.sidebar.columns([4, 1])
        display_text = f"{t_name} ({t_code})"
        if c_side1.button(display_text, key=f"fav_{t_code}"): 
            st.session_state['selected_ticker'] = t_code
            st.rerun()
        if c_side2.button("X", key=f"del_{t_code}"): 
            manage_watchlist('delete', t_code)
            st.rerun()

final_ticker = "005930"
display_name = st.session_state['selected_ticker']

match = df_all[df_all['Code'] == st.session_state['selected_ticker']]
if not match.empty:
    final_ticker = match.iloc[0]['Code']; display_name = match.iloc[0]['Name']
else:
    match_name = df_all[df_all['Name'] == st.session_state['selected_ticker']]
    if not match_name.empty:
        final_ticker = match_name.iloc[0]['Code']; display_name = match_name.iloc[0]['Name']
    else:
        final_ticker = st.session_state['selected_ticker'].upper(); display_name = final_ticker

tab1, tab2, tab3 = st.tabs(["📊 통합 분석", "🔍 종목 스캐너", "🔥 시장 주목분석"])

with tab1:
    hist, _ = load_data_smart(final_ticker)
    if hist is not None:
        trinity_df, f_trend, f_fut, regime, r_vols = get_trinity_metrics(hist)
        if trinity_df is not None:
            last_p = trinity_df['Close'].iloc[-1]; p_ret = ((f_fut[-1] - last_p) / last_p) * 100
            last_ent = float(trinity_df['Entropy'].iloc[-1])
            last_chs = float(trinity_df['Chaos'].iloc[-1])
            chaos_denom = max(last_chs, 0.001) if last_chs > 0 else 0.001
            curr_tis = p_ret / (max(last_ent, 0.1) * chaos_denom)

            rpt, scr, outlook, reasons, sl_p, p_ret = generate_pro_report(final_ticker, trinity_df, f_fut, regime, r_vols, curr_tis)
            cache_analysis_result(final_ticker, last_p, p_ret, last_ent, trinity_df['Shock'].iloc[-1], regime, last_chs)
            
            st.markdown(f"<div class='stock-header'>{display_name} ({final_ticker})</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='ai-outlook'>AI 의견: <span style='color:#ffd700;'>{outlook}</span></div>", unsafe_allow_html=True)
            
            col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
            with col_m1: st.markdown("<div class='metric-label'>20일예상 수익률</div>", unsafe_allow_html=True); st.markdown(f"<div class='metric-value'>{p_ret:.1f} %</div>", unsafe_allow_html=True)
            with col_m2: st.markdown("<div class='metric-label'>추세</div>", unsafe_allow_html=True); st.markdown(f"<div class='metric-value'>{regime}</div>", unsafe_allow_html=True)
            with col_m3: st.markdown("<div class='metric-label'>엔트로피</div>", unsafe_allow_html=True); st.markdown(f"<div class='metric-value'>{last_ent:.2f}</div>", unsafe_allow_html=True)
            with col_m4: st.markdown("<div class='metric-label'>위험도(shock)</div>", unsafe_allow_html=True); st.markdown(f"<div class='metric-value'>{trinity_df['Shock'].iloc[-1]:.2f}</div>", unsafe_allow_html=True)
            with col_m5: st.markdown("<div class='metric-label'>예측신뢰도(chaos)</div>", unsafe_allow_html=True); st.markdown(f"<div class='metric-value'>{last_chs:.4f}</div>", unsafe_allow_html=True)
            st.divider()
            
            col_g1, col_g2 = st.columns([2, 1])
            with col_g1:
                with st.expander("📄 상세 분석 데이터 가이드", expanded=True):
                    for r in reasons: st.markdown(r, unsafe_allow_html=True)
            with col_g2:
                with st.expander("⭐ 전략 부합도(TIS) 가이드", expanded=True):
                    st.markdown(f"### 현재 부합도: **{curr_tis:.2f}**")
                    st.markdown("<table class='tis-table'><tr><th>TIS 수치</th><th>상태</th><th>의미</th></tr><tr><td>10.0 이상</td><td><b>초강력 (폭발)</b></td><td>임계점을 넘긴 압축 상태</td></tr><tr><td>5.0 ~ 10.0</td><td><b>우수 (적기)</b></td><td>질서 있는 상승 파동 형성</td></tr><tr><td>2.0 ~ 5.0</td><td><b>보통 (추적)</b></td><td>신호가 형성되는 단계</td></tr><tr><td>2.0 미만</td><td><b>주의 (노이즈)</b></td><td>무질서 혹은 에너지 분산</td></tr></table>", unsafe_allow_html=True)
            st.subheader("기술적 분석")
            disp_df = trinity_df.iloc[-250:]; fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.35, 0.15, 0.15, 0.15, 0.15], subplot_titles=("Price & Forecast", "Trend", "Entropy", "Risk (Shock)", "Reliability (Chaos)"))
            fig.add_trace(go.Candlestick(x=disp_df.index, open=disp_df['Open'], high=disp_df['High'], low=disp_df['Low'], close=disp_df['Close'], name='Price'), row=1, col=1)
            f_dt = pd.bdate_range(start=disp_df.index[-1] + timedelta(days=1), periods=20); fig.add_trace(go.Scatter(x=f_dt, y=f_fut, line=dict(color='cyan', width=2, dash='dot')), row=1, col=1)
            if p_ret > 0: fig.add_hline(y=sl_p, line_dash="dash", line_color="red", row=1, col=1, annotation_text="손절선")
            colors = ['green', 'gray', 'red']; regimes = ['상승', '횡보', '하락']
            for i in range(3):
                mask = disp_df['Regime'] == i; fig.add_trace(go.Scatter(x=disp_df.index[mask], y=disp_df['Close'][mask], mode='markers', marker=dict(color=colors[i], size=3)), row=2, col=1)
            fig.add_trace(go.Scatter(x=disp_df.index, y=disp_df['Entropy'], line=dict(color='orange')), row=3, col=1)
            fig.add_trace(go.Bar(x=disp_df.index, y=disp_df['Shock'], marker_color='rgba(255, 0, 0, 0.5)'), row=4, col=1)
            fig.add_trace(go.Scatter(x=disp_df.index, y=disp_df['Chaos'], fill='tozeroy', line=dict(color='white', width=1)), row=5, col=1)
            fig.update_layout(height=1200, template="plotly_dark", xaxis_rangeslider_visible=False, showlegend=False); st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.header("🔍 Trinity(은닉 마르코프, 푸리에 변환 엔트로피, 허스트 지수) 종목 스캐너")
    c_f1, c_f2, c_f3, c_f4 = st.columns(4)
    with c_f1: m_opt = st.selectbox("시장 선택", ["KRX 300 (한국)", "S&P 500 (미국)", "Nasdaq 100 (미국)"])
    with c_f2: min_p_filter = st.number_input("최저 현재가 (원/$)", value=1, step=1)
    with c_f3: auto_vol = st.checkbox("거래대금 자동 조정", value=True)
    with c_f4: min_v_filter = st.number_input("최소 거래대금 (백만)", value=5000, step=1000) if not auto_vol else 0

    with st.expander("📂 시장 종목 리스트 갱신", expanded=True):
        col_db1, col_db2, col_db3 = st.columns(3)
        with col_db1:
            st.markdown("### KRX 전체 (한국)")
            if st.button("🔄 KRX 리스트 갱신"):
                with st.spinner("KRX 전체 종목 다운로드 중..."):
                    success, msg = update_krx_all_db("krx300_list.xlsx")
                    if success: st.success(msg)
                    else: st.error(msg)
        with col_db2:
            st.markdown("### S&P 500")
            if st.button("🔄 S&P 갱신"):
                with st.spinner("S&P 500 리스트 수신 중..."):
                    success, msg = update_us_db('https://en.wikipedia.org/wiki/List_of_S%26P_500_companies', "sp500_list.xlsx")
                    if success: st.success(f"완료: {msg}개")
                    else: st.error(f"실패: {msg}")
        with col_db3:
            st.markdown("### Nasdaq 100")
            if st.button("🔄 Nasdaq 갱신"):
                with st.spinner("Nasdaq 100 리스트 수신 중..."):
                    success, msg = update_us_db('https://en.wikipedia.org/wiki/Nasdaq-100', "nasdaq_list.xlsx")
                    if success: st.success(f"완료: {msg}개")
                    else: st.error(f"실패: {msg}")

    col_btn1, col_btn2 = st.columns([1, 4])
    start_btn = col_btn1.button("🚀 스캔 시작", disabled=st.session_state['is_scanning'])
    stop_btn = col_btn2.button("🛑 스캔 중지", key="stop_scan")

    if start_btn:
        st.session_state['is_scanning'] = True
        results = []; p_bar = st.progress(0); st_text = st.empty()
        
        target = pd.DataFrame()
        if "S&P 500" in m_opt: target = df_sp500
        elif "Nasdaq" in m_opt: target = df_nasdaq
        elif "KRX 300" in m_opt: target = df_krx

        if target.empty:
            st.error("해당 시장의 리스트 파일이 없습니다. 위 관리 패널에서 '갱신' 버튼을 눌러주세요.")
            st.session_state['is_scanning'] = False
            st.stop()

        for i, row in enumerate(target.itertuples()):
            if st.session_state.get('stop_scan', False): 
                st.warning("중지됨"); break
            
            st_text.text(f"스캔 중: {row.Name} ({i+1}/{len(target)})")
            cached = get_valid_cache(row.Code)
            
            if cached:
                try:
                    c_p = float(cached['price']); c_ret = float(cached['pred_ret']); c_ent = float(cached['entropy']); c_chs = float(cached['chaos'])
                    if c_p < min_p_filter: continue
                    chaos_denom = max(c_chs, 0.001) if c_chs > 0 else 0.001
                    tis = c_ret / (max(c_ent, 0.1) * chaos_denom)
                    if tis > 0 and "하락" not in cached['regime']: results.append({"종목명": row.Name, "코드": row.Code, "TIS": tis, "수익률": c_ret, "현재가": c_p, "국면": cached['regime']})
                except: pass
            else:
                h, _ = load_data_smart(row.Code)
                if h is not None and not h.empty:
                    t_df, _, f_fut, reg, _ = get_trinity_metrics(h)
                    if t_df is not None:
                        last_c = h['Close'].iloc[-1]; p_ret = ((f_fut[-1] - last_c) / last_c) * 100; ent = float(t_df['Entropy'].iloc[-1]); chs = float(t_df['Chaos'].iloc[-1])
                        chaos_denom = max(chs, 0.001) if chs > 0 else 0.001
                        tis = p_ret / (max(ent, 0.1) * chaos_denom)
                        if tis > 0 and "하락" not in reg: results.append({"종목명": row.Name, "코드": row.Code, "TIS": tis, "수익률": p_ret, "현재가": last_c, "국면": reg})
                        cache_analysis_result(row.Code, last_c, p_ret, ent, t_df['Shock'].iloc[-1], reg, chs)
            p_bar.progress((i + 1) / len(target))
        
        st.session_state['scan_results'] = results
        st.session_state['is_scanning'] = False
        st.rerun()

    if st.session_state['scan_results']:
        st.markdown("### 🏆 추천 Top 10 종목")
        df_res = pd.DataFrame(st.session_state['scan_results']); top_10 = df_res.nlargest(10, 'TIS')
        st.markdown("<div style='display: flex; background-color: #262730; padding: 12px; border-radius: 5px; font-weight: bold; border-bottom: 2px solid #444;'><div style='flex: 2;'>종목명</div><div style='flex: 1;'>예측수익률</div><div style='flex: 1;'>현재가</div><div style='flex: 1;'>추세</div><div style='flex: 1;'>전략부합도</div><div style='flex: 1;'>관심등록</div></div>", unsafe_allow_html=True)
        for _, row in top_10.iterrows():
            is_kr_stock = len(str(row['코드'])) == 6
            price_fmt = "{:,.0f}" if is_kr_stock else "{:,.2f}"
            col_r = st.columns([2, 1, 1, 1, 1, 1])
            col_r[0].markdown(f"<div class='row-text'><b>{row['종목명']}</b></div>", unsafe_allow_html=True)
            col_r[1].markdown(f"<div class='row-text' style='color: #00FF00;'>+{row['수익률']:.1f}%</div>", unsafe_allow_html=True)
            col_r[2].markdown(f"<div class='row-text'>{price_fmt.format(row['현재가'])}</div>", unsafe_allow_html=True)
            col_r[3].markdown(f"<div class='row-text'>{row['국면']}</div>", unsafe_allow_html=True)
            col_r[4].markdown(f"<div class='row-text' style='color: #ffd700;'>{row['TIS']:.2f}</div>", unsafe_allow_html=True)
            if col_r[5].button("등록", key=f"reg_{row['코드']}"): manage_watchlist('add', row['코드'], row['종목명']); st.rerun()

# ---------------------------------------------------------
# 5. [Updated] Market Attention & RVOL Visualization
# ---------------------------------------------------------

with tab3:
    st.markdown("<div class='guide-box'>", unsafe_allow_html=True)
    st.markdown("### 💡 시장 주목도 & TIS 결합 가이드")
    
    # [Table] Comprehensive Strategy Matrix
    st.markdown("""
    <table class='tis-table'>
      <thead>
        <tr>
          <th>TIS 등급</th>
          <th>주목도(Attention)</th>
          <th>상태 해석</th>
          <th>대응 전략</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td rowspan="3"><b>초강력 (폭발)</b><br>(10.0 이상)</td>
          <td>🔥 과열</td>
          <td>에너지 분출 정점, 차익 매물 출회 가능성</td>
          <td><span style='color:#ff4b4b'>일부 수익 실현</span> / 스탑로스 타이트하게 설정</td>
        </tr>
        <tr>
          <td>⚡ 활발</td>
          <td>대세 상승장, 매수세가 매도세 압도</td>
          <td><span style='color:#00FF00'>강력 홀딩</span> / 추세 추종</td>
        </tr>
        <tr>
          <td>💤 정적</td>
          <td>거래량 없는 급등 (품절주 등)</td>
          <td>추격 금지 / 거래량 발생 확인</td>
        </tr>
        <tr>
          <td rowspan="3"><b>우수 (적기)</b><br>(5.0 ~ 10.0)</td>
          <td>🔥 과열</td>
          <td>단기 급등에 따른 피로감 누적</td>
          <td>추격 매수 자제, 눌림목 대기</td>
        </tr>
        <tr>
          <td>⚡ 활발</td>
          <td><span style='color:#00FF00'>이상적인 매수 포인트 (Best)</span></td>
          <td><span style='color:#00FF00'>적극 매수</span> / 비중 확대</td>
        </tr>
        <tr>
          <td>💤 정적</td>
          <td>저평가 가치주 또는 세력 매집 구간</td>
          <td>분할 매집 / 선취매 전략 유효</td>
        </tr>
        <tr>
          <td rowspan="3"><b>보통 (추적)</b><br>(2.0 ~ 5.0)</td>
          <td>🔥 과열</td>
          <td>이슈/테마에 의한 일시적 슈팅 가능성</td>
          <td>단기 트레이딩(단타)으로 접근</td>
        </tr>
        <tr>
          <td>⚡ 활발</td>
          <td>추세 전환 시도 중, 방향성 탐색</td>
          <td>관심종목 등록 후 추세 확인</td>
        </tr>
        <tr>
          <td>💤 정적</td>
          <td>시장 소외주, 횡보 구간</td>
          <td>관망 (기회비용 고려)</td>
        </tr>
        <tr>
          <td rowspan="3"><b>주의 (노이즈)</b><br>(2.0 미만)</td>
          <td>🔥 과열</td>
          <td><b>속임수(Trap)</b> 상승 확률 높음</td>
          <td>매매 지양 / 뇌동매매 주의</td>
        </tr>
        <tr>
          <td>⚡ 활발</td>
          <td>의미 없는 등락 반복</td>
          <td>관망</td>
        </tr>
        <tr>
          <td>💤 정적</td>
          <td>하락 추세 또는 거래 정지 위험</td>
          <td><b>매수 금지</b></td>
        </tr>
      </tbody>
    </table>
    """, unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)

    st.header("🔥 관심 종목 종합 모니터링")
    if not watchlist: st.info("관심 종목을 등록하면 수급과 알고리즘 신호를 분석해 드립니다.")
    else:
        for t_code, t_name, _ in watchlist:
            with st.container():
                h_data, _ = load_data_smart(t_code)
                if h_data is not None and len(h_data) > 20:
                    t_df, _, f_fut, reg, _ = get_trinity_metrics(h_data)
                    tis_val = 0.0
                    if t_df is not None:
                        l_c = h_data['Close'].iloc[-1]; p_ret_v = ((f_fut[-1] - l_c) / l_c) * 100
                        tis_val = p_ret_v / (max(float(t_df['Entropy'].iloc[-1]), 0.1) * max(float(t_df['Chaos'].iloc[-1]), 0.001))

                    try: industry = yf.Ticker(t_code).info.get('industry', '정보 없음')
                    except: industry = "데이터 분석 중"

                    curr_vol = h_data['Volume'].iloc[-1]
                    avg_vol_20 = h_data['Volume'].rolling(window=20).mean()
                    rvol = curr_vol / avg_vol_20.iloc[-1] if avg_vol_20.iloc[-1] > 0 else 1.0
                    att_score = min(100, (rvol * 30) + (h_data['Close'].iloc[-5:].pct_change().std() * 100 * 10))
                    
                    col_a1, col_a2 = st.columns([1, 3])
                    with col_a1:
                        st.markdown(f"### {t_name}")
                        st.markdown(f"**업종:** {industry}")
                        if att_score > 70: st.error(f"🔥 주목도: {att_score:.1f} (과열)")
                        elif att_score > 40: st.warning(f"⚡ 주목도: {att_score:.1f} (활발)")
                        else: st.success(f"💤 주목도: {att_score:.1f} (정적)")
                        st.markdown(f"<div class='tis-display'>⭐ 전략 부합도(TIS): {tis_val:.2f}</div>", unsafe_allow_html=True)
                    
                    with col_a2:
                        st.markdown(f"📊 **최근 수급 및 상대 거래량 추이** (현재 RVOL: **{rvol:.2f}x**)")
                        vol_disp = h_data['Volume'].iloc[-20:]
                        avg_vol_disp = avg_vol_20.iloc[-20:]
                        fig_vol = go.Figure()
                        fig_vol.add_trace(go.Bar(x=vol_disp.index, y=vol_disp, marker_color='orange', name='실제 거래량'))
                        fig_vol.add_trace(go.Scatter(x=avg_vol_disp.index, y=avg_vol_disp, line=dict(color='cyan', width=2), name='20일 평균'))
                        fig_vol.update_layout(height=200, margin=dict(l=0,r=0,t=10,b=0), template="plotly_dark", showlegend=False)
                        st.plotly_chart(fig_vol, use_container_width=True)
                    st.divider()