@echo off
cd /d "%~dp0"
chcp 65001 > nul
cls

echo ========================================================
echo  [Trinity Pro] AI 주식 분석기 (DB 엔진 탑재)
echo ========================================================
echo.

echo [알림] 필수 라이브러리를 점검합니다...
pip install streamlit yfinance plotly pandas openpyxl lxml scikit-learn scipy --upgrade > nul

if not exist "stock_list.xlsx" (
    echo [알림] stock_list.xlsx 생성 중...
    python make_list.py
)

echo.
echo [알림] 프로그램을 실행합니다...
streamlit run app.py

pause