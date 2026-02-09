import pandas as pd
import os

def create_stock_excel():
    print("한국거래소(KRX)에서 데이터를 가져옵니다... (약 10~20초 소요)")
    try:
        # 인코딩 방식(encoding='euc-kr')을 명시해서 깨짐 방지
        
        # 1. KOSPI (유가증권시장)
        url_kospi = 'http://kind.krx.co.kr/corpgeneral/corpList.do?method=download&searchType=13&marketType=stockMkt'
        # 여기가 수정된 부분입니다 (encoding='euc-kr' 추가)
        df_kospi = pd.read_html(url_kospi, header=0, encoding='euc-kr')[0]
        df_kospi['Code'] = df_kospi['종목코드'].astype(str).str.zfill(6) + '.KS'
        df_kospi = df_kospi[['Code', '회사명']]

        # 2. KOSDAQ (코스닥)
        url_kosdaq = 'http://kind.krx.co.kr/corpgeneral/corpList.do?method=download&searchType=13&marketType=kosdaqMkt'
        # 여기도 수정되었습니다 (encoding='euc-kr' 추가)
        df_kosdaq = pd.read_html(url_kosdaq, header=0, encoding='euc-kr')[0]
        df_kosdaq['Code'] = df_kosdaq['종목코드'].astype(str).str.zfill(6) + '.KQ'
        df_kosdaq = df_kosdaq[['Code', '회사명']]

        # 3. 합치기
        df_total = pd.concat([df_kospi, df_kosdaq]).sort_values('회사명')
        
        # 컬럼 정리
        df_total.columns = ['Code', 'Name']
        
        # 엑셀 저장
        filename = "stock_list.xlsx"
        df_total.to_excel(filename, index=False)
        print(f"✅ 성공! '{filename}' 파일이 생성되었습니다.")
        print(f"총 {len(df_total)}개의 종목을 가져왔습니다.")
        
    except Exception as e:
        print(f"❌ 오류 발생: {e}")
        print("잠시 후 다시 시도하거나, 인터넷 연결을 확인해주세요.")

if __name__ == "__main__":
    create_stock_excel()