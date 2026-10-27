import json
import joblib
import pandas as pd 
import numpy as np
import logging 
import time 
import requests
from google.cloud import bigquery, storage 
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from feature_store import feature_store

# json 파일 불러오기 (api 키, endpoint 주소)
with open('config.json', encoding = 'utf-8') as f:
    cfg = json.load(f)

# 에러 로그
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

# 예측 변수
ind_variables = ['ts', 'm03Te', 'pv', 'pa', 'hm', 'month', 'vs', 'wd',
              'season', 'dc10LmcsCa', 'dc10Tca', 'ws', 'dsnw'] 

cat_cols = ['season', 'dc10LmcsCa', 'dc10Tca']
num_cols = [a for a in ind_variables if a not in cat_cols]

int_cols = ['dc10LmcsCa', 'dc10Tca', 'hm', 'month', 'vs']
float_cols = ['ts', 'm03Te', 'pv', 'pa', 'wd', 'ws', 'dsnw']

# 데이터 행 불러오기 (기상청 데이터는 전날까지 데이터만 제공)
def api_connect():
    def hour_params(lag_days=1):
       d = (datetime.now(ZoneInfo('Asia/Seoul')) - timedelta(days=lag_days)).strftime('%Y%m%d')  
       return {'startDt': d, 'endDt': d, 'startHh': '00', 'endHh': '23'}                          

    params = {'serviceKey': cfg['serviceKey'], 'numOfRows': 50, 'dataType': 'json', 'dataCd': 'ASOS',
          'dateCd': 'HR', 'stnIds': 108, **hour_params()} # 'stnIds': 108 -> 수도권 기상청 넘버

    body = requests.get(cfg['url'], params=params).json()['response'].get('body', {})
    items = (body.get('items') or {}).get('item')
    if not items:                                 
        raise ValueError("df is empty")

    predictable_df = feature_store(pd.DataFrame(items)).drop(columns=['stnId', 'stnNm']) # 파생변수 생성

    conv = int_cols + float_cols                   
    predictable_df[conv] = predictable_df[conv].apply(pd.to_numeric, errors='coerce')
    predictable_df[int_cols] = predictable_df[int_cols].astype('Int64')
    predictable_df[float_cols] = predictable_df[float_cols].astype('float64')

    return predictable_df  

# 모델 예측
def predict(df):
    model = joblib.load(cfg["model_path"])

    df = df.copy()

    df['predicted'] = model.predict(df[ind_variables]) 
    df['probability'] = model.predict_proba(df[ind_variables])[:, 1]

    return df

# 예측 완료된 데이터 행 적재 후 중복 제거 
def append(df):
    df = df.copy()
    df['tm'] = df['tm'].dt.strftime('%Y-%m-%d %H:%M')
    bq = bigquery.Client(project=cfg['project_path']) 
    schema = bq.get_table(cfg['df_path']).schema           
    
    for f in schema:
            if f.name not in df.columns:
                df[f.name] = np.nan                            
            if f.field_type in ('FLOAT', 'FLOAT64'):
                df[f.name] = pd.to_numeric(df[f.name], errors='coerce').astype('float64')  
            elif f.field_type in ('INTEGER', 'INT64'):
                df[f.name] = pd.to_numeric(df[f.name], errors='coerce').astype('Int64')
    df = df[[f.name for f in schema]]   

    job_config = bigquery.LoadJobConfig(write_disposition="WRITE_APPEND")
    bq.load_table_from_dataframe(df, cfg['df_path'], job_config=job_config).result() 

    

    query = f"""
    create or replace table `{cfg['df_path']}` as 
    select distinct * from `{cfg['df_path']}`
    """
    bq.query(query).result() 

    logging.info("적재 완료 %s: %d행", len(df))


if __name__ == "__main__":
    try: 
        logging.info("start")

        append(predict(api_connect()))

        logging.info('완료')
    except Exception:
        logging.exception("실패")
        raise


