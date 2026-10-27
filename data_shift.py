import json
import pandas as pd 
import numpy as np
import logging 
from scipy import stats
from google.cloud import bigquery, storage 
from datetime import datetime
from zoneinfo import ZoneInfo
from scipy.stats import chi2_contingency

# json 파일 불러오기 (api 키, endpoint 주소)
with open("config.json", encoding = "utf-8") as f:
    cfg = json.load(f)

# 로그
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

# 예측 변수 (dsnw는 결측 처리 방식이 달라서 data shift에서 제외)
ind_variables = ['ts', 'm03Te', 'pv', 'pa', 'hm', 'month', 'vs', 'wd',
              'season', 'dc10LmcsCa', 'dc10Tca', 'ws', 'dsnw'] 
categorical = ['dc10LmcsCa', 'dc10Tca']
season = ['봄', '여름', '가을', '겨울']
number = [a for a in ind_variables if a not in categorical + ['season', 'dsnw']]

MIN_N = 30   # 계절별 표본이 이보다 적으면 건너뜀

# 웰치 T 효과크기 (등분산성 X)
def welch_d(a, b):                                   
    return (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)

# psi (범주형)
def psi_cat(t, c):                                   
    cats = sorted(set(t) | set(c))
    e = t.value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=1e-6)
    a = c.value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=1e-6)
    return float(((a - e) * np.log(a / e)).sum())

# 비교 데이터 불러오기
def load_data(cols):
    bq = bigquery.Client(project=cfg['project_path'])
    compare = bq.query(f"select distinct * from `{cfg['df_path']}`").to_dataframe()[cols + ['season']]
    train = pd.read_csv('data/train_test/train.csv')[cols + ['season']]
    return train, compare

# 연속형 변수
def n_var():
    train, compare = load_data(number)
    result = []
    for n in number:
        for s in season:
            t = train.loc[train['season'] == s, n].dropna().astype(float)
            c = compare.loc[compare['season'] == s, n].dropna().astype(float)
            if len(t) < MIN_N or len(c) < MIN_N:
                logging.warning("표본 부족: %s %s (train %d, compare %d)", n, s, len(t), len(c))
                continue
            ci = stats.bootstrap((t.to_numpy(), c.to_numpy()),
                                 lambda a, b, axis: a.mean(axis=axis) - b.mean(axis=axis),
                                 n_resamples=1000, random_state=0).confidence_interval
            result.append({'var': n, 'season': s, 'mean_t': t.mean(), 'mean_c': c.mean(),
                           'mean_gap': t.mean() - c.mean(), 'gap_ci_low': ci.low, 'gap_ci_high': ci.high,
                           'std_t': t.std(), 'std_c': c.std(),
                           'ks_pvalue': stats.ks_2samp(t, c).pvalue,
                           'welch_pvalue': stats.ttest_ind(t, c, equal_var=False).pvalue,
                           'welch_effect_size': welch_d(t, c)})
    return pd.DataFrame(result)

# 범주형 변수
def c_var():
    train, compare = load_data(categorical)
    result = []
    for col in categorical:
        for s in season:
            t = train.loc[train['season'] == s, col].dropna().astype(int)    
            c = compare.loc[compare['season'] == s, col].dropna().astype(int)
            if len(t) < MIN_N or len(c) < MIN_N:
                logging.warning("표본 부족: %s %s (train %d, compare %d)", col, s, len(t), len(c))
                continue
            table = pd.concat([t.value_counts(), c.value_counts()], axis=1).fillna(0)   
            chi2 = chi2_contingency(table, correction=False)[0]
            total = table.values.sum()
            result.append({'var': col, 'season': s,
                           'cramer_v': np.sqrt(chi2 / (total * (min(table.shape) - 1))),
                           'mode_t': t.mode().iloc[0], 'mode_c': c.mode().iloc[0],
                           'psi': psi_cat(t, c)})
    return pd.DataFrame(result)

# data shift 결과를 google storage에 적재
def to_storage(num_res_df, cat_res_df):
    result = pd.concat([num_res_df, cat_res_df], ignore_index=True)   
    bucket = storage.Client(project=cfg['project_path']).bucket(cfg['storage_bucket_name'])
    datenow = datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d')
    bucket.blob(f"data_shift_result/{datenow}.csv").upload_from_string(result.to_csv(index=False), content_type="text/csv")


if __name__ == "__main__":
    try:
        logging.info("start")
        to_storage(n_var(), c_var())
        logging.info("완료")
    except Exception:
        logging.exception("실패")
        raise