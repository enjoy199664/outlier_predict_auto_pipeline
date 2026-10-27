import pandas as pd 

def feature_store(df): 
    df = df.copy()
    df['tm'] = pd.to_datetime(df['tm'])

    df['month'] = df['tm'].dt.month
    df['season'] = df['month'].map({12: '겨울', 1: '겨울', 2: '겨울', 3: '봄', 4: '봄', 5: '봄',
                                6: '여름', 7: '여름', 8: '여름', 9: '가을', 10: '가을', 11: '가을'})

    return df