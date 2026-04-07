
print("bert_stock_project.py 실행됨")

import pandas as pd
import yfinance as yf
from transformers import pipeline
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt

print("라이브러리 import 완료")

# 1) BERT 모델 로드
sentiment_model = pipeline("sentiment-analysis")
print("BERT 모델 로드 완료")

# 2) 뉴스 데이터 불러오기
def load_news_data(csv_path):
    print("뉴스 데이터 불러오는 중")
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df

# 3) BERT 감정 분석
def calculate_bert_sentiment(df):
    print("BERT 감정 분석 시작")
    scores = []

    for text in df["headline"]:
        result = sentiment_model(text[:512])[0]
        score = result["score"]

        if result["label"] == "POSITIVE":
            scores.append(score)
        else:
            scores.append(-score)

    df["sentiment_score"] = scores
    print("BERT 감정 분석 완료")
    return df

# 4) 날짜별 평균 감정
def aggregate_daily_sentiment(df):
    print("날짜별 감정 평균 계산")
    daily = df.groupby("date")["sentiment_score"].mean().reset_index()
    daily.rename(columns={"sentiment_score": "daily_sentiment"}, inplace=True)
    return daily

# 5) 주가 데이터 가져오기
def load_stock_data(ticker="AAPL"):
    print("주가 데이터 다운로드 시작")
    stock = yf.download(ticker, start="2025-01-01", end="2025-03-01", auto_adjust=True)

    print("원본 컬럼:", stock.columns)

    # MultiIndex 컬럼이면 1단계로 평탄화
    if isinstance(stock.columns, pd.MultiIndex):
        stock.columns = [col[0] for col in stock.columns]

    print("변환 후 컬럼:", stock.columns.tolist())

    stock = stock.reset_index()
    stock["Date"] = pd.to_datetime(stock["Date"]).dt.date

    print("주가 데이터 다운로드 완료")
    return stock

# 6) 데이터 결합
def merge_data(sentiment_df, stock_df):
    print("데이터 결합 시작")
    print("sentiment_df 컬럼:", sentiment_df.columns.tolist())
    print("stock_df 컬럼:", stock_df.columns.tolist())

    merged = pd.merge(
        stock_df,
        sentiment_df,
        left_on="Date",
        right_on="date",
        how="inner"
    )

    merged["target"] = (merged["Close"].shift(-1) > merged["Close"]).astype(int)

    print("데이터 결합 완료")
    return merged.dropna()
# 7) 모델 학습
def train_model(df):
    print("모델 학습 시작")
    X = df[["daily_sentiment"]]
    y = df["target"]

    if len(df) < 2:
        print("데이터가 너무 적어서 모델 학습 불가")
        return None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("=== 모델 평가 ===")
    print(classification_report(y_test, y_pred))

    return model

# 8) 시각화
def plot_data(df):
    print("그래프 출력")
    plt.figure(figsize=(10, 5))
    plt.plot(df["Date"], df["Close"])
    plt.title("Stock Price")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    print("메인 실행 시작")

    news_df = load_news_data("news_data.csv")
    news_df = calculate_bert_sentiment(news_df)

    sentiment_df = aggregate_daily_sentiment(news_df)
    stock_df = load_stock_data()

    merged_df = merge_data(sentiment_df, stock_df)

    print("병합 데이터 미리보기")
    print(merged_df.head())

    train_model(merged_df)
    plot_data(merged_df)

    print("전체 완료")