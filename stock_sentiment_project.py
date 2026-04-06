import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score


def load_news_data(csv_path: str) -> pd.DataFrame:
    """
    뉴스 CSV 파일 로드
    필수 컬럼: date, headline
    """
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def calculate_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """
    뉴스 제목별 감정 점수 계산
    compound 점수를 사용
    """
    analyzer = SentimentIntensityAnalyzer()
    df["sentiment_score"] = df["headline"].apply(
        lambda x: analyzer.polarity_scores(str(x))["compound"]
    )
    return df


def aggregate_daily_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """
    날짜별 평균 감정 점수 계산
    """
    daily_sentiment = (
        df.groupby("date")["sentiment_score"]
        .mean()
        .reset_index()
        .rename(columns={"sentiment_score": "daily_sentiment"})
    )
    daily_sentiment["date"] = pd.to_datetime(daily_sentiment["date"])
    return daily_sentiment


def download_stock_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    yfinance로 주가 다운로드
    """
    stock = yf.download(ticker, start=start, end=end, auto_adjust=True)

    # 컬럼 평탄화 처리
    if isinstance(stock.columns, pd.MultiIndex):
        stock.columns = [col[0] for col in stock.columns]

    stock = stock.reset_index()
    stock["Date"] = pd.to_datetime(stock["Date"]).dt.tz_localize(None)
    return stock


def prepare_features(stock_df: pd.DataFrame, sentiment_df: pd.DataFrame) -> pd.DataFrame:
    """
    감정 점수와 주가 데이터 결합
    다음 날 상승/하락(target) 생성
    """
    merged = pd.merge(
        stock_df,
        sentiment_df,
        left_on="Date",
        right_on="date",
        how="left"
    )

    merged["daily_sentiment"] = merged["daily_sentiment"].fillna(0)

    # 하루 수익률
    merged["return"] = merged["Close"].pct_change()

    # 다음 날 종가가 오늘보다 높으면 1, 아니면 0
    # 마지막 날 데이터 정답은 알 수 없으므로 결측치(NaN) 처리
    merged["target"] = (merged["Close"].shift(-1) > merged["Close"]).astype(float)
    merged.loc[merged["Close"].shift(-1).isna(), "target"] = pd.NA

    # 단순 특징들
    merged["ma_3"] = merged["Close"].rolling(3).mean()
    merged["ma_5"] = merged["Close"].rolling(5).mean()
    merged["volatility_3"] = merged["return"].rolling(3).std()

    feature_cols = ["daily_sentiment", "return", "ma_3", "ma_5", "volatility_3"]
    final_df = merged.dropna(subset=feature_cols + ["target"]).copy()

    return final_df


def train_model(df: pd.DataFrame):
    """
    랜덤포레스트 분류 모델 학습
    """
    feature_cols = ["daily_sentiment", "return", "ma_3", "ma_5", "volatility_3"]
    X = df[feature_cols]
    y = df["target"]

    # 시계열 느낌을 살리기 위해 shuffle=False
    split_index = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    print("\n=== 모델 평가 ===")
    print("정확도:", round(accuracy_score(y_test, preds), 4))
    print(classification_report(y_test, preds))

    return model, X_test, y_test, preds


def plot_sentiment_vs_price(df: pd.DataFrame):
    """
    감정 점수와 종가 시각화
    """
    fig, ax1 = plt.subplots(figsize=(12, 6))

    ax1.plot(df["Date"], df["Close"], label="Close Price")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Close Price")

    ax2 = ax1.twinx()
    ax2.plot(df["Date"], df["daily_sentiment"], linestyle="--", label="Daily Sentiment")
    ax2.set_ylabel("Daily Sentiment")

    plt.title("Stock Price vs Sentiment")
    plt.tight_layout()
    plt.show()


def main():
    ticker = "AAPL"
    news_csv_path = "news_data.csv"

    print("1) 뉴스 데이터 불러오기")
    news_df = load_news_data(news_csv_path)

    print("2) 감정 점수 계산")
    news_df = calculate_sentiment(news_df)

    print("3) 날짜별 감정 점수 집계")
    daily_sentiment_df = aggregate_daily_sentiment(news_df)

    print("4) 주가 데이터 다운로드")
    stock_df = download_stock_data(
        ticker=ticker,
        start="2025-01-01",
        end="2025-03-01"
    )

    print("5) 데이터 결합 및 특징 생성")
    final_df = prepare_features(stock_df, daily_sentiment_df)

    print("\n=== 최종 데이터 미리보기 ===")
    print(final_df[["Date", "Close", "daily_sentiment", "target"]].head())

    print("6) 모델 학습")
    model, X_test, y_test, preds = train_model(final_df)

    print("7) 시각화")
    plot_sentiment_vs_price(final_df)

    print("\n완료!")


if __name__ == "__main__":
    main()