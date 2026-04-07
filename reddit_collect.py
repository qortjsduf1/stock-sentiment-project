print("reddit_collect.py 실행됨")
import pandas as pd
import praw
from datetime import datetime

# =========================
# 1) Reddit API 설정
# =========================
# 아래 3개를 네 값으로 바꿔
CLIENT_ID = "YOUR_CLIENT_ID"
CLIENT_SECRET = "YOUR_CLIENT_SECRET"
USER_AGENT = "stock-sentiment-project by u/YOUR_REDDIT_USERNAME"

reddit = praw.Reddit(
    client_id=CLIENT_ID,
    client_secret=CLIENT_SECRET,
    user_agent=USER_AGENT,
)

# 읽기 전용 확인
reddit.read_only = True

# =========================
# 2) 수집 함수
# =========================
def collect_reddit_posts(
    subreddit_name: str,
    search_keyword: str,
    limit: int = 50,
    sort_type: str = "new",
):
    """
    특정 서브레딧에서 키워드 포함 게시글 수집
    """
    subreddit = reddit.subreddit(subreddit_name)

    rows = []

    # search 정렬 옵션: relevance, hot, top, new, comments
    for submission in subreddit.search(
        query=search_keyword,
        sort=sort_type,
        limit=limit,
    ):
        created_dt = datetime.fromtimestamp(submission.created_utc)

        rows.append(
            {
                "platform": "reddit",
                "subreddit": subreddit_name,
                "keyword": search_keyword,
                "post_id": submission.id,
                "title": submission.title,
                "selftext": submission.selftext,
                "score": submission.score,
                "num_comments": submission.num_comments,
                "created_utc": submission.created_utc,
                "created_datetime": created_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "created_date": created_dt.strftime("%Y-%m-%d"),
                "url": submission.url,
                "permalink": f"https://www.reddit.com{submission.permalink}",
            }
        )

    return pd.DataFrame(rows)

# =========================
# 3) 실행 예시
# =========================
if __name__ == "__main__":
    # 예시:
    # wallstreetbets / stocks / investing 같은 서브레딧에서
    # AAPL 관련 글 수집
    df = collect_reddit_posts(
        subreddit_name="stocks",
        search_keyword="AAPL OR Apple",
        limit=50,
        sort_type="new",
    )

    print(df.head())
    print(f"\n수집된 게시글 수: {len(df)}")

    # CSV 저장
    df.to_csv("reddit_posts_aapl.csv", index=False, encoding="utf-8-sig")
    print("\n파일 저장 완료: reddit_posts_aapl.csv")