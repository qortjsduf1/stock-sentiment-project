from transformers import pipeline

# 감정 분석 모델 불러오기
sentiment_analyzer = pipeline("sentiment-analysis")

# 테스트 문장
texts = [
    "Stock prices are expected to rise strongly.",
    "The company reported terrible earnings."
]

# 결과 출력
for text in texts:
    result = sentiment_analyzer(text)[0]
    print(f"Text: {text}")
    print(f"Label: {result['label']}, Score: {result['score']}\n")