📊 Stock Sentiment Analysis Project

📌 프로젝트 개요

본 프로젝트는 뉴스 텍스트의 감정 분석을 기반으로 주가의 상승/하락을 예측하는 데이터사이언스 프로젝트이다.
텍스트 데이터와 금융 데이터를 결합하여, 감정 정보가 시장 움직임에 어떤 영향을 미치는지 분석하는 것을 목표로 한다.

⸻

🎯 프로젝트 목표
	•	뉴스 데이터의 감정 분석 수행
	•	감정 점수와 주가 데이터 결합
	•	머신러닝 모델을 활용한 주가 방향 예측
	•	기존 방식(VADER)과 딥러닝 기반 방식(BERT) 비교

⸻

🧠 사용 기술
	•	Python
	•	pandas: 데이터 처리
	•	yfinance: 주가 데이터 수집
	•	scikit-learn: 머신러닝 모델
	•	matplotlib: 시각화
	•	vaderSentiment: 규칙 기반 감정 분석
	•	transformers (BERT): 딥러닝 기반 감정 분석
   프로젝트 구조
   stock_project/
│
├── stock_sentiment_project.py   # VADER 기반 감정 분석
├── bert_sentiment.py            # BERT 감정 분석 테스트
├── bert_stock_project.py        # BERT 기반 주가 예측
├── reddit_collect.py            # (확장) 커뮤니티 데이터 수집 코드
├── news_data.csv                # 뉴스 데이터
└── .gitignore
⚙️ 프로젝트 과정

1️⃣ 데이터 수집
	•	뉴스 데이터(csv) 사용
	•	yfinance를 통해 주가 데이터 수집

2️⃣ 감정 분석
	•	VADER를 활용한 기본 감정 분석
	•	BERT 모델(distilBERT)을 활용한 고도화된 감정 분석

3️⃣ 데이터 결합
	•	날짜 기준으로 감정 점수와 주가 데이터 병합

4️⃣ 예측 모델
	•	RandomForestClassifier를 사용하여 다음날 주가 상승/하락 예측

5️⃣ 시각화
	•	주가 흐름 그래프 출력

⸻

📈 결과
	•	기본 모델 정확도: 약 57%
	•	감정 분석 기반으로 주가 방향 예측 가능성 확인
	•	BERT 적용을 통해 모델 고도화 수행

⸻

🚀 프로젝트 확장
	•	Reddit / 커뮤니티 데이터 활용 감정 분석
	•	다양한 모델 (LSTM, Transformer) 적용
	•	다중 변수(거래량, 경제지표) 추가
	•	실제 투자 전략 시뮬레이션

⸻

💡 배운 점
	•	텍스트 데이터와 금융 데이터 결합 방법 이해
	•	감정 분석 모델(VADER vs BERT)의 차이 경험
	•	머신러닝 모델 학습 및 평가 과정 이해
	•	Git/GitHub를 활용한 프로젝트 관리 경험
  📎 실행 방법
  pip install pandas yfinance scikit-learn matplotlib transformers torch
python3 bert_stock_project.py
🧾 한 줄 요약

뉴스 감정 데이터를 활용하여 주가 방향을 예측하는 AI 기반 금융 데이터 분석 프로젝트
:::<img width="2940" height="1912" alt="image" src="https://github.com/user-attachments/assets/09d000d0-927d-42d4-b909-85aeb79d33a3" />
<img width="2940" height="1912" alt="image" src="https://github.com/user-attachments/assets/76a7de29-a8ee-4e3f-be53-0c3141603b11" />
