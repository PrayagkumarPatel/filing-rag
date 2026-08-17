# 10-K / Earnings Call LLM Analysis Tool

RAG pipeline over SEC filings and earnings call transcripts. Answers
valuation questions and summarizes risk factors, grounded in filing text.
Free stack only: Groq (inference), sentence-transformers + ChromaDB
(retrieval), yfinance (market data). No fine-tuning.

## Setup
1. `python3 -m venv venv && source venv/bin/activate`
2. `pip install -r requirements.txt`
3. `cp .env.example .env` and add your Groq API key
4. See `scripts/` for the pipeline, run in numeric order.
