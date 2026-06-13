# HSG Sentiment And Stock Volatility

Du an nay merge du lieu HSG da thu thap, lam sach, cham sentiment theo quy tac,
cap nhat gia, chay hoi quy OLS-HAC, tao bieu do va sinh bao cao Word.

## Du lieu dau vao

Hai dau vao chinh la:

- `data/raw/news/*.csv` va `data/raw/social/*.csv`
- Du lieu gia HSG tu vnstock, co fallback sang file gia da luu

Toan bo du lieu cu trong `data/` duoc giu nguyen.

## Chay du an

Dung Python 3.11 portable kem theo du an:

```powershell
.\.python311\python.exe run_pipeline.py
```

Bo qua viec tao bao cao Word:

```powershell
.\.python311\python.exe run_pipeline.py --skip-report
```

## Cac buoc hien tai

1. `src.collectors.merge_articles`: merge cac CSV da crawl.
2. `src.preprocess.prepare_articles`: lam sach va loc bai HSG.
3. `src.sentiment.auto_label`: tao file nhan quy tac.
4. `src.sentiment.predict`: cham sentiment.
5. `src.prices.fetch_prices`: cap nhat gia HSG.
6. `src.analysis.research_outputs`: ghep gia, tao lead/lag va chay OLS-HAC.
7. `src.analysis.make_charts`: tao bieu do.
8. `src.report.build_report`: tao bao cao Word.

## Output chinh

- `data/processed/sentiment_articles.csv`
- `data/processed/daily_sentiment.csv`
- `data/processed/price_sentiment_comparison.csv`
- `data/processed/regression_results_detailed.csv`
- `outputs/excel/research_evidence.xlsx`
- `outputs/charts/`
- `outputs/report/`

Neu mot output dang mo trong Excel hoac Word, pipeline se ghi sang file co timestamp
thay vi ghi de file dang bi khoa.
