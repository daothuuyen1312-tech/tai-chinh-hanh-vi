# HSG Sentiment And Stock Volatility

Du an nay merge du lieu HSG da thu thap, lam sach, cham sentiment theo quy tac,
cap nhat gia, chay hoi quy OLS-HAC, du bao phien ke tiep va tao bieu do.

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

Thu thap them du lieu HSG, muc tieu khoang 6.000 bai trong giai doan
`2016-01-01` den `2026-12-31`, sau do chay toan bo pipeline:

```powershell
.\.python311\python.exe run_pipeline.py --collect --target-articles 6000
```

## Notebook ket qua

Notebook da chay san, co bang bieu va nam mo hinh OLS-HAC:

```text
notebooks/bao_cao_ket_qua_HSG.ipynb
```

Tao lai notebook va nhung ket qua moi nhat tu cac file trong `data/processed`:

```powershell
.\.python311\python.exe notebooks\build_hsg_results_notebook.py
```

Khi chay tung cell trong VS Code/Jupyter, chon mot Python kernel da cai cac goi
trong `requirements.txt`.

Collector lay tin tu Google News RSS (giu ten tung nha xuat ban) va bai thao luan
F247. Trang thai truy van duoc luu trong `data/state/article_collection.sqlite`
de lan chay sau khong tai lai cac khoang lich su da hoan tat.

## Cac buoc hien tai

1. `src.collectors.extract_f319_posts`: tach HTML F319 thanh tung bai dang.
2. `src.collectors.merge_articles`: merge cac CSV da crawl.
3. `src.preprocess.prepare_articles`: lam sach, khoi phuc ngay va loc bai HSG.
4. `src.sentiment.auto_label`: tao file nhan quy tac.
5. `src.sentiment.predict`: cham sentiment.
6. `src.prices.fetch_prices`: cap nhat gia HSG.
7. `src.analysis.research_outputs`: ghep gia, tao lead/lag va chay OLS-HAC.
8. `src.analysis.forecast_sentiment`: backtest va du bao phien HSG ke tiep.
9. `src.analysis.make_charts`: tao bieu do.

## Du bao phien ke tiep tu sentiment

Chay rieng mo hinh du bao:

```powershell
.\.python311\python.exe -m src.analysis.forecast_sentiment
```

Mo hinh du bao log return, gia dong cua va xac suat tang cua phien giao dich
ke tiep. Du lieu duoc chia 80/20 theo thoi gian, khong shuffle. Ket qua so sanh
ba dac ta: chi sentiment, chi lich su thi truong, va sentiment ket hop thi
truong. Sentiment cuoi tuan duoc gan vao phien giao dich gan nhat de du bao
phien sau, nen khong dung thong tin sau ngay muc tieu.

## Output chinh

- `data/processed/sentiment_articles.csv`
- `data/processed/daily_sentiment.csv`
- `data/processed/price_sentiment_comparison.csv`
- `data/processed/regression_results_detailed.csv`
- `data/processed/hsg_forecast_metrics.csv`
- `data/processed/hsg_forecast_test_predictions.csv`
- `outputs/excel/research_evidence.xlsx`
- `outputs/excel/hsg_sentiment_forecast.xlsx`
- `outputs/evidence/hsg_latest_forecast.json`
- `outputs/models/hsg_sentiment_forecast.joblib`
- `outputs/charts/`

Neu mot output dang mo trong Excel, pipeline se ghi sang file co timestamp
thay vi ghi de file dang bi khoa.
