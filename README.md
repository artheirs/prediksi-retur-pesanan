# Prediksi Retur Pesanan

Aplikasi Streamlit untuk memperkirakan apakah sebuah pesanan e-commerce akan diajukan retur.

Model yang dipakai adalah Logistic Regression dengan 11 fitur, dilatih dari dataset [BK_DS_Ecommerce_Return](https://www.kaggle.com/datasets/muhaldo/bk-ds-ecommerce-return). Hasil pada data uji: accuracy 85,1%, precision 68,5%, recall 74,5%, F1-score 71,4%.

## Menjalankan di komputer

```
pip install -r requirements.txt
streamlit run app.py
```
