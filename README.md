# Return Risk Predictor

I built this project after reading a Myntra research paper (arXiv:1906.12128) that described how they predict product returns *before* a customer even places an order. The idea stuck with me — most e-commerce ML is reactive, this was proactive.

This is my attempt to replicate and understand that system using publicly available data.

---

## Why this problem?

Fashion returns cost companies billions every year. The standard approach is to analyze returns after they happen and adjust inventory or policies. Myntra's paper proposed something different — predict at the cart page whether this specific customer is likely to return this specific item, and intervene before the order is placed.

That's a fundamentally different problem, and a much harder one.

---

## Dataset

I couldn't get Myntra's data (it's private). After trying several alternatives, I landed on the **Rent The Runway dataset** from UCSD's Julian McAuley research group. It's the closest public dataset to what the paper describes — it has user IDs, item IDs, clothing sizes, body measurements, and crucially, a `fit` column that tells you whether the item was too small, too large, or fit correctly.

I used `fit != "fit"` as a proxy for return. It's not perfect — this is rental data, not purchase data — but the signal is real.

```
192,544 transactions
105,571 unique users
5,850 unique items
26.2% return rate (fit mismatch)
2011–2017
```

---

## What I built

Three components feed into a single prediction:

**Customer history** — how often has this user returned things before? Calculated using an expanding window (only past orders, not future ones) to avoid leakage.

**Item history** — how often does this specific item get returned? This turned out to be the strongest signal by far (53% feature importance).

**Fit signal** — how much is the customer deviating from their usual size? If someone always orders size 8 and suddenly orders size 14, that's a flag.

These feed into an XGBoost model wrapped in a sklearn Pipeline with proper imputation and scaling.

---

## The part that took longest — avoiding leakage

This was harder than I expected. My first version got AUC 0.9988 and I thought I'd built something great. I hadn't.

The `fit` column was in my features — it directly encodes return. Fixed that. Still 0.95. The random train/test split was leaking future return rates into past features. Switched to time-based split (train pre-2017, test 2017 onwards). Still looked inflated with BPR embeddings because I'd trained them on return labels. Removed them from the final model.

Final honest AUC: **0.62**. Not impressive on paper. But it's real.

---

## Results

| Metric | Value |
|--------|-------|
| K-Fold Average AUC | 0.71 |
| Final Test AUC | 0.62 |
| Return Recall | 0.54 |
| Test Accuracy | 60.3% |

The gap between CV and test AUC is worth noting — there's some distribution shift between pre and post 2017 data.

---

## What didn't work

**BPR embeddings** — I trained them following the paper but including them inflated AUC to 0.99 because they encode return labels directly. Couldn't find a clean way to use them without leakage given the dataset structure.

**Height data** — RTR has height data but I lost it during a CSV conversion step. Discovered this when 100% of values were NaN. Would fix this in a real pipeline by saving cleaned data at the right stage.

**AUC ceiling** — Hit ~0.62 and couldn't push further with pre-rental features only. The paper achieves better results because Myntra has brand-specific size charts, item measurements, and real-time cart data. I don't.

---

## Feature importance

After training, item_return_rate dominated at 53% importance. This means the model leans heavily on how often an item has been returned historically, which makes intuitive sense but also means it underweights customer behavior. A chronic returner ordering a popular item gets predicted as low risk — a known weakness documented in my analysis.

---

## Stack

| Component | Technology |
|-----------|------------|
| Data Processing | Pandas, NumPy |
| ML Pipeline | Scikit-learn |
| Model | XGBoost |
| BPR Training | PyTorch |
| API | FastAPI |
| Dashboard | Streamlit |
| Version Control | Git |

---

## Running it

```bash
# Install dependencies
pip install -r requirements.txt

# Terminal 1 — start API
cd api
python main.py

# Terminal 2 — start dashboard
cd dashboard
streamlit run app.py
```

Dashboard → `http://localhost:8501`
API docs → `http://localhost:8000/docs`

---

## Project structure

```
return-risk-predictor/
├── data/
│   ├── renttherunway.csv
│   ├── train_processed.csv
│   └── test_processed.csv
├── notebooks/
│   ├── data_setup.ipynb
│   ├── eda.ipynb
│   ├── feature_engineering.ipynb
│   ├── bpr_training.ipynb
│   └── dnn_training.ipynb
├── models/
│   └── final_pipeline.pkl
├── api/
│   └── main.py
├── dashboard/
│   └── app.py
└── requirements.txt
```

---

## Key learnings

Data leakage is subtle. I spent more time debugging fake high AUC scores than actually building the model. Time-based splits, expanding windows, and careful feature construction all matter more than model choice.

Feature importance matters more than model complexity. Switching from DNN to XGBoost made almost no difference to AUC. Adding item_return_rate moved it from 0.53 to 0.62. The signal is in the data, not the algorithm.

Class imbalance needs explicit handling. Without WeightedRandomSampler, the model predicted "not returned" for everything and got 72% accuracy while being completely useless for the actual task.

---

## Reference

Kedia, S., Madan, M., & Borar, S. (2019). *Early Bird Catches the Worm: Predicting Returns Even Before Purchase in Fashion E-commerce.* arXiv:1906.12128