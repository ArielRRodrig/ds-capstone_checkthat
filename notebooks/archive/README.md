# Archived notebooks

Earlier or exploratory versions, kept for reference. They are superseded by the numbered notebooks in
`notebooks/` and are not maintained: some read data that is not in this repo.

| Notebook | What it is |
|---|---|
| `LogisticReg_classifier_embeddings-only_task1A.ipynb` | The original logistic-regression search (100 draws, 6-fold CV) whose best parameters (`saga`, `l1_ratio=0.89`, `C=0.03`) are used by `modeling/train.py` and reported in `01_SUMMARY`. |
| `LogisticReg_classifier_embeddings-only_task1A_REVISED.ipynb` | Longer revision of the above. It adds inference on the Covid-19 Twitter dataset (Chakraborty, Apr–Jun 2020; not included) and UMAP / DBSCAN / k-means clustering of the predicted check-worthy tweets. |
| `LogReg_classifier_task1A.ipynb` | First logistic-regression baseline: embeddings + TF-IDF/SVD features with `GridSearchCV`. |
