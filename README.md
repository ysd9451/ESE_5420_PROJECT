# Predicting Online Shopper Purchase Intent: Feature-Group Contributions

Code, results and paper source for *Predicting Online Shopper Purchase Intent: Feature-Group Contributions to Regularized Logistic Regression and Gradient Boosting* (Yilun Lu, Shengdong Yao, Xinyue Zhang).

The project asks how much average precision (AP) each feature group of the UCI [Online Shoppers Purchasing Intention](https://doi.org/10.24432/C5F88Q) dataset (CC BY 4.0) gives an L2 logistic regression baseline, and whether random forest and XGBoost change that picture. It is a session-level analysis of finished sessions, not a real-time prediction.

## Repository layout

| Path | Contents |
|---|---|
| `5420_project_3_final.ipynb` | The full analysis. Phases 1-6: data inspection, split, EDA, feature sets, forward selection. Phases 7-10: development run (baselines, trees, repeated test-set scoring). **Phase 11: the three final models scored on the test set** (thresholds, paired bootstrap, CV permutation importance). **Phase 12: nested cross-validation, the main comparison in the paper**, plus 12.1 Holm-adjusted p-values. |
| `results/` | CSV outputs. `nested_cv_*.csv` are the Phase 12 results, `final_*.csv` the Phase 11 results; both are reported in the paper. |
| `figures/` | Figures written by the notebook (`nested_cv_ap_by_group.png` and `final_s3_pr_curves.png` are used in the paper). |
| `paper/` | LaTeX source (`neurips_2026.tex`, `refs.bib`, `numbers*.tex`), the NeurIPS 2026 style file, and the compiled `draft.pdf`. |

The dataset is not stored here. The notebook downloads it from UCI with `ucimlrepo` (dataset id 468).

## Reproducing the results

```bash
pip install -r requirements.txt
jupyter notebook 5420_project_3_final.ipynb   # Restart Kernel and Run All
```

- Run the notebook from the repository root. It writes to `results/`, `figures/` and `paper/numbers*.tex`.
- Random seeds are fixed (`42`), including the train/test split, which is checked against stored SHA-256 hashes of the index arrays.
- Running every cell takes roughly 2 hours, of which Phase 12 (nested CV, many random-search fits) is about 75 minutes on an 18-core machine. Internet access is needed for the dataset download.
- Phase 12.1 only reads `results/nested_cv_fold_scores.csv`, so it runs in seconds after Phase 12.
- The notebook may print joblib `KeyError` messages about temporary folders on Windows when parallel workers shut down. They are harmless.

## Evaluation protocol (summary)

- Group-aware stratified 80/20 split keyed on the full predictor pattern, so identical sessions never straddle train and test.
- **Main comparison: nested cross-validation on the training data.** The outer loop has 5 grouped folds used only for scoring; inside each outer training part, `C`, the random-forest and XGBoost searches, and the forward selection are all repeated from scratch with 5 inner folds. The test set is never used here.
- Differences between configurations use per-fold paired differences with an approximate 95% corrected resampled t interval (Nadeau and Bengio). The two primary comparisons (RF and XGBoost against L2 logistic regression on the combined features) also get Holm-adjusted p-values. When an interval contains zero, the paper reports that no significant difference was detected.
- **Test set:** used only to check the three final models on the combined features, with a paired bootstrap (1,000 resamples shared by both models). It was inspected during development, so the paper treats it as a consistency check, not a blind test. The notebook's final pass also scores other feature sets; no conclusion in the paper uses those.

## Main results

Nested CV AP (mean over 5 outer folds; majority-class floor 0.155):

| Feature set | L2 logistic regression | Random forest | XGBoost |
|---|---|---|---|
| Session context (S1) | 0.272 | 0.273 | 0.272 |
| Browsing behaviour (S2) | 0.287 | 0.312 | 0.306 |
| Combined (S3) | 0.332 | 0.373 | 0.368 |

- The combined set has the highest mean AP for all three models. For logistic regression its gain over browsing alone is not statistically significant, and no significant difference was detected between session context and browsing.
- On the combined features, random forest improves on logistic regression by +0.0411 (95% CI [+0.0110, +0.0712]) and XGBoost by +0.0364 ([+0.0055, +0.0673]). Holm-adjusted p = 0.039 for both; under the more conservative Bonferroni correction the XGBoost difference (p = 0.062) would not reach 0.05. No significant difference between the two ensembles was detected.
- Test set (combined features): logistic regression 0.3238, random forest 0.3819, XGBoost 0.3732; paired differences from logistic regression +0.0581 [+0.0298, +0.0857] and +0.0494 [+0.0183, +0.0768].

Full tables are in `results/nested_cv_*.csv` and `results/final_*.csv`.

## Building the paper

```bash
cd paper
pdflatex neurips_2026.tex && bibtex neurips_2026 && pdflatex neurips_2026.tex && pdflatex neurips_2026.tex
```

`paper/numbers.tex`, `numbers_nested.tex` and `numbers_pvalues.tex` are generated by the notebook and hold most numbers quoted in the paper. If you re-run the notebook, copy `figures/nested_cv_ap_by_group.png` and `figures/final_s3_pr_curves.png` into `paper/figures/` before compiling. A few numbers in the text (permutation-importance values, the OLS/ridge appendix table, and the hyperparameter table) are typed by hand and should be checked against the notebook output after a re-run. The project video link is a placeholder on the first page (`\videourl` in `neurips_2026.tex`).

## Notes

- Tested with Python 3.14.4 and the versions in `requirements.txt`.
- No license has been chosen yet. All rights reserved by the authors unless a license file is added.
