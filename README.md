# Heart Disease Risk Model

**Can routine checkup data predict who will develop coronary heart disease within 10 years?** This project takes 4,240 patient records from the Framingham Heart Study dataset through data cleaning, class balancing, logistic regression and evaluation.

**The answer:** only weakly. The model ranks patients better than chance (ROC AUC 0.64), but it raises too many false alarms, so the project recommends against using it for real predictions.

`Python` `pandas` `scikit-learn` `statsmodels` `imbalanced-learn` `seaborn`

*Graduate team project for DSS 740 at Saint Joseph's University. This repo contains only my part of the work: the data cleaning and the logistic regression model. My teammates' models are not included.*

## Results

The test set has 732 patients the model never saw in training, 116 of whom developed heart disease.

| Metric | Tuned logistic regression |
|---|---|
| ROC AUC | 0.64 |
| Recall (share of heart disease cases caught) | 56% (65 of 116) |
| Precision (share of flagged patients who were cases) | 22% (65 of 300) |
| Accuracy | 61% |

| ROC curve | Confusion matrix |
|---|---|
| ![ROC curve with an area of 0.64](images/roc-curve.png) | ![Confusion matrix: 381 true negatives, 235 false positives, 51 false negatives, 65 true positives](images/confusion-matrix.png) |

The ROC curve shown is from the stepwise model. The tuned model's is nearly the same (AUC 0.640, compared with 0.644).

**Why accuracy is misleading here:** predicting "no heart disease" for everyone would score 84% on this test set and catch nobody. That's why precision, recall and AUC matter more for this problem.

## Approach

1. **Explore.** Checked missing values, distributions and correlations across 15 features. Glucose had the most gaps, missing in about 9% of records.
2. **Fill missing values.** Used the median for skewed measurements and the most common value for education. Missing cigarettes per day became 0 for non-smokers and the smokers' median for smokers.
3. **Handle outliers.** Removed 581 records (13.7%) using the 1.5 × IQR rule, leaving 3,659.
4. **Reduce overlap.** Systolic and diastolic blood pressure were strongly correlated (0.76), so the more skewed one, systolic, was dropped.
5. **Balance the classes.** Only about 15% of patients developed heart disease, so SMOTE was applied to the training data only. The test set kept its real proportions.
6. **Model and tune.** Fitted a logistic regression with backward stepwise selection, then tuned a second version with a 5-fold grid search.

Stepwise selection kept six features: sex, age, smoking status, cigarettes per day, hypertension history and diastolic blood pressure.

## What I would do differently

- **Prevent data leakage.** Fill missing values, scale and remove outliers using the training data only, and run SMOTE inside each cross-validation fold. The cross-validated accuracy (68%) is higher than the test accuracy (61%), which may partly reflect this.
- **Keep the outliers.** Very high glucose or blood pressure can be a real warning sign, and removing those records may discard some of the highest-risk patients.
- **Add an intercept to the stepwise model.** It was fitted without one, so its coefficients shouldn't be read as the effect of each risk factor.
- **Choose the threshold on purpose.** Missing a case usually costs more than a false alarm, so the 0.5 cutoff should be tuned for recall.
- **Compare other models.** Tree-based models could pick up interactions that logistic regression misses.

## Repository guide

| File | What it is |
|---|---|
| [`DSS 740 Final Project.ipynb`](DSS%20740%20Final%20Project.ipynb) | **Start here.** The full analysis, with charts and conclusions |
| [`FraminghamDataCleaning.py`](FraminghamDataCleaning.py) | Reusable class for exploring, cleaning and scaling the data |
| [`framingham_heart_study.csv`](framingham_heart_study.csv) | The dataset |
| [`Data Dictionary/`](Data%20Dictionary/Heart%20Study%20Data%20Dictionary.csv) | What each column means |
| `LogitModel.ipynb`, `LogitBranch/`, `DecisionTree (1).ipynb`, `Archive/` | Earlier drafts and experiments, not part of the final results |

## Run it yourself

```bash
git clone https://github.com/ChrisNap-000/heart-disease-risk-model.git
cd heart-disease-risk-model
pip install "pandas<3" numpy scipy matplotlib seaborn missingno statsmodels scikit-learn imbalanced-learn notebook
jupyter notebook "DSS 740 Final Project.ipynb"
```

Run the cells in order. When asked whether to remove outliers, type `yes` to match the results above.

## Data

Framingham Heart Study dataset, obtained from Kaggle: 4,240 patients, 15 features and one target, `TenYearCHD`. This is a learning project, not medical advice.
