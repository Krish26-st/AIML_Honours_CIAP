# Hypertension risk prediction with machine learning

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Krish26-st/AIML_Honours_CIAP/blob/main/hypertension_risk_prediction.ipynb)

This project predicts whether a person has hypertension from age, sleep, stress, salt intake, medical history and similar health data. It compares logistic regression with a random forest, then uses permutation importance to see which inputs the model relies on.

It is a student project and is not meant for medical use.

## Results

Scores on a held-out test set of 397 records (20% of the data):

| Model | Accuracy | F1 (weighted) | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| Logistic regression | 0.87 | 0.87 | 0.954 | 0.961 |
| Random forest | 0.95 | 0.95 | 0.992 | 0.993 |

| Random forest ROC curve | Random forest precision-recall curve |
|---|---|
| ![ROC curve](assets/roc_curve.png) | ![Precision-recall curve](assets/precision_recall_curve.png) |

### What the model relies on

Permutation importance measures how much the model's score drops when one column is shuffled. A larger number means the model depends more on that column.

| Input | Importance |
|---|---|
| Blood pressure history | 0.229 |
| Family history | 0.124 |
| Age | 0.107 |
| Smoking status | 0.089 |
| Stress score | 0.070 |
| BMI | 0.048 |
| Salt intake | 0.043 |
| Sleep duration | 0.038 |
| Exercise level | 0.000 |
| Medication | -0.006 |

The values come from the notebook's saved run. The names differ from the notebook's chart, which labels them incorrectly (see [known issues](#known-issues)).

## Data

`hypertension_dataset.csv` has 1,985 records with 10 inputs and one target, `Has_Hypertension` (1,032 yes, 953 no).

| Column | Type |
|---|---|
| `Age` | number |
| `Salt_Intake` | number |
| `Stress_Score` | number |
| `Sleep_Duration` | number |
| `BMI` | number |
| `BP_History` | category |
| `Medication` | category |
| `Family_History` | category |
| `Exercise_Level` | category |
| `Smoking_Status` | category |

## Method

1. Fill missing numbers with the median and missing categories with the most common value.
2. Standardise the numeric columns and one-hot encode the categories.
3. Split the data 80/20, keeping the same share of positive cases in both parts.
4. Train logistic regression and a random forest (100 trees, maximum depth 10), both with balanced class weights.
5. Compare the two on the test set and keep the one with the higher ROC-AUC.

## How to run

In Google Colab, open the notebook with the badge above, upload `hypertension_dataset.csv` to the session, and run all cells.

To run it on your own computer:

```bash
git clone https://github.com/Krish26-st/AIML_Honours_CIAP.git
cd AIML_Honours_CIAP
pip install -r requirements.txt
jupyter notebook hypertension_risk_prediction.ipynb
```

The last cell saves the chosen model to `hypertension_model.pkl`.

## Known issues

- The feature importance chart has the wrong names on its bars. Permutation importance returns one value per original column, but the notebook pairs those values with the one-hot encoded names.
- pandas reads the text `None` in the `Medication` column as a missing value. The 799 affected records are then filled with the most common medication, `Beta Blocker`.
- The SHAP step does not run. `TreeExplainer` is given the whole scikit-learn pipeline, which it does not support, so the notebook prints a message and skips the plots.

## Files

| File | Contents |
|---|---|
| [`hypertension_risk_prediction.ipynb`](hypertension_risk_prediction.ipynb) | Analysis and models |
| [`hypertension_dataset.csv`](hypertension_dataset.csv) | Dataset |
| [`AIML_HONOURS_Report.pdf`](AIML_HONOURS_Report.pdf) | IEEE-style report with background and references |
| [`assets/`](assets) | Figures used in this README |

Some results in the report differ from the notebook's saved output. This README follows the notebook.

## Author

Krish R. Nisar, Department of Computer Engineering (AIML), Shah & Anchor Kutchhi Engineering College, Mumbai
