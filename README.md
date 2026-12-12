# Hypertension risk prediction with machine learning

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Krish26-st/AIML_Honours_CIAP/blob/main/hypertension_risk_prediction.ipynb)

This project predicts whether a person has hypertension from age, sleep, stress, salt intake, medical history and similar health data. It compares logistic regression with a random forest, then uses permutation importance and SHAP to see which inputs the model relies on.

It is a student project and is not meant for medical use.

## Results

Scores on a held-out test set of 397 records (20% of the data):

| Model | Accuracy | F1 (weighted) | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| Logistic regression | 0.88 | 0.88 | 0.954 | 0.961 |
| Random forest | 0.95 | 0.95 | 0.991 | 0.992 |

| Random forest ROC curve | Random forest precision-recall curve |
|---|---|
| ![ROC curve](assets/roc_curve.png) | ![Precision-recall curve](assets/precision_recall_curve.png) |

### What the model relies on

Permutation importance measures how much the model's score drops when one column is shuffled. Blood pressure history matters most, followed by family history and age.

![Permutation feature importance](assets/permutation_importance.png)

SHAP shows the direction of each effect. In this model, a history of hypertension, older age, higher stress, smoking and a family history push the predicted risk up. Very short sleep, high BMI and high salt intake also raise it. Exercise level and medication make little difference.

![SHAP summary plot](assets/shap_summary.png)

These are patterns the model learned from this dataset. They do not show cause and effect.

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
| `Medication` | category (`None` means no medication) |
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

## Files

| File | Contents |
|---|---|
| [`hypertension_risk_prediction.ipynb`](hypertension_risk_prediction.ipynb) | Analysis and models |
| [`hypertension_dataset.csv`](hypertension_dataset.csv) | Dataset |
| [`AIML_HONOURS_Report.pdf`](AIML_HONOURS_Report.pdf) | IEEE-format report with method, results and references |
| [`report/`](report) | LaTeX source and figures for the report |
| [`assets/`](assets) | Figures used in this README |

To rebuild the report, run `latexmk -pdf report.tex` inside `report/`. It needs a LaTeX installation with the IEEEtran class.

## Author

Krish R. Nisar, Department of Computer Engineering (AIML), Shah & Anchor Kutchhi Engineering College, Mumbai
