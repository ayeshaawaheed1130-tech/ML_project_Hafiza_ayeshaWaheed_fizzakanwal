# Comparative Analysis of Machine Learning Models for Hotel Booking Cancellation Prediction

**Group members:** Hafiza Ayesha Waheed (SAP ID 70148813) · Fiza Kanwal (SAP ID 70148811)

**Question:** can the details that are known *when a booking is made* predict whether the booking will be
cancelled?

## Dataset

Hotel Booking Demand (Antonio, de Almeida & Nunes, *Data in Brief*, 2019,
[doi:10.1016/j.dib.2018.11.126](https://doi.org/10.1016/j.dib.2018.11.126)). It contains 119,390 bookings
for a resort hotel and a city hotel in Portugal, with arrivals from July 2015 to August 2017.
After cleaning, 86,637 bookings remain, 27.7% of them cancelled. Column-by-column details are in
[Dataset/Dataset_Information.txt](Dataset/Dataset_Information.txt).

## Folder structure

```
Code/ML_Project.ipynb              main notebook: code, charts and explanations
Code/Python_Files/ml_project.py    the same code as a Python script (cells marked with "# %%")
Code/requirements.txt              library versions used
Dataset/hotel_bookings.csv         the data
Dataset/Dataset_Information.txt    source, licence and how every column is used
Results/figures/                   all charts (PNG), numbered by notebook part
Results/tables/                    all result tables (CSV), numbered by notebook part
Report/ML_Project_Report.pdf       project report (IEEE style, 23 references)
Presentation/ML_Project_Presentation.pptx   15 slides with speaker notes
Links.txt                          dataset, video and GitHub links
Run_Project.bat                    double-click to set up and open the notebook (Windows)
```

## How to run

Tested on Windows 11 with Python 3.14.8.

**Easiest:** double-click `Run_Project.bat`. On a new computer it first creates a Python environment
and installs the libraries (needs internet, a few minutes). Then the notebook opens in your browser;
choose *Kernel → Restart Kernel and Run All Cells*.

**Manual alternative** (PowerShell, run from this folder):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r Code/requirements.txt
```

Open the notebook with `python -m notebook Code/ML_Project.ipynb` (or in VS Code) and choose **Run All**.
To run it without opening it:

```powershell
python -m nbconvert --to notebook --execute --inplace Code/ML_Project.ipynb --ExecutePreprocessor.timeout=3600
```

Or run the script: `python Code/Python_Files/ml_project.py`. A full run takes about 20 minutes on an
8-core laptop; most of that is hyperparameter tuning. Every random step uses `random_state = 42`, so the
numbers are the same on every run. Charts are written to `Results/figures` and tables to `Results/tables`.

## Method in short

1. **Cleaning:**
   - Removed 31,994 exact duplicate rows.
   - Removed bookings with 0 guests or 0 nights, and 2 impossible prices.
   - Filled missing `children` with 0 and missing `country` with "Unknown".
2. **Leakage control.** Only information available at booking time is used:
   - Five columns recorded after booking were removed: `reservation_status`, `reservation_status_date`,
     `assigned_room_type`, `booking_changes` and `required_car_parking_spaces`.
   - `country` is not used as an input, because the dataset paper says nationality is often only known
     at check-in.
3. **Inputs:** 25 columns: 14 numeric and 11 categorical, including a new `arrival_weekday`. Agent and
   company IDs are treated as categories.
4. **Split:** stratified 70/30 (60,645 training and 25,992 test bookings). The test set was used once,
   at the end.
5. **Pipeline:** `StandardScaler` for numeric columns and `OneHotEncoder` (categories with fewer than 100
   bookings grouped) for categorical ones. It sits inside each model's pipeline, so it is fitted on
   training folds only.
6. **Models:** a baseline that always predicts "not cancelled", plus Logistic Regression, Decision Tree,
   KNN, Random Forest and XGBoost. Class imbalance is handled with class weights (`scale_pos_weight` for
   XGBoost).
7. **Tuning:** `RandomizedSearchCV` with stratified 5-fold cross-validation, scored on F1. The best model
   was chosen by cross-validated F1.
8. **Evaluation:** accuracy, precision, recall, specificity, F1, ROC-AUC, PR-AUC and confusion matrices,
   plus ROC and precision-recall curves.
9. **Analysis:** threshold analysis, permutation importance, logistic-regression coefficients and error
   analysis.
10. **Extra checks:** the best model re-run with the leaky columns added, with `country` added, and on a
    time-based split.

## Main results (test set, 25,992 bookings)

| Model | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| Random Forest | 0.781 | 0.587 | 0.706 | 0.810 | 0.641 | 0.838 | 0.698 |
| **XGBoost** (chosen by cross-validation) | 0.777 | 0.578 | 0.717 | 0.800 | **0.640** | **0.840** | **0.709** |
| Decision Tree | 0.734 | 0.513 | 0.724 | 0.737 | 0.601 | 0.805 | 0.648 |
| Logistic Regression | 0.716 | 0.491 | 0.723 | 0.713 | 0.585 | 0.791 | 0.632 |
| KNN | 0.778 | 0.636 | 0.462 | 0.899 | 0.535 | 0.779 | 0.599 |
| Baseline (always "not cancelled") | 0.723 | 0.000 | 0.000 | 1.000 | 0.000 | 0.500 | 0.277 |

**Extra checks with the XGBoost settings**

| Setting | F1 | ROC-AUC |
|---|---|---|
| Main model (random 70/30 split) | 0.640 | 0.840 |
| With 3 post-booking columns added (leakage) | 0.675 | 0.874 |
| With `country` added | 0.708 | 0.897 |
| Time-based split (train before 25 Feb 2017, test after) | 0.588 | 0.770 |

**Answers to the project questions**

1. **Booking-time information beats the baseline.**
   - The baseline is 72.3% accurate but finds no cancellations.
   - XGBoost reaches F1 0.640 and ROC-AUC 0.840, and catches 71.7% of cancellations.
2. **The tree ensembles balance precision and recall best.**
   - XGBoost and Random Forest are practically tied (F1 0.640 / 0.641).
   - XGBoost is preferred: it has the best PR-AUC and ROC-AUC and overfits less.
3. **The most important features:**
   - The top five are lead time, number of special requests, travel agent, market segment and customer
     type.
   - Long lead times, previous cancellations and non-refundable deposits go with more cancellations.
   - Special requests and repeat stays go with fewer.

## Limitations

- **Two hotels, one period:** data from 2015–2017 in Portugal. The time-based check shows lower scores on
  later bookings, so a real model would need regular retraining.
- **Possible updates after booking:** some kept columns may still have been updated after booking (the
  dataset authors mention guests changing details at check-in).
- **Duplicates:** exact duplicates were removed as copies. If some were separate rooms of group bookings,
  the true cancellation share is higher than 27.7%.
- **Threshold:** the decision threshold (0.5) was checked for F1. A hotel would set it from its own costs
  of empty rooms and overbooking.
