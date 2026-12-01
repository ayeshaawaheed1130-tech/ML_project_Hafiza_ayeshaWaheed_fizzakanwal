# %% [markdown]
# # Comparative Analysis of Machine Learning Models for Hotel Booking Cancellation Prediction
#
# **Group members:** Hafiza Ayesha Waheed (SAP ID 70148813) · Fiza Kanwal (SAP ID 70148811)
#
# **Question:** can the details that are known *when a booking is made* predict whether the booking will be cancelled?
#
# **Dataset:** Hotel Booking Demand (Antonio, de Almeida & Nunes, *Data in Brief*, 2019, licence CC BY 4.0).
# It holds 119,390 bookings for a resort hotel and a city hotel in Portugal, with arrival dates from
# 1 July 2015 to 31 August 2017.
#
# **How to run:** open this notebook from the `Code` folder and choose *Run All*. Figures are saved to
# `Results/figures` and tables to `Results/tables`. The same code is in `Code/Python_Files/ml_project.py`.
#
# | Part | What it does |
# |---|---|
# | 1 | Setup |
# | 2 | Load the data |
# | 3 | Understand the data |
# | 4 | Clean the data |
# | 5 | Check for data leakage |
# | 6 | Exploratory data analysis (EDA) |
# | 7 | Prepare the model inputs |
# | 8 | Split into training and test sets (70/30, stratified) |
# | 9 | Preprocessing pipeline |
# | 10 | Baseline and five models with default settings (5-fold cross-validation) |
# | 11 | Hyperparameter tuning |
# | 12 | Final comparison on the test set |
# | 13 | Choosing the decision threshold |
# | 14 | Feature importance |
# | 15 | Error analysis |
# | 16 | Extra checks: leakage, country, time-based split |
# | 17 | Demo: predictions for five bookings |
# | 18 | Answers to the project questions |

# %% [markdown]
# ## 1. Setup
# Libraries, file paths, a fixed random seed (so every run gives the same numbers) and one chart style
# for all figures.

# %%
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

IN_NOTEBOOK = "ipykernel" in sys.modules
if not IN_NOTEBOOK:
    matplotlib.use("Agg")  # run as a plain script: save the figures, open no windows
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
from IPython.display import display
import time

import sklearn
import xgboost
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, make_scorer,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

RANDOM_STATE = 42
TARGET = "is_canceled"

# Find the project folder (the one that contains "Dataset"), wherever the code is started from
ROOT = Path.cwd().resolve()
while not (ROOT / "Dataset").is_dir() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
DATA_PATH = ROOT / "Dataset" / "hotel_bookings.csv"
FIG_DIR = ROOT / "Results" / "figures"
TAB_DIR = ROOT / "Results" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 160)

print("Python", sys.version.split()[0], "| numpy", np.__version__, "| pandas", pd.__version__,
      "| matplotlib", matplotlib.__version__, "| scikit-learn", sklearn.__version__,
      "| xgboost", xgboost.__version__)
print("Project folder:", ROOT)

# %%
# Chart style. In every figure blue = not cancelled and orange = cancelled
# (a colour pair that colour-blind readers can also tell apart).
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
CLASS_COLORS = {0: BLUE, 1: ORANGE}
CLASS_NAMES = {0: "Not cancelled", 1: "Cancelled"}
# Correlation colours: blue = negative, grey = none, red = positive
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_grey_red", ["#1c5cab", "#86b6ef", "#f0efec", "#f19c9b", "#b8302f"])
DIVERGING.set_bad("white")
# One blue for shares from 0% to 100% (confusion matrices)
SEQUENTIAL_BLUE = LinearSegmentedColormap.from_list(
    "blues", ["#f3f8fe", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
# One fixed colour per model in every model chart
MODEL_COLORS = {"Logistic Regression": "#1baf7a", "Decision Tree": "#eda100", "KNN": "#e87ba4",
                "Random Forest": "#008300", "XGBoost": "#6250d6"}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "font.size": 9, "text.color": INK,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlecolor": INK, "axes.titlepad": 8,
    "axes.labelsize": 9, "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.frameon": False, "legend.fontsize": 8,
    "figure.titlesize": 11, "figure.titleweight": "bold",
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def save_figure(fig, name):
    """Save the figure as Results/figures/<name>.png and show it in the notebook."""
    fig.savefig(FIG_DIR / f"{name}.png")
    if IN_NOTEBOOK:
        plt.show()
    else:
        plt.close(fig)


def save_table(table, name):
    """Save a table as Results/tables/<name>.csv (utf-8-sig so Excel shows the characters correctly)."""
    table.to_csv(TAB_DIR / f"{name}.csv", index=not isinstance(table.index, pd.RangeIndex),
                 encoding="utf-8-sig")


def rate_table(data, groups, min_bookings=0):
    """Number of bookings and cancellation rate (%) for each group."""
    table = data.groupby(groups, observed=True)[TARGET].agg(bookings="size", rate="mean")
    table["cancelled %"] = (100 * table.pop("rate")).round(1)
    return table[table["bookings"] >= min_bookings]


VALUE_LABEL_BOX = {"boxstyle": "square,pad=0.15", "facecolor": "white", "edgecolor": "none"}


def rate_bars(ax, table, title, overall, slots=None, xmax=112):
    """Horizontal bars of the cancellation rate per group; the dashed line is the overall rate.

    `slots` reserves room for that many bars, so panels with fewer groups keep the same bar thickness.
    """
    y = np.arange(len(table))
    ax.barh(y, table["cancelled %"], height=0.6, color=ORANGE)
    ax.set_yticks(y, [f"{group}\nn = {n:,}" for group, n in zip(table.index, table["bookings"])])
    ax.set_ylim((slots or len(table)) - 0.5, -0.5)  # first group at the top
    for yi, value in zip(y, table["cancelled %"]):
        ax.text(value + 1.2 * xmax / 100, yi, f"{value:.0f}%", va="center", fontsize=8, color=INK,
                bbox=VALUE_LABEL_BOX)
    ax.axvline(overall, color=INK_2, lw=0.9, ls=(0, (4, 3)))
    ax.set_xlim(0, xmax)
    ax.set_xticks([0, 25, 50, 75, 100] if xmax > 100 else np.arange(0, xmax + 1, 10))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelsize=7.5)
    ax.set_title(title)


def rate_panels(tables, headline, name, overall):
    """A 2 x 2 grid of rate_bars panels (four tables); each row is as tall as its longest panel."""
    items = list(tables.items())
    rows = [items[:2], items[2:]]
    slots = [max(len(table) for _, table in row) for row in rows]
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 1.8 + 0.36 * sum(slots)), height_ratios=slots,
                             layout="constrained")
    for r, row in enumerate(rows):
        for c, (title, table) in enumerate(row):
            rate_bars(axes[r, c], table, title, overall, slots=slots[r])
    fig.suptitle(headline, x=0.02, ha="left")
    fig.supxlabel(f"Cancellation rate (dashed line = all bookings, {overall:.1f}%)", fontsize=8, color=INK_2)
    save_figure(fig, name)

# %% [markdown]
# ## 2. Load the data
# One row is one booking. `is_canceled` is the target: 1 = cancelled, 0 = not cancelled.

# %%
df_raw = pd.read_csv(DATA_PATH)
print(f"{len(df_raw):,} bookings x {df_raw.shape[1]} columns")
display(df_raw.head())

# %% [markdown]
# ## 3. Understand the data
# ### 3.1 Column overview
# The type, the number of different values and the number of missing values in every column.

# %%
overview = pd.DataFrame({
    "type": df_raw.dtypes.astype(str),
    "unique values": df_raw.nunique(),
    "missing": df_raw.isna().sum(),
})
overview["missing %"] = (100 * overview["missing"] / len(df_raw)).round(2)
overview["example (first row)"] = df_raw.iloc[0].astype(str)
overview.index.name = "column"
save_table(overview, "03_column_overview")
display(overview)

# %% [markdown]
# ### 3.2 Target, duplicate rows and impossible values

# %%
n_rows = len(df_raw)
n_cancelled = int(df_raw[TARGET].sum())
print(f"Cancelled bookings: {n_cancelled:,} of {n_rows:,} ({n_cancelled / n_rows:.1%})")

duplicate = df_raw.duplicated()                 # True for the 2nd, 3rd, ... copy of a row
has_copy = df_raw.duplicated(keep=False)        # True for every row that has an identical twin
print(f"Exact duplicate rows: {duplicate.sum():,} ({duplicate.mean():.1%} of all rows)")
print(f"Cancellation rate of rows that have copies: {df_raw.loc[has_copy, TARGET].mean():.1%}")
print(f"Largest set of identical rows: {df_raw[has_copy].value_counts(dropna=False).max()} copies")

# %%
guests = df_raw["adults"] + df_raw["children"].fillna(0) + df_raw["babies"]
nights = df_raw["stays_in_weekend_nights"] + df_raw["stays_in_week_nights"]
problems = pd.Series({
    "No guests (adults + children + babies = 0)": (guests == 0).sum(),
    "No nights (weekend + week nights = 0)": (nights == 0).sum(),
    "Negative average daily rate (adr < 0)": (df_raw["adr"] < 0).sum(),
    "Extreme average daily rate (adr > 1,000)": (df_raw["adr"] > 1000).sum(),
    "Meal recorded as 'Undefined'": (df_raw["meal"] == "Undefined").sum(),
}, name="rows")
display(problems.to_frame())
top_two_adr = df_raw["adr"].nlargest(2)
print(f"ADR ranges from {df_raw['adr'].min():.2f} to {top_two_adr.iloc[0]:.2f}; "
      f"the second highest value is {top_two_adr.iloc[1]:.2f}")

# %% [markdown]
# **What this shows:** 37.0% of the raw bookings were cancelled. 31,994 rows (26.8%) are exact copies
# of another row. The rows that have copies were cancelled 58.4% of the time and one row appears 180
# times, so most copies are probably group bookings entered once per room. Missing values are rare
# except in `company` (94%) and `agent` (14%), where an empty value means the booking had no company
# or no travel agent. A few rows are impossible: 180 with no guests, 715 with no nights, one negative
# ADR, and one ADR of 5,400 (the next highest is 510).

# %% [markdown]
# ## 4. Clean the data
# These rules do not learn anything from the data, so applying them before the train/test split
# cannot leak information from the test set.
#
# 1. **Remove exact duplicate rows** (identical in all 32 columns, most likely group bookings).
#    If we kept them, copies of the same booking could land in both the training and the test set,
#    and the test score would look better than it really is.
# 2. **Remove bookings with 0 guests or 0 nights.** There is no stay to cancel, and the average daily
#    rate (price per night) cannot be calculated without nights.
# 3. **Remove impossible prices:** a negative average daily rate, and one rate of 5,400 that is
#    about ten times the next highest value.
# 4. **Fix values without removing rows:** missing `children` → 0, missing `country` → "Unknown",
#    meal "Undefined" → "SC" (the dataset paper says both mean *no meal package*).

# %%
df = df_raw.copy()
log = [{"step": "Raw data", "rows removed": 0, "rows left": len(df),
        "cancelled %": 100 * df[TARGET].mean()}]


def keep_rows(data, keep, step):
    """Keep the rows where `keep` is True and write the step into the cleaning log."""
    kept = data[keep]
    log.append({"step": step, "rows removed": len(data) - len(kept), "rows left": len(kept),
                "cancelled %": 100 * kept[TARGET].mean()})
    return kept


df = keep_rows(df, ~df.duplicated(), "Remove exact duplicate rows")
df = keep_rows(df, df["adults"] + df["children"].fillna(0) + df["babies"] > 0,
               "Remove bookings with 0 guests")
df = keep_rows(df, df["stays_in_weekend_nights"] + df["stays_in_week_nights"] > 0,
               "Remove bookings with 0 nights")
df = keep_rows(df, df["adr"].between(0, 1000), "Remove negative or extreme ADR")
df = df.reset_index(drop=True)

df["children"] = df["children"].fillna(0).astype(int)
df["country"] = df["country"].fillna("Unknown")
df["meal"] = df["meal"].replace("Undefined", "SC")

# A real date for the arrival (used for the timeline chart and the time-based check later)
df["arrival_date"] = pd.to_datetime(
    df["arrival_date_year"].astype(str) + "-" + df["arrival_date_month"] + "-"
    + df["arrival_date_day_of_month"].astype(str), format="%Y-%B-%d")

cleaning_log = pd.DataFrame(log).round(1)
save_table(cleaning_log, "04_cleaning_log")
display(cleaning_log)
print(f"Clean data: {len(df):,} bookings, {df[TARGET].mean():.1%} cancelled, "
      f"{df.isna().sum().loc[['children', 'country']].sum()} missing values left in children/country")

# %% [markdown]
# **What this shows:** cleaning removed 32,753 rows (27.4%), almost all of them duplicates, and
# 86,637 bookings remain. The cancellation rate falls from 37.0% to 27.7% because the copied rows were
# mostly cancelled bookings.

# %% [markdown]
# ## 5. Check for data leakage
# The model may only use information that exists **when the booking is made**. The dataset paper
# explains what each column means; five columns are filled in later, so they give the answer away:
#
# | Column | Why it leaks |
# |---|---|
# | `reservation_status`, `reservation_status_date` | the outcome itself (Canceled / No-Show / Check-Out) and the date it happened |
# | `assigned_room_type` | the room the guest finally received; a cancelled booking never arrives, so its room almost never changes |
# | `booking_changes` | counts changes made until check-in **or cancellation**, so it is only complete after the outcome |
# | `required_car_parking_spaces` | in practice filled in on arrival (see the chart) |
#
# The chart shows how strongly each one reveals the outcome. All five are removed before modelling.

# %%
LEAKY_COLUMNS = ["reservation_status", "reservation_status_date", "assigned_room_type",
                 "booking_changes", "required_car_parking_spaces"]

leak_groups = {
    "reservation_status": df["reservation_status"],
    "Assigned room vs reserved room": np.where(
        df["assigned_room_type"] == df["reserved_room_type"], "Same room", "Different room"),
    "booking_changes": np.where(df["booking_changes"] > 0, "1 or more changes", "No changes"),
    "required_car_parking_spaces": np.where(
        df["required_car_parking_spaces"] > 0, "1 or more spaces", "No parking"),
}
leak_table = pd.concat({name: rate_table(df, groups) for name, groups in leak_groups.items()},
                       names=["column", "group"])
save_table(leak_table, "05_leakage_check")
display(leak_table)

overall_rate = 100 * df[TARGET].mean()
leak_tables = {name: leak_table.xs(name, level="column").sort_values("cancelled %", ascending=False)
               for name in leak_groups}
rate_panels(leak_tables, "Columns recorded after booking reveal the outcome", "05_leakage_check", overall_rate)

leaky_backup = df[LEAKY_COLUMNS].copy()  # kept aside only for the leakage demonstration in part 16
df = df.drop(columns=LEAKY_COLUMNS)
print(f"Removed {len(LEAKY_COLUMNS)} leaky columns; {df.shape[1]} columns left (including the target and arrival_date)")

# %% [markdown]
# **What this shows:** `reservation_status` *is* the answer. Every Canceled and No-Show booking has
# `is_canceled` = 1 (so the target counts no-shows as cancellations) and every Check-Out has 0.
# Not one of the 7,290 bookings with a parking space was cancelled. Bookings that got a different room
# were cancelled only 4.8% of the time (vs 31.6%), and bookings with changes 15.6% (vs 30.4%).
# A model given these columns would look very accurate but could not be used when a new booking
# arrives, so all five are removed.
#
# **One more doubtful column: `country`.** The dataset paper warns that hotels often do not know the
# guest's correct nationality until check-in. Guests who arrive get their country corrected, while
# cancelled bookings keep whatever was entered first. So `country` partly reflects what happened at
# check-in. We keep it for the EDA (section 6.8) but leave it **out of the model inputs** (part 7),
# and test its effect separately in part 16.

# %% [markdown]
# ## 6. Exploratory data analysis (EDA)
# The charts use all cleaned bookings, but only to *describe* the data. Everything the models learn
# later (scaling, encoding, tuning) is fitted on the training set only.
#
# ### 6.1 Target distribution

# %%
fig, ax = plt.subplots(figsize=(7.5, 2.0), layout="constrained")
for row, target in enumerate([df_raw[TARGET], df[TARGET]]):
    counts = target.value_counts().sort_index()
    shares = counts / counts.sum()
    left = 0.0
    for cls in (0, 1):
        ax.barh(row, shares[cls], left=left, height=0.7, color=CLASS_COLORS[cls],
                edgecolor="white", linewidth=2)
        ax.text(left + 0.012, row, f"{CLASS_NAMES[cls]}\n{shares[cls]:.1%}  ({counts[cls]:,})",
                va="center", ha="left", color="white", fontsize=8, fontweight="bold")
        left += shares[cls]
ax.set_yticks([0, 1], [f"Raw data\n{len(df_raw):,} bookings", f"After cleaning\n{len(df):,} bookings"])
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.xaxis.set_visible(False)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.grid(False)
ax.tick_params(axis="y", length=0)
ax.set_title("Share of bookings that were cancelled, before and after cleaning")
save_figure(fig, "06a_target_distribution")

# %% [markdown]
# **What this shows:** after cleaning, 27.7% of bookings are cancelled, so the classes are
# imbalanced (about 2.6 kept bookings for every cancelled one). A model that always answers
# "not cancelled" would already be 72.3% accurate while finding no cancellations at all. That is why
# accuracy alone is misleading here: we compare models mainly on F1, precision, recall and PR-AUC, and
# give the cancelled class extra weight during training.

# %% [markdown]
# ### 6.2 Histograms of the main numeric columns
# Each bar is split into not-cancelled (blue) and cancelled (orange) bookings.

# %%
total_nights = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
hist_specs = [
    ("Lead time", df["lead_time"], np.arange(0, 451, 15), "Days between booking and arrival"),
    ("Average daily rate (ADR)", df["adr"], np.arange(0, 301, 10), "EUR per night"),
    ("Length of stay", total_nights, np.arange(0.5, 15.5, 1), "Nights"),
    ("Arrival week", df["arrival_date_week_number"], np.arange(0.5, 54.5, 1), "Week of the year"),
]
fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.2), layout="constrained")
for ax, (title, values, bins, xlabel) in zip(axes.flat, hist_specs):
    parts = [values[df[TARGET] == cls] for cls in (0, 1)]
    ax.hist(parts, bins=bins, stacked=True, color=[BLUE, ORANGE], edgecolor="white", linewidth=0.4,
            label=[CLASS_NAMES[0], CLASS_NAMES[1]])
    shown = values.between(bins[0], bins[-1]).mean()
    ax.set_title(title if shown > 0.999 else f"{title} ({shown:.1%} of bookings shown)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Bookings")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="x", visible=False)
handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside upper right", ncols=2)
fig.suptitle("Distribution of the main numeric columns", x=0.02, ha="left")
save_figure(fig, "06b_numeric_histograms")

# %% [markdown]
# **What this shows:**
# - **Lead time** is strongly right-skewed: 39% of bookings are made at most 30 days ahead (median 50
#   days), but a few are made more than a year ahead. The orange share grows as lead time increases.
# - **ADR** (price per night) is roughly bell-shaped around a median of 99 EUR with a long right tail;
#   1,052 bookings have a price of 0 (for example complimentary stays) and are kept.
# - **Length of stay:** 74% of stays are 1–4 nights, with a second peak at 7 nights (week-long holidays).
# - **Arrival week:** bookings peak in summer, highest in weeks 32–34 (mid-August).

# %% [markdown]
# ### 6.3 Cancellation rate by booking details (bar charts)
# Groups with fewer than 100 bookings are left out of the charts because their rates are unreliable.

# %%
special = df["total_of_special_requests"].clip(upper=3).map({0: "0", 1: "1", 2: "2", 3: "3 or more"})
previous = np.where(df["previous_cancellations"] > 0, "1 or more", "None")
repeat = df["is_repeated_guest"].map({0: "First-time guest", 1: "Repeat guest"})

group_tables = {
    "Hotel": rate_table(df, "hotel"),
    "Deposit type": rate_table(df, "deposit_type", 100),
    "Market segment": rate_table(df, "market_segment", 100),
    "Customer type": rate_table(df, "customer_type", 100),
    "Distribution channel": rate_table(df, "distribution_channel", 100),
    "Guest history": rate_table(df, repeat),
    "Special requests": rate_table(df, special),
    "Previous cancellations": rate_table(df, previous).sort_index(ascending=False),
}
ordered = {"Special requests", "Previous cancellations"}   # keep the natural order for these
for title, table in group_tables.items():
    if title not in ordered:
        group_tables[title] = table.sort_values("cancelled %", ascending=False)
save_table(pd.concat(group_tables, names=["feature", "group"]), "06_cancel_rate_by_group")

rate_panels({title: group_tables[title] for title in
             ["Hotel", "Deposit type", "Market segment", "Customer type"]},
            "Cancellation rate by booking details", "06c_cancel_rate_booking_details", overall_rate)

# %% [markdown]
# **What this shows:**
# - The **City Hotel** cancels more often than the Resort Hotel (30.2% vs 23.7%).
# - **Non-refundable deposits** show a 94.7% cancellation rate, the opposite of what we would expect.
#   In the raw data 14,587 bookings were non-refundable, but 13,549 of them were duplicates, so only
#   1,037 remain. This looks like a quirk of how these bookings were recorded. `deposit_type` is known
#   at booking time, so we keep it, but its effect should be read with care.
# - **Online travel agency** bookings cancel most (35.5%); corporate and complementary (free) bookings
#   least (12.2%).
# - **Transient** customers (individual travellers) cancel more (30.3%) than contract (16.4%) or
#   group (9.9%) customers.

# %%
rate_panels({title: group_tables[title] for title in
             ["Distribution channel", "Guest history", "Special requests", "Previous cancellations"]},
            "Cancellation rate by channel and guest history", "06d_cancel_rate_guest_details", overall_rate)

# %% [markdown]
# **What this shows:**
# - Bookings through **travel agents / tour operators** (TA/TO) cancel more (31.2%) than direct
#   (15.0%) or corporate (12.8%) bookings.
# - **Repeat guests** rarely cancel (8.2% vs 28.4% for first-time guests).
# - More **special requests** go with fewer cancellations: 33.5% with none, 16.2% with three or more.
#   A guest who asks for something specific is probably committed to the stay.
# - Guests who **cancelled before** cancel again 68.2% of the time. Only 1,677 bookings have this
#   history, but the signal is very strong.

# %% [markdown]
# ### 6.4 Cancellation rate by lead time

# %%
lead_bins = [-1, 7, 30, 90, 180, 365, np.inf]
lead_labels = ["0–7", "8–30", "31–90", "91–180", "181–365", "Over 365"]
lead_group = pd.cut(df["lead_time"], bins=lead_bins, labels=lead_labels)
lead_table = rate_table(df, lead_group)
save_table(lead_table, "06_cancel_rate_by_lead_time")

fig, ax = plt.subplots(figsize=(7.5, 3.2), layout="constrained")
x = np.arange(len(lead_table))
ax.bar(x, lead_table["cancelled %"], width=0.55, color=ORANGE)
for xi, value in zip(x, lead_table["cancelled %"]):
    ax.text(xi, value + 1.5, f"{value:.0f}%", ha="center", fontsize=8, color=INK, bbox=VALUE_LABEL_BOX)
ax.axhline(overall_rate, color=INK_2, lw=0.9, ls=(0, (4, 3)))
ax.set_xticks(x, [f"{label} days\nn = {n:,}" for label, n in zip(lead_table.index, lead_table["bookings"])])
ax.set_ylim(0, 50)
ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
ax.grid(axis="x", visible=False)
ax.tick_params(axis="x", length=0)
ax.set_ylabel("Cancellation rate")
ax.set_xlabel(f"Lead time (days between booking and arrival).  Dashed line = all bookings, {overall_rate:.1f}%")
ax.set_title("Bookings made further ahead are cancelled more often")
save_figure(fig, "06e_cancel_rate_by_lead_time")

# %% [markdown]
# **What this shows:** the cancellation rate rises steadily with lead time, from 8.5% for bookings made
# at most a week before arrival to about 40% for bookings made more than six months ahead. The median
# lead time is 80 days for cancelled bookings and 38 days for kept ones. A booking made far ahead
# leaves more time for plans to change and to find a better offer.

# %% [markdown]
# ### 6.5 Bookings and cancellations over time

# %%
monthly = (df.groupby([pd.Grouper(key="arrival_date", freq="MS"), TARGET]).size()
             .unstack(fill_value=0))
monthly_rate = 100 * monthly[1] / monthly.sum(axis=1)
x = np.arange(len(monthly))
month_labels = [f"{d:%b}\n{d:%Y}" if d.month in (1, 7) else f"{d:%b}" for d in monthly.index]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 4.8), sharex=True, height_ratios=[3, 2],
                               layout="constrained")
ax1.bar(x, monthly[0], width=0.7, color=BLUE, label=CLASS_NAMES[0])
ax1.bar(x, monthly[1], width=0.7, bottom=monthly[0], color=ORANGE, label=CLASS_NAMES[1])
ax1.set_ylabel("Bookings")
ax1.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
ax1.grid(axis="x", visible=False)
ax1.legend(loc="upper left", ncols=2)
ax1.set_title("Bookings per arrival month")
ax2.plot(x, monthly_rate, color=ORANGE, lw=2, marker="o", ms=4, mec="white", mew=1)
ax2.set_ylabel("Cancelled")
ax2.set_ylim(0, 50)
ax2.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
ax2.grid(axis="x", visible=False)
ax2.set_title("Cancellation rate per arrival month")
ax2.set_xticks(x[::2], month_labels[::2])
ax2.tick_params(axis="x", length=0)
save_figure(fig, "06f_bookings_over_time")

# %% [markdown]
# **What this shows:** bookings follow the seasons (low in winter, high from spring to late summer)
# and grow over the two years. The cancellation rate is **not stable**: it fell to 14.8% in November
# 2015 and rose to 36.8% by August 2017. Because behaviour changes over time, a random split may be
# slightly optimistic, so later we also test a time-based split (train on earlier arrivals, test on
# later ones).

# %% [markdown]
# ### 6.6 Box plots: lead time and price by hotel and outcome
# The box holds the middle 50% of bookings, the line inside is the median, whiskers reach 1.5 × the box
# height, and the small grey dots are outliers.

# %%
fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4), layout="constrained")
for ax, (column, ylabel) in zip(axes, [("lead_time", "Lead time (days)"), ("adr", "Average daily rate (EUR)")]):
    data, positions, colors = [], [], []
    for h, hotel in enumerate(["City Hotel", "Resort Hotel"]):
        for cls in (0, 1):
            data.append(df.loc[(df["hotel"] == hotel) & (df[TARGET] == cls), column].to_numpy())
            positions.append(3 * h + cls)
            colors.append(CLASS_COLORS[cls])
    boxes = ax.boxplot(
        data, positions=positions, widths=0.6, patch_artist=True,
        medianprops={"color": INK, "linewidth": 1.4},
        whiskerprops={"color": INK_2, "linewidth": 0.8}, capprops={"color": INK_2, "linewidth": 0.8},
        flierprops={"marker": "o", "markersize": 1.5, "markerfacecolor": MUTED,
                    "markeredgecolor": "none", "alpha": 0.35})
    for box, color in zip(boxes["boxes"], colors):
        box.set_facecolor(to_rgba(color, 0.25))
        box.set_edgecolor(color)
        box.set_linewidth(1.4)
    ax.set_xticks([0.5, 3.5], ["City Hotel", "Resort Hotel"])
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(ylabel)
    ax.set_title(ylabel.split(" (")[0])
fig.legend(handles=[Patch(facecolor=to_rgba(CLASS_COLORS[c], 0.25), edgecolor=CLASS_COLORS[c],
                          label=CLASS_NAMES[c]) for c in (0, 1)],
           loc="outside upper right", ncols=2)
fig.suptitle("Lead time and price by hotel and outcome", x=0.02, ha="left")
save_figure(fig, "06g_boxplots_by_hotel")

# %% [markdown]
# **What this shows:** in both hotels, cancelled bookings were made further ahead: the median lead time
# is 75 vs 41 days in the City Hotel and 91 vs 34 days in the Resort Hotel. Cancelled bookings are also
# a little more expensive, especially in the Resort Hotel (median ADR 103 vs 75 EUR). The many outliers
# are plausible values (bookings made a year ahead, expensive rooms in high season), so they are kept.

# %% [markdown]
# ### 6.7 Correlation heatmap
# Pearson correlation between the numeric columns (–1 to +1). Only values of at least 0.10 in size are
# printed; the full table is saved in `Results/tables/06_correlation_matrix.csv`.
# `agent` and `company` are ID numbers, not amounts, so they are left out.

# %%
numeric_columns = [
    TARGET, "lead_time", "arrival_date_week_number", "arrival_date_day_of_month",
    "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "babies",
    "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
    "days_in_waiting_list", "adr", "total_of_special_requests",
]
corr = df[numeric_columns].corr()
save_table(corr.round(3), "06_correlation_matrix")

# Lower triangle without the diagonal (a column's correlation with itself is always 1)
shown = corr.iloc[1:, :-1]
upper = np.triu(np.ones(shown.shape, dtype=bool), k=1)
fig, ax = plt.subplots(figsize=(7.5, 6.2), layout="constrained")
image = ax.imshow(np.ma.masked_array(shown.to_numpy(), upper), cmap=DIVERGING, vmin=-1, vmax=1)
ax.set_xticks(range(shown.shape[1]), shown.columns, rotation=50, ha="right", rotation_mode="anchor")
ax.set_yticks(range(shown.shape[0]), shown.index)
for i in range(shown.shape[0]):
    for j in range(i + 1):
        r = shown.iat[i, j]
        if abs(r) >= 0.10:
            ax.text(j, i, f"{r:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(r) >= 0.5 else INK)
ax.grid(False)
ax.tick_params(length=0)
for spine in ax.spines.values():
    spine.set_visible(False)
colorbar = fig.colorbar(image, ax=ax, shrink=0.6, label="Correlation", ticks=[-1, -0.5, 0, 0.5, 1])
colorbar.outline.set_visible(False)
ax.set_title("Correlation between numeric columns (first column = correlation with the target)")
save_figure(fig, "06h_correlation_heatmap")

# %% [markdown]
# **What this shows:** no numeric column is strongly correlated with cancellation on its own. The
# largest values are lead time (0.18), ADR (0.13) and special requests (−0.12). So no single column
# predicts cancellation well: the models must combine many columns, and models that can capture
# non-linear patterns (trees, boosting) may do better than a straight-line model. The strongest links
# between inputs are weekend vs week nights (0.55), repeat guest vs previous bookings not cancelled
# (0.46), and previous cancellations vs previous bookings not cancelled (0.39). None is close to 1, so
# no column is a copy of another and all are kept.

# %% [markdown]
# ### 6.8 Cancellation rate for the ten most common countries

# %%
COUNTRY_NAMES = {
    "PRT": "Portugal", "GBR": "United Kingdom", "FRA": "France", "ESP": "Spain", "DEU": "Germany",
    "ITA": "Italy", "IRL": "Ireland", "BEL": "Belgium", "BRA": "Brazil", "NLD": "Netherlands",
    "USA": "United States", "CHE": "Switzerland", "AUT": "Austria", "SWE": "Sweden", "POL": "Poland",
}
top_countries = df["country"].value_counts().head(10).index
country_table = rate_table(df[df["country"].isin(top_countries)], "country").loc[top_countries]
country_table.index = [COUNTRY_NAMES.get(code, code) for code in country_table.index]
save_table(country_table, "06_cancel_rate_top_countries")

fig, ax = plt.subplots(figsize=(7.5, 4.4), layout="constrained")
rate_bars(ax, country_table, "Ten most common countries, ordered by number of bookings", overall_rate,
          xmax=50)
ax.set_xlabel(f"Cancellation rate (dashed line = all bookings, {overall_rate:.1f}%)")
save_figure(fig, "06i_top_countries")

# %% [markdown]
# **What this shows:** Portugal, the hotels' home country, is the largest market (26,863 bookings) and
# has a higher cancellation rate (36.4%) than most other countries (United Kingdom 19.1%, France and
# Germany 19.6%). Italy and Brazil are also high (35.1% and 36.5%). Part of this gap may not be real
# behaviour: the dataset paper warns that the correct nationality is often only known at check-in, so
# cancelled bookings (which never check in) can keep a default or first-entered country. That is why
# `country` is left out of the main model and tested separately in part 16.

# %% [markdown]
# ### 6.9 EDA summary
# - **Target:** 27.7% of the 86,637 cleaned bookings are cancelled. The classes are imbalanced, so we
#   use F1, precision, recall and PR-AUC (not accuracy alone) and give the cancelled class more weight.
# - **Strongest single signals:** lead time, deposit type, market segment and distribution channel,
#   previous cancellations, repeat guest, number of special requests and hotel. Country also differs a
#   lot, but it may be corrected at check-in, so it is not used as a model input.
# - **No single column is enough:** all correlations with the target are below 0.2, so the models
#   have to combine columns, and tree-based models may have an advantage.
# - **Behaviour changes over time:** the monthly cancellation rate ranges from 14.8% to 36.8%, so we
#   also check a time-based split.
# - **Leakage:** five columns recorded after booking were removed before any modelling.

# %% [markdown]
# ## 7. Prepare the model inputs
# - **`arrival_date_year` is dropped.** A model that learns "2016 was different" cannot be used for
#   future years.
# - **`agent` and `company` become categories.** They are ID numbers, so agent 240 is not "more" than
#   agent 9. A missing value means the booking had no agent or company, so it becomes the category "None".
# - **New column `arrival_weekday`** (Monday to Sunday), taken from the arrival date.
# - **`country` is not used** because it may be corrected at check-in (see part 5); part 16 shows what
#   happens if it is added.
# - `arrival_date` itself is kept aside for the time-based check in part 16; it is not a model input.

# %%
def id_to_category(values):
    """Turn an ID column (numbers with gaps) into text categories; missing becomes 'None'."""
    return values.map(lambda v: "None" if pd.isna(v) else str(int(v)))


df["agent"] = id_to_category(df["agent"])
df["company"] = id_to_category(df["company"])
df["arrival_weekday"] = df["arrival_date"].dt.day_name()

NUMERIC_FEATURES = [
    "lead_time", "arrival_date_week_number", "arrival_date_day_of_month", "stays_in_weekend_nights",
    "stays_in_week_nights", "adults", "children", "babies", "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "days_in_waiting_list", "adr", "total_of_special_requests",
]
CATEGORICAL_FEATURES = [
    "hotel", "arrival_date_month", "arrival_weekday", "meal", "market_segment",
    "distribution_channel", "reserved_room_type", "deposit_type", "customer_type", "agent", "company",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
X = df[FEATURES]
y = df[TARGET]
print(f"{len(FEATURES)} input columns: {len(NUMERIC_FEATURES)} numeric and "
      f"{len(CATEGORICAL_FEATURES)} categorical")
display(X.head(3))

# %% [markdown]
# ## 8. Split into training and test sets (70/30, stratified)
# The test set (30%) is put aside and used **only once**, for the final comparison in part 12.
# *Stratified* means both parts keep the same share of cancellations, so the test set is a fair sample
# of the data. Every choice before that (tuning, threshold) is made with cross-validation inside the
# training set.

# %%
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
print(f"Training set: {len(X_train):,} bookings ({y_train.mean():.1%} cancelled)")
print(f"Test set:     {len(X_test):,} bookings ({y_test.mean():.1%} cancelled)")

# %% [markdown]
# ## 9. Preprocessing pipeline
# | Step | Columns | Why |
# |---|---|---|
# | `StandardScaler` | numeric | Puts every numeric column on the same scale (mean 0, standard deviation 1). KNN measures distances and logistic regression adds up weighted values, so without scaling the columns with big numbers (lead time, ADR) would dominate. Trees do not need it, and it does not hurt them. |
# | `OneHotEncoder` | categorical | Models need numbers, so each category becomes its own 0/1 column. Categories with fewer than 100 training bookings are grouped into one "infrequent" column. This keeps the number of columns manageable (country, agent and company have hundreds of values) and gives categories never seen in training a place to go. |
#
# The preprocessing sits **inside a pipeline together with each model**. During cross-validation the
# pipeline is fitted on the training folds only, so nothing from the validation fold or the test set
# leaks into the scaling or the encoding. No missing values are left (part 4), so no imputer is needed.

# %%
def make_preprocess(numeric, categorical):
    """Scale the numeric columns and one-hot encode the categorical ones (rare categories grouped)."""
    return ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categorical", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100,
                                      sparse_output=False), categorical),
    ])


preprocess = make_preprocess(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
n_columns = len(clone(preprocess).fit(X_train).get_feature_names_out())  # only to show the size
print(f"After preprocessing the models see {n_columns} columns")

# %% [markdown]
# ## 10. Baseline and five models with default settings (5-fold cross-validation)
# | Model | Idea in one line |
# |---|---|
# | Baseline | always predicts the most common class ("not cancelled"); every useful model must beat it |
# | Logistic Regression | a weighted sum of the inputs, turned into a probability; simple and easy to explain |
# | Decision Tree | a chain of yes/no questions learned from the data |
# | K-Nearest Neighbours (KNN) | finds the most similar past bookings and lets them vote |
# | Random Forest | many decision trees, each trained on a random part of the data, voting together |
# | XGBoost | trees built one after another, each one correcting the errors of the trees before it |
#
# **Class imbalance:** logistic regression, the decision tree and the random forest use
# `class_weight="balanced"`, and XGBoost uses `scale_pos_weight` (the ratio of kept to cancelled
# bookings, about 2.6). A missed cancellation then costs more during training. KNN has no such option.
# We do not oversample (for example with SMOTE): weighting reaches the same goal without creating
# artificial bookings.
#
# **Cross-validation:** the training set is cut into 5 parts (folds). Each model is trained 5 times on
# 4 folds and scored on the fifth. The mean shows the expected performance; the standard deviation shows
# how stable it is.

# %%
CV_FOLDS = 5
cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "specificity": make_scorer(recall_score, pos_label=0),
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}
METRICS = list(SCORING)

n_kept, n_cancelled = np.bincount(y_train)
MODELS = {
    "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=3000),
    "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
    "KNN": KNeighborsClassifier(),
    "Random Forest": RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE),
    "XGBoost": XGBClassifier(scale_pos_weight=n_kept / n_cancelled, tree_method="hist", n_jobs=1,
                             random_state=RANDOM_STATE),
}
BASELINE = DummyClassifier(strategy="most_frequent")

cv_rows = []
for name, model in {"Baseline": BASELINE, **MODELS}.items():
    start = time.perf_counter()
    scores = cross_validate(Pipeline([("prep", preprocess), ("model", model)]), X_train, y_train,
                            cv=cv, scoring=SCORING, n_jobs=-1)
    row = {"model": name}
    for metric in METRICS:
        row[metric] = scores[f"test_{metric}"].mean()
        row[f"{metric} sd"] = scores[f"test_{metric}"].std()
    row["seconds"] = time.perf_counter() - start
    cv_rows.append(row)
    print(f"{name:<20} F1 {row['f1']:.3f} ± {row['f1 sd']:.3f}   ({row['seconds']:.0f} s)")
cv_default = pd.DataFrame(cv_rows).set_index("model")
save_table(cv_default.round(4), "10_cv_default_models")
display(cv_default[METRICS].round(3))

# %% [markdown]
# **What this shows:** every model beats the baseline. The baseline scores F1 = 0, even though its
# accuracy (72.3%) is close to the others', which shows why accuracy is the wrong yardstick here.
# With default settings, Random Forest and XGBoost lead (F1 0.624 each; PR-AUC 0.662 and 0.688).
# The single decision tree is weakest (F1 0.524, ROC-AUC 0.672): grown without limits, it memorises
# the training folds. KNN has the highest specificity (0.877) but finds fewer than half of the
# cancellations (recall 0.462), because it cannot weight the classes. The standard deviations across
# folds are small (about 0.005–0.011), so these differences are stable, not luck.

# %% [markdown]
# ## 11. Hyperparameter tuning (randomised search with 5-fold cross-validation)
# Hyperparameters are settings chosen *before* training, such as how deep a tree may grow. For each model
# `RandomizedSearchCV` tries a number of combinations on the same 5 folds and keeps the one with the best
# mean **F1**. F1 is the main metric because it balances catching cancellations (recall) against false
# alarms (precision); accuracy would reward the useless baseline. When the search space is small, every
# combination is tried, which is the same as a grid search.
#
# | Model | Settings searched | Why these settings |
# |---|---|---|
# | Logistic Regression | `C` | strength of regularisation: a small `C` keeps the weights small, which prevents overfitting |
# | Decision Tree | `max_depth`, `min_samples_leaf`, `criterion` | a fully grown tree memorises the training data; limiting depth and leaf size makes it generalise |
# | KNN | `n_neighbors`, `weights` | few neighbours give noisy votes, many give blurred votes; `distance` gives closer bookings more say |
# | Random Forest | `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features` | more trees are more stable; depth, leaf size and the number of columns tried per split control overfitting |
# | XGBoost | `n_estimators`, `learning_rate`, `max_depth`, `subsample`, `colsample_bytree`, `min_child_weight` | learning rate and number of trees set how fast and how far it learns; the others limit tree size and add randomness against overfitting |

# %%
SEARCH_SPACES = {
    "Logistic Regression": {"model__C": [0.01, 0.1, 1, 10, 100]},
    "Decision Tree": {"model__max_depth": [6, 8, 10, 12, 15, 20, None],
                      "model__min_samples_leaf": [1, 5, 10, 20, 50],
                      "model__criterion": ["gini", "entropy"]},
    "KNN": {"model__n_neighbors": [5, 11, 21, 31, 51], "model__weights": ["uniform", "distance"]},
    "Random Forest": {"model__n_estimators": [200, 400], "model__max_depth": [None, 20, 30],
                      "model__min_samples_leaf": [1, 2, 4], "model__max_features": ["sqrt", "log2"]},
    "XGBoost": {"model__n_estimators": [300, 600], "model__learning_rate": [0.03, 0.05, 0.1],
                "model__max_depth": [4, 6, 8], "model__subsample": [0.8, 1.0],
                "model__colsample_bytree": [0.6, 0.8, 1.0], "model__min_child_weight": [1, 5]},
}
N_ITER = {"Logistic Regression": 5, "Decision Tree": 30, "KNN": 10, "Random Forest": 12, "XGBoost": 20}

tuned, tuning_rows = {}, []
for name, model in MODELS.items():
    start = time.perf_counter()
    search = RandomizedSearchCV(
        Pipeline([("prep", preprocess), ("model", model)]), SEARCH_SPACES[name], n_iter=N_ITER[name],
        scoring=SCORING, refit="f1", cv=cv, n_jobs=-1, random_state=RANDOM_STATE)
    search.fit(X_train, y_train)
    tuned[name] = search.best_estimator_  # refitted on the whole training set with the best settings
    result, best = search.cv_results_, search.best_index_
    row = {"model": name,
           "best settings": ", ".join(f"{key.split('__')[1]}={value}"
                                      for key, value in search.best_params_.items()),
           "combinations tried": len(result["params"]),
           "f1 default": cv_default.loc[name, "f1"]}
    for metric in METRICS:
        row[f"{metric} tuned"] = result[f"mean_test_{metric}"][best]
    row["f1 tuned sd"] = result["std_test_f1"][best]
    row["minutes"] = (time.perf_counter() - start) / 60
    tuning_rows.append(row)
    print(f"{name:<20} F1 {row['f1 default']:.3f} -> {row['f1 tuned']:.3f}   "
          f"({row['combinations tried']} combinations, {row['minutes']:.1f} min)\n"
          f"{'':<20} best: {row['best settings']}")
tuning = pd.DataFrame(tuning_rows).set_index("model")
save_table(tuning.round(4), "11_tuning_results")
display(tuning[["best settings", "f1 default", "f1 tuned", "f1 tuned sd", "combinations tried"]].round(3))

best_name = tuning["f1 tuned"].idxmax()
print(f"Best model by cross-validated F1 (chosen before looking at the test set): {best_name}")

# %%
order = tuning.sort_values("f1 tuned").index
before, after = tuning.loc[order, "f1 default"], tuning.loc[order, "f1 tuned"]
yy = np.arange(len(order))
fig, ax = plt.subplots(figsize=(7.5, 2.9), layout="constrained")
ax.hlines(yy, before, after, color=AXIS, lw=2, zorder=1)
ax.scatter(before, yy, s=50, color=MUTED, edgecolor="white", linewidth=1.5, zorder=2, label="Default settings")
ax.scatter(after, yy, s=50, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3, label="Tuned settings")
for yi, (b, a) in enumerate(zip(before, after)):
    ax.text(max(b, a) + 0.008, yi, f"{b:.3f} → {a:.3f}", va="center", fontsize=8, color=INK)
ax.set_yticks(yy, order)
ax.set_xlim(min(before.min(), after.min()) - 0.03, max(before.max(), after.max()) + 0.10)
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("F1, mean of 5 cross-validation folds on the training set")
ax.set_title("F1 before and after tuning")
fig.legend(loc="outside upper right", ncols=2)
save_figure(fig, "11_tuning_before_after")

# %% [markdown]
# **What this shows:** tuning helped most where the default settings overfit.
# - **Decision tree:** the biggest gain (F1 0.524 → 0.595), once it was limited to a depth of 12 with at
#   least 50 bookings per leaf.
# - **Random Forest** (0.624 → 0.636) and **XGBoost** (0.624 → 0.637) improved a little. XGBoost's best
#   settings use 600 small steps (learning rate 0.05), trees of depth 8, a random 80% of the rows for
#   each tree and a minimum leaf weight of 5.
# - **KNN** improved slightly with 11 neighbours weighted by distance (0.519 → 0.533).
# - **Logistic regression** did not change (0.581): with about 60,000 training bookings and 123 columns,
#   the strength of regularisation hardly matters.
#
# XGBoost has the best cross-validated F1, so it is the chosen model. Random Forest is practically tied
# (0.637 vs 0.636).

# %% [markdown]
# ## 12. Final comparison on the test set
# Every tuned model was refitted on the whole training set. Now, for the first and only time, the models
# predict the test bookings. A booking is predicted as cancelled when its probability is at least 0.5.
# Besides accuracy, precision, recall and F1 we report:
# - **Specificity:** the share of kept bookings correctly predicted as kept.
# - **ROC-AUC:** how often the model gives a random cancelled booking a higher probability than a random
#   kept one (0.5 = guessing, 1 = perfect).
# - **PR-AUC (average precision):** the area under the precision-recall curve, which focuses on the
#   cancelled class. Guessing scores the share of cancellations (about 0.28).
# - **Training F1:** the F1 on the data the model learned from. A large gap to the test F1 means overfitting.

# %%
def test_scores(model, X_eval, y_eval, threshold=0.5):
    """Predict, then compute every metric. Returns (metrics, probabilities, predicted classes)."""
    proba = model.predict_proba(X_eval)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_eval, pred, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": (tp + tn) / len(pred),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "f1": f1_score(y_eval, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_eval, proba),
        "pr_auc": average_precision_score(y_eval, proba),
    }
    return metrics, proba, pred


final_models = {"Baseline": Pipeline([("prep", preprocess), ("model", BASELINE)]).fit(X_train, y_train),
                **tuned}
test_rows, probas, preds = [], {}, {}
for name, model in final_models.items():
    metrics, probas[name], preds[name] = test_scores(model, X_test, y_test)
    metrics["training F1"] = f1_score(y_train, model.predict(X_train), zero_division=0)
    test_rows.append({"model": name, **metrics})
results = pd.DataFrame(test_rows).set_index("model").sort_values("f1", ascending=False)
save_table(results.round(4), "12_test_results")
display(results.round(3))
print(f"Model chosen by cross-validation: {best_name} (test F1 {results.loc[best_name, 'f1']:.3f})")

# %%
fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.0), sharey=True, layout="constrained")
yy = np.arange(len(results))
for ax, metric, title in zip(axes, ["f1", "pr_auc"], ["F1", "PR-AUC (average precision)"]):
    colors = [BLUE if name == best_name else "#b7d3f6" for name in results.index]
    ax.barh(yy, results[metric], height=0.6, color=colors)
    for yi, value in zip(yy, results[metric]):
        ax.text(value + 0.015, yi, f"{value:.3f}", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, 1.1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title)
axes[0].set_yticks(yy, results.index)
axes[0].set_ylim(len(results) - 0.5, -0.5)
fig.suptitle(f"Test-set results (dark bar = {best_name}, the model chosen by cross-validation)",
             x=0.02, ha="left")
save_figure(fig, "12a_test_f1_pr_auc")

# %%
fig, axes = plt.subplots(2, 3, figsize=(7.5, 5.2), layout="constrained")
labels = ["Not\ncancelled", "Cancelled"]
for ax, name in zip(axes.flat, results.index):
    counts = confusion_matrix(y_test, preds[name], labels=[0, 1])
    shares = counts / counts.sum(axis=1, keepdims=True)
    ax.imshow(shares, cmap=SEQUENTIAL_BLUE, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{counts[i, j]:,}\n{shares[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if shares[i, j] > 0.55 else INK)
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{name}\nF1 = {results.loc[name, 'f1']:.3f}", fontsize=9)
    ax.grid(False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
fig.suptitle("Confusion matrices on the test set (percentages are of the actual class)", x=0.02, ha="left")
save_figure(fig, "12b_confusion_matrices")

# %%
fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(7.5, 3.8), layout="constrained")
for name in results.sort_values("roc_auc", ascending=False).index.drop("Baseline"):
    fpr, tpr, _ = roc_curve(y_test, probas[name])
    ax_roc.plot(fpr, tpr, color=MODEL_COLORS[name], lw=1.6, label=f"{name} ({results.loc[name, 'roc_auc']:.3f})")
ax_roc.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=(0, (4, 3)), label="Baseline (0.500)")
for name in results.sort_values("pr_auc", ascending=False).index.drop("Baseline"):
    precision, recall, _ = precision_recall_curve(y_test, probas[name])
    ax_pr.plot(recall, precision, color=MODEL_COLORS[name], lw=1.6,
               label=f"{name} ({results.loc[name, 'pr_auc']:.3f})")
ax_pr.axhline(y_test.mean(), color=MUTED, lw=1, ls=(0, (4, 3)), label=f"Baseline ({y_test.mean():.3f})")
ax_roc.set(xlabel="False positive rate (1 − specificity)", ylabel="True positive rate (recall)",
           xlim=(0, 1), ylim=(0, 1.01), title="ROC curves (area in brackets)")
ax_pr.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.01),
          title="Precision-recall curves (area in brackets)")
ax_roc.legend(loc="lower right", fontsize=7.5)
ax_pr.legend(loc="lower left", ncols=2, fontsize=7, columnspacing=1.0, handlelength=1.5)  # sits below the baseline line
save_figure(fig, "12c_roc_pr_curves")

# %% [markdown]
# **What this shows:**
# - **All five models beat the baseline**, which never finds a cancellation (F1 = 0) despite 72.3% accuracy.
# - **Random Forest and XGBoost are practically tied** (test F1 0.641 vs 0.640). XGBoost, the model chosen
#   by cross-validation, has the highest ROC-AUC (0.840) and PR-AUC (0.709). Its gap between training and
#   test F1 (0.753 vs 0.640) is also much smaller than Random Forest's (0.830 vs 0.641), so it overfits less.
# - **XGBoost in plain words:** it catches 71.7% of the cancellations (recall), 57.8% of its cancellation
#   alarms are right (precision), and it correctly keeps 80.0% of the bookings that were not cancelled
#   (specificity).
# - **KNN** is the most cautious model: it has the highest precision (0.636) and specificity (0.899) but
#   misses more than half of the cancellations (recall 0.462). Its training F1 of 0.989 shows that it
#   memorises the training data: with distance weighting, every training booking is its own nearest
#   neighbour.
# - **The test scores are close to the cross-validation scores** (XGBoost 0.640 vs 0.637), so the
#   cross-validation estimate was reliable and the test set was not a lucky draw.
# - The ROC and precision-recall curves of the two ensembles lie above the others almost everywhere, so
#   their advantage does not depend on the chosen threshold.

# %% [markdown]
# ## 13. Choosing the decision threshold (best model)
# The model gives every booking a probability of cancellation, and by default a booking is flagged when
# that probability is at least 0.5. A hotel can choose another cut-off: a lower one catches more
# cancellations (higher recall) but raises more false alarms (lower precision). To choose it **without
# touching the test set**, we use out-of-fold predictions on the training set (every booking is predicted
# by a model that did not see it during training), pick the threshold with the highest F1, and then check
# it once on the test set.

# %%
oof_proba = cross_val_predict(final_models[best_name], X_train, y_train, cv=cv, method="predict_proba",
                              n_jobs=-1)[:, 1]
thresholds = np.round(np.arange(0.10, 0.91, 0.01), 2)
threshold_curve = pd.DataFrame({
    "threshold": thresholds,
    "precision": [precision_score(y_train, oof_proba >= t, zero_division=0) for t in thresholds],
    "recall": [recall_score(y_train, oof_proba >= t) for t in thresholds],
    "f1": [f1_score(y_train, oof_proba >= t) for t in thresholds],
}).set_index("threshold")
best_threshold = float(threshold_curve["f1"].idxmax())
save_table(threshold_curve.round(4), "13_threshold_curve_training")

threshold_results = pd.DataFrame(
    {f"threshold {t:.2f}": test_scores(final_models[best_name], X_test, y_test, t)[0]
     for t in sorted({0.5, best_threshold})}).T
save_table(threshold_results.round(4), "13_threshold_test_results")
print(f"Threshold with the best F1 on the training folds: {best_threshold:.2f} "
      f"(F1 {threshold_curve['f1'].max():.3f} there, vs {threshold_curve.loc[0.5, 'f1']:.3f} at 0.50)")
display(threshold_results.round(3))

fig, ax = plt.subplots(figsize=(7.5, 3.2), layout="constrained")
for label, column, color in [("Precision", "precision", BLUE), ("Recall", "recall", ORANGE),
                             ("F1", "f1", "#1baf7a")]:
    ax.plot(threshold_curve.index, threshold_curve[column], color=color, lw=1.8, label=label)
    ax.text(threshold_curve.index[-1] + 0.01, threshold_curve[column].iloc[-1], label,
            va="center", fontsize=8, color=INK)
ax.axvline(0.5, color=MUTED, lw=0.9, ls=(0, (4, 3)))
ax.text(0.5, 0.02, " default 0.50", transform=ax.get_xaxis_transform(), fontsize=8, color=INK_2)
ax.axvline(best_threshold, color=INK, lw=0.9)
ax.text(best_threshold, 1.01, f"best F1 at {best_threshold:.2f}", transform=ax.get_xaxis_transform(),
        ha="center", va="bottom", fontsize=8, color=INK)
ax.set(xlim=(0.1, 0.98), ylim=(0, 1.02), xlabel="Threshold (flag the booking when its probability is at least this)",
       ylabel="Score on the training folds")
ax.grid(axis="x", visible=False)
ax.legend(loc="lower left", ncols=3)
ax.set_title(f"Precision, recall and F1 for every threshold ({best_name}, out-of-fold predictions)", pad=16)
save_figure(fig, "13_threshold_analysis")

# %% [markdown]
# **What this shows:** F1 is almost flat between thresholds of about 0.45 and 0.60. The best value on the
# training folds (0.53) gives the same test F1 as 0.50 (0.640). Class weighting had already moved the
# model to a good balance, so all results use the default 0.5.
#
# The curve is still useful for a hotel. At 0.3 the model would catch 86% of cancellations, but only 45%
# of its alarms would be right. At 0.7, 71% of alarms would be right, but it would catch only 51% of
# cancellations. The best choice depends on whether an empty room or an overbooked guest costs the hotel
# more.

# %% [markdown]
# ## 14. Which features matter most?
# **Permutation importance** (best model, test set): the values of one input column are shuffled, which
# breaks its link with the outcome, and we measure how much the test F1 drops. A big drop means the model
# relies on that column. It works for any model and uses the original columns (before one-hot encoding),
# so it is easy to read. Each column is shuffled 5 times; the error bar shows the spread.

# %%
perm = permutation_importance(final_models[best_name], X_test, y_test, scoring="f1", n_repeats=5,
                              random_state=RANDOM_STATE, n_jobs=4)
importance = pd.DataFrame({"F1 drop": perm.importances_mean, "sd": perm.importances_std},
                          index=FEATURES).sort_values("F1 drop", ascending=False)
save_table(importance.round(4), "14_permutation_importance")
display(importance.round(4).head(10))

top = importance.head(15)
yy = np.arange(len(top))
fig, ax = plt.subplots(figsize=(7.5, 4.4), layout="constrained")
ax.barh(yy, top["F1 drop"], height=0.6, color=BLUE, xerr=top["sd"],
        error_kw={"ecolor": INK_2, "elinewidth": 0.8, "capsize": 2})
for yi, (value, sd) in enumerate(zip(top["F1 drop"], top["sd"])):
    ax.text(value + sd + top["F1 drop"].max() * 0.015, yi, f"{value:.3f}", va="center", fontsize=8, color=INK)
ax.set_yticks(yy, top.index)
ax.set_ylim(len(top) - 0.5, -0.5)
ax.set_xlim(0, top["F1 drop"].max() * 1.18)
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("Drop in test F1 when the column is shuffled")
ax.set_title(f"Top 15 columns by permutation importance ({best_name})")
save_figure(fig, "14a_permutation_importance")

# %% [markdown]
# **What this shows:** lead time matters most: shuffling it lowers the test F1 by 0.108. Next come the
# number of special requests (0.077), the travel agent (0.069), the market segment (0.052) and the
# customer type (0.047). Previous cancellations, the price (ADR) and the deposit type have smaller
# effects. The arrival weekday, the room type and the number of adults add very little. This matches
# the EDA: bookings made far ahead and with no special requests are the ones most often cancelled.
#
# **Logistic regression coefficients** show the *direction* of an effect. A positive coefficient raises
# the predicted chance of cancellation and a negative one lowers it, with all other columns held fixed.
# The chart shows the numeric columns. They were scaled, so each bar is the effect of one standard
# deviation more of that column. The arrival week and day are not shown: month and week number carry
# the same information, so their separate coefficients offset each other and cannot be read one by one.
# The category coefficients (one per category) are in `Results/tables/14_logistic_coefficients.csv`.
# These are associations, not proof of cause.

# %%
def readable(column_name):
    """'categorical__deposit_type_Non Refund' -> 'deposit_type = Non Refund'."""
    column_name = column_name.split("__", 1)[1]
    for column in CATEGORICAL_FEATURES:
        if column_name.startswith(column + "_"):
            value = column_name[len(column) + 1:]
            return f"{column} = {'other (rare)' if value == 'infrequent_sklearn' else value}"
    return column_name


logistic = tuned["Logistic Regression"]
coefficients = pd.Series(logistic.named_steps["model"].coef_[0],
                         index=[readable(n) for n in logistic.named_steps["prep"].get_feature_names_out()])
coefficients = coefficients.sort_values(ascending=False)
save_table(coefficients.rename("coefficient").round(4).to_frame(), "14_logistic_coefficients")

date_columns = {"arrival_date_week_number", "arrival_date_day_of_month"}
shown = coefficients[[c for c in NUMERIC_FEATURES if c not in date_columns]].sort_values(ascending=False)
yy = np.arange(len(shown))
fig, ax = plt.subplots(figsize=(7.5, 3.8), layout="constrained")
ax.barh(yy, shown, height=0.6, color=[ORANGE if value > 0 else BLUE for value in shown])
for yi, value in zip(yy, shown):
    ax.text(value + (0.02 if value >= 0 else -0.02), yi, f"{value:+.2f}", va="center",
            ha="left" if value >= 0 else "right", fontsize=8, color=INK)
ax.axvline(0, color=AXIS, lw=0.8)
ax.set_yticks(yy, shown.index)
ax.set_ylim(len(shown) - 0.5, -0.5)
ax.set_xlim(shown.min() - 0.25, shown.max() + 0.25)
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("Coefficient: change in log-odds of cancellation for one standard deviation more")
ax.set_title("Logistic regression: direction of the numeric effects")
ax.legend(handles=[Patch(color=ORANGE, label="Raises the chance of cancellation"),
                   Patch(color=BLUE, label="Lowers the chance of cancellation")], loc="lower right")
save_figure(fig, "14b_logistic_coefficients")

# %% [markdown]
# **What this shows:** previous cancellations (+0.84), a longer lead time (+0.41), more week nights
# (+0.19) and a higher price (+0.12) raise the chance of cancellation. More special requests (−0.57),
# more earlier bookings that were kept (−0.45) and being a repeat guest (−0.14) lower it. Among the
# categories, the deposit type has the largest effect: "Non Refund" +1.97 against "No Deposit" −1.55
# (see the table). The directions agree with the EDA in part 6.

# %% [markdown]
# ## 15. Error analysis (best model)
# The model can be wrong in two ways:
# - **Missed cancellation (false negative):** it predicts "not cancelled" but the guest cancels. The room
#   may stay empty.
# - **False alarm (false positive):** it predicts "cancelled" but the guest arrives. If the hotel overbooked
#   because of the prediction, it may have no room for that guest.

# %%
best_proba, best_pred = probas[best_name], preds[best_name]
actual = y_test.to_numpy()
tn, fp, fn, tp = confusion_matrix(actual, best_pred, labels=[0, 1]).ravel()
print(f"Correct: {tp + tn:,} of {len(actual):,} test bookings ({(tp + tn) / len(actual):.1%})")
print(f"Missed cancellations (false negatives): {fn:,} = {fn / (fn + tp):.1%} of the actual cancellations")
print(f"False alarms (false positives):         {fp:,} = {fp / (fp + tn):.1%} of the kept bookings")

fig, ax = plt.subplots(figsize=(7.5, 3.0), layout="constrained")
bins = np.linspace(0, 1, 41)
for cls in (0, 1):
    ax.hist(best_proba[actual == cls], bins=bins, histtype="step", lw=1.8, color=CLASS_COLORS[cls],
            label=f"Actually {CLASS_NAMES[cls].lower()}")
ax.axvline(0.5, color=INK_2, lw=0.9, ls=(0, (4, 3)))
ax.text(0.5, 1.01, "threshold 0.5", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
        fontsize=8, color=INK_2)
ax.set_xlabel("Predicted probability of cancellation")
ax.set_ylabel("Test bookings")
ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
ax.grid(axis="x", visible=False)
ax.legend(loc="upper center", ncols=2)
ax.set_title(f"Predicted probabilities on the test set ({best_name})", pad=14)
save_figure(fig, "15a_predicted_probabilities")

# %%
def error_rates(groups):
    """Missed-cancellation rate and false-alarm rate (%) for each group of test bookings."""
    data = pd.DataFrame({"group": np.asarray(groups), "actual": actual, "predicted": best_pred})
    rows = {}
    for group, part in data.groupby("group", sort=False):
        cancelled = part["actual"] == 1
        rows[group] = {
            "test bookings": len(part),
            "missed cancellations %": 100 * (part.loc[cancelled, "predicted"] == 0).mean(),
            "false alarms %": 100 * (part.loc[~cancelled, "predicted"] == 1).mean(),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


lead_errors = error_rates(pd.cut(X_test["lead_time"], bins=lead_bins, labels=lead_labels)).reindex(lead_labels)
segment_errors = error_rates(X_test["market_segment"])
segment_errors = segment_errors[segment_errors["test bookings"] >= 100].sort_values("test bookings",
                                                                                     ascending=False)
save_table(pd.concat({"lead time (days)": lead_errors, "market segment": segment_errors},
                     names=["grouping", "group"]).round(2), "15_error_rates_by_group")

fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.8), layout="constrained")
for ax, (title, table) in zip(axes, [("By lead time (days)", lead_errors), ("By market segment", segment_errors)]):
    yy = np.arange(len(table))
    ax.barh(yy - 0.19, table["missed cancellations %"], height=0.36, color=ORANGE,
            label="Missed cancellations (% of actual cancellations)")
    ax.barh(yy + 0.19, table["false alarms %"], height=0.36, color=BLUE,
            label="False alarms (% of kept bookings)")
    ax.set_yticks(yy, [f"{group}\nn = {int(n):,}" for group, n in zip(table.index, table["test bookings"])])
    ax.set_ylim(len(table) - 0.5, -0.5)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelsize=7.5)
    ax.set_title(title)
handles, legend_labels = axes[0].get_legend_handles_labels()
fig.legend(handles, legend_labels, loc="outside upper center", ncols=2)
save_figure(fig, "15b_error_rates_by_group")

# %% [markdown]
# **What this shows:**
# - **Both kinds of mistake:** of the 7,196 cancelled test bookings, XGBoost misses 2,038 (28.3%). Of the
#   18,796 kept bookings, it wrongly flags 3,767 (20.0%).
# - **Why it happens:** the probability chart shows that most kept bookings get a low probability and many
#   cancelled ones a high probability. A large group of both, however, sits between about 0.3 and 0.7,
#   where they look alike to the model.
# - **Last-minute bookings:** 76% of the cancellations among bookings made 0–7 days ahead are missed.
#   Such bookings are rarely cancelled (8.5% in the EDA), so the model almost always predicts "kept".
# - **Segments:** cancellations are missed most often where they are rare: Complementary (78%),
#   Direct (72%), Offline TA/TO (65%) and Corporate (63%). False alarms are concentrated in Online TA
#   bookings: 33.6% of the kept online bookings are flagged. That is the segment the model links most
#   with cancelling.
# - **In short:** the model follows the patterns that hold for most bookings. Cancellations that break
#   those patterns, such as a last-minute or direct booking that is cancelled anyway, are hard to catch
#   with booking-time information alone.

# %% [markdown]
# ## 16. Extra checks with the best model
# The best model is retrained with the same settings in three other ways and scored on a test set:
# 1. **Leakage demonstration:** the three post-booking columns `assigned_room_type`, `booking_changes` and
#    `required_car_parking_spaces` are added back. (`reservation_status` is left out: it *is* the answer
#    and would give a perfect score.)
# 2. **With `country` added:** how much would the doubtful country column (part 5) add?
# 3. **Time-based split:** train on the earliest 70% of arrivals and test on the latest 30%. This is how a
#    hotel would really use the model: learn from the past, predict the future.

# %%
def retrain_best(numeric, categorical, X_tr, y_tr, X_te, y_te):
    """Train the best model's settings on another feature set or split; return its test metrics."""
    model = clone(tuned[best_name].named_steps["model"])
    if "scale_pos_weight" in model.get_params():  # XGBoost: re-balance for this training set
        model.set_params(scale_pos_weight=(y_tr == 0).sum() / (y_tr == 1).sum())
    if isinstance(model, (RandomForestClassifier, XGBClassifier, KNeighborsClassifier)):
        model.set_params(n_jobs=-1)  # use all processor cores for this single fit
    pipe = Pipeline([("prep", make_preprocess(numeric, categorical)), ("model", model)])
    pipe.fit(X_tr[numeric + categorical], y_tr)
    return test_scores(pipe, X_te[numeric + categorical], y_te)[0]


checks = {"Main model (random 70/30 split)": results.loc[best_name, METRICS].to_dict()}

# 1) leakage: add the three post-booking columns back
X_leaky = X.join(leaky_backup[["assigned_room_type", "booking_changes", "required_car_parking_spaces"]])
checks["With 3 post-booking columns (leakage)"] = retrain_best(
    NUMERIC_FEATURES + ["booking_changes", "required_car_parking_spaces"],
    CATEGORICAL_FEATURES + ["assigned_room_type"],
    X_leaky.loc[X_train.index], y_train, X_leaky.loc[X_test.index], y_test)

# 2) country added (it is still in df, so take it from there with the same rows)
X_country = X.join(df["country"])
checks["With country added"] = retrain_best(
    NUMERIC_FEATURES, CATEGORICAL_FEATURES + ["country"],
    X_country.loc[X_train.index], y_train, X_country.loc[X_test.index], y_test)

# 3) time-based split: the earliest 70% of arrivals for training, the latest 30% for testing
cut_date = df["arrival_date"].quantile(0.70)
early = df["arrival_date"] < cut_date
print(f"Time-based split: train on arrivals before {cut_date:%d %B %Y} "
      f"({early.sum():,} bookings, {y[early].mean():.1%} cancelled); test on later arrivals "
      f"({(~early).sum():,} bookings, {y[~early].mean():.1%} cancelled)")
checks["Time-based split (train early, test late)"] = retrain_best(
    NUMERIC_FEATURES, CATEGORICAL_FEATURES, X[early], y[early], X[~early], y[~early])

check_table = pd.DataFrame(checks).T[METRICS]
save_table(check_table.round(4), "16_extra_checks")
display(check_table.round(3))

yy = np.arange(len(check_table))
fig, ax = plt.subplots(figsize=(7.5, 2.6), layout="constrained")
ax.barh(yy, check_table["f1"], height=0.55, color=BLUE)
for yi, (f1, auc) in enumerate(zip(check_table["f1"], check_table["roc_auc"])):
    ax.text(f1 + 0.01, yi, f"F1 {f1:.3f}  ·  ROC-AUC {auc:.3f}", va="center", fontsize=8, color=INK)
ax.set_yticks(yy, check_table.index)
ax.set_ylim(len(check_table) - 0.5, -0.5)
ax.set_xlim(0, 1.25)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("Test F1")
ax.set_title(f"Extra checks with the {best_name} settings")
save_figure(fig, "16_extra_checks")

# %% [markdown]
# **What this shows:**
# - **Leakage makes results look better than they are.** Adding the three post-booking columns raises F1
#   from 0.640 to 0.675 and ROC-AUC from 0.840 to 0.874. A hotel could not get this gain in practice,
#   because the information does not exist yet when the booking is made. Studies that keep such columns
#   therefore overstate what is achievable.
# - **Country adds even more** (F1 0.708, ROC-AUC 0.897). The dataset authors warn that nationality is
#   often only corrected at check-in, so much of this gain is probably leakage too. We report it but do
#   not use it.
# - **Time matters.** Trained on arrivals before 25 February 2017 and tested on later ones, the model
#   reaches F1 0.588 and ROC-AUC 0.770, lower than with the random split. The later period also has more
#   cancellations (33.2% vs 25.3%), so behaviour changed over time. A hotel using this model should
#   retrain it regularly with recent bookings.

# %% [markdown]
# ## 17. Demo: predictions for five test bookings
# For any new booking, the best model returns a chance of cancellation. Five test bookings as an example:

# %%
sample = X_test.sample(5, random_state=7)
demo = sample[["hotel", "lead_time", "market_segment", "deposit_type", "previous_cancellations",
               "total_of_special_requests", "adr"]].copy()
demo["chance of cancellation"] = final_models[best_name].predict_proba(sample)[:, 1].round(2)
demo["prediction"] = np.where(demo["chance of cancellation"] >= 0.5, "Cancelled", "Not cancelled")
demo["actual"] = y_test.loc[sample.index].map(CLASS_NAMES)
display(demo)

# %% [markdown]
# For this sample the predictions match the actual outcomes. Over the whole test set, however, 22.3% of
# predictions are wrong (accuracy 77.7%), so a different sample could easily contain mistakes.
#
# ## 18. Answers to the project questions
#
# **Q1. Can information available at booking time predict cancellations better than a simple baseline?**
# Yes. The baseline that always predicts "not cancelled" is 72.3% accurate but finds no cancellations
# (F1 = 0, ROC-AUC = 0.5). The chosen XGBoost model reaches F1 0.640, ROC-AUC 0.840 and PR-AUC 0.709 on
# unseen test bookings, using only booking-time information, and it catches 71.7% of the cancellations.
# The signal is real but moderate: 28% of cancellations are still missed, and one in five kept bookings is
# flagged by mistake.
#
# **Q2. Which model gives the best balance of precision and recall, and why?**
# The two tree ensembles. XGBoost (F1 0.640, chosen by cross-validation) and Random Forest (F1 0.641) are
# practically tied, and both are clearly ahead of the decision tree (0.601), logistic regression (0.585)
# and KNN (0.535). They combine many trees, so they can capture curved effects and interactions (for
# example, a long lead time matters more in some segments than in others) without memorising the training
# data the way one deep tree does. XGBoost is preferred because it has the best PR-AUC and ROC-AUC and a
# smaller gap between training and test scores.
#
# **Q3. Which booking details matter most?**
# Lead time is the strongest predictor. It is followed by the number of special requests, the travel
# agent, the market segment and the customer type. Previous cancellations, price and deposit type add
# smaller effects (permutation importance). Long lead times, previous cancellations and non-refundable
# deposits go with more cancellations. Special requests, earlier completed stays and repeat visits go
# with fewer (logistic regression).
#
# **Main limitations**
# - **Scope:** the data come from two hotels in Portugal in 2015–2017. Results may differ for other hotels
#   and later years; the time-based check already shows a drop.
# - **Possible updates after booking:** some kept columns may still change after the booking is made.
#   The dataset paper says guests often change details at check-in, and deposit type is computed from
#   payments made before arrival or cancellation. Even these results may therefore be slightly optimistic.
# - **Duplicates:** exact duplicate rows were treated as copies and removed. If some were separate rooms
#   of a group booking, the true share of cancellations is higher than 27.7%.
# - **Threshold:** it was chosen for F1. A hotel would choose it from its own costs of empty rooms and
#   overbooking.
