import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, recall_score, f1_score, precision_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier

# load data
df = pd.read_csv(r"C:\Users\Kenzo\Documents\Visual Studio Code\fraudTest.csv")

# drop columns that are not useful
df.drop(columns=[
    "gender","unix_time","trans_num","first","last",
    "street","Unnamed: 0","merchant"
], inplace=True)

# work with dates
df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
df["hour"] = df["trans_date_trans_time"].dt.hour
df["day"] = df["trans_date_trans_time"].dt.dayofweek

# age from date of birth
df["dob"] = pd.to_datetime(df["dob"])
df["age"] = (pd.Timestamp.now() - df["dob"]).dt.days // 365

# distance between customer and merchant
def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

df["distance"] = haversine(df["lat"], df["long"], df["merch_lat"], df["merch_long"])

# simple customer behavior feature
df["amt_mean"] = df.groupby("cc_num")["amt"].transform("mean")
df["amt_ratio"] = df["amt"] / df["amt_mean"]

# drop unused columns
df.drop(columns=["trans_date_trans_time", "dob"], inplace=True)

# split features / target
X = df.drop(columns=["is_fraud"])
y = df["is_fraud"]

# train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# columns to encode / drop
categorical_cols = ["category", "state"]
drop_cols = ["city", "job"]

# model pipeline
model = make_pipeline(
    ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("drop", "drop", drop_cols)
        ],
        remainder="passthrough"
    ),
    RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
)

# train model
model.fit(X_train, y_train)

# get probabilities
y_proba = model.predict_proba(X_test)[:, 1]

# find a better threshold (focus on recall)
best_t = 0
best_f1 = 0

for t in np.arange(0.01, 0.5, 0.01):
    y_temp = (y_proba > t).astype(int)

    recall = recall_score(y_test, y_temp)
    f1 = f1_score(y_test, y_temp)

    if recall >= 0.80 and f1 > best_f1:
        best_f1 = f1
        best_t = t

print("best threshold:", round(best_t, 2))

# final predictions
y_pred = (y_proba > best_t).astype(int)

# evaluation
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))


import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# check how precision and recall change with threshold
thresholds = np.arange(0.01, 0.5, 0.01)

recalls = []
precisions = []

for t in thresholds:
    y_temp = (y_proba > t).astype(int)
    recalls.append(recall_score(y_test, y_temp))
    precisions.append(precision_score(y_test, y_temp))

plt.plot(thresholds, recalls, label="recall")
plt.plot(thresholds, precisions, label="precision")
plt.axvline(best_t, linestyle="--", label=f"best t = {round(best_t,2)}")

plt.xlabel("threshold")
plt.ylabel("score")
plt.title("precision vs recall")
plt.legend()
plt.show()


# confusion matrix (just easier to see than numbers)
ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
plt.title("confusion matrix")
plt.show()


# see how probabilities are distributed
plt.hist(y_proba[y_test == 0], bins=50, alpha=0.5, label="not fraud")
plt.hist(y_proba[y_test == 1], bins=50, alpha=0.5, label="fraud")

plt.legend()
plt.title("predicted probabilities")
plt.xlabel("probability")
plt.ylabel("count")
plt.show()