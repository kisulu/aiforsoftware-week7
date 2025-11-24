import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from aif360.datasets import CompasDataset
from aif360.metrics import BinaryLabelDatasetMetric, ClassificationMetric
from aif360.algorithms.preprocessing import Reweighing

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

##LoadDataset
# Load COMPAS dataset directly from AIF360
compas = CompasDataset()

# Convert to Pandas
df = compas.convert_to_dataframe()[0]

df.head()

##Basic Checks
print("Total Rows:", len(df))
df['race'].value_counts()

##Define Privileged / Unprivileged Groups
privileged_groups = [{'race': 1}]        # Caucasian
unprivileged_groups = [{'race': 0}]      # African-American

##Bias Metrics (Pre-Mitigation)
metric = BinaryLabelDatasetMetric(compas,
                                  privileged_groups=privileged_groups,
                                  unprivileged_groups=unprivileged_groups)

print("### FAIRNESS METRICS (PRE-MITIGATION) ###")
print("Disparate Impact:", metric.disparate_impact())
print("Mean Difference:", metric.mean_difference())

##Train a Simple Model (Logistic Regression)
X = df.drop(columns=['two_year_recid'])
y = df['two_year_recid']

# Create train/test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Scale numeric features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(max_iter=500)
model.fit(X_train_scaled, y_train)

preds = model.predict(X_test_scaled)
print("Accuracy:", accuracy_score(y_test, preds))


##Compute Classification Metrics
test = compas.copy()
test.labels = preds.reshape(-1, 1)

metrics = ClassificationMetric(compas, test,
                               privileged_groups=privileged_groups,
                               unprivileged_groups=unprivileged_groups)

print("### CLASSIFICATION METRICS ###")
print("False Positive Rate Difference:", metrics.false_positive_rate_difference())
print("False Negative Rate Difference:", metrics.false_negative_rate_difference())
print("Equal Opportunity Difference:", metrics.equal_opportunity_difference())

##Visualize Bias – False Positive Rates
groups = ['Unprivileged (Black)', 'Privileged (White)']
fpr_values = [metrics.false_positive_rate(unprivileged_groups),
              metrics.false_positive_rate(privileged_groups)]

plt.figure(figsize=(7,5))
plt.bar(groups, fpr_values)
plt.title("False Positive Rate Comparison (Before Mitigation)")
plt.ylabel("FPR")
plt.show()




