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
##Apply Preprocessing Debiasing – Reweighing
RW = Reweighing(unprivileged_groups, privileged_groups)
compas_transf = RW.fit_transform(compas)

metric_transf = BinaryLabelDatasetMetric(
    compas_transf,
    unprivileged_groups=unprivileged_groups,
    privileged_groups=privileged_groups
)

print("### FAIRNESS METRICS (POST-REWEIGHING) ###")
print("Disparate Impact:", metric_transf.disparate_impact())
print("Mean Difference:", metric_transf.mean_difference())

##Train Model Again with Reweighing
# After reweighing, convert back to pandas
df_rw = compas_transf.convert_to_dataframe()[0]

X_rw = df_rw.drop(columns=['two_year_recid'])
y_rw = df_rw['two_year_recid']

X_train_rw, X_test_rw, y_train_rw, y_test_rw = train_test_split(
    X_rw, y_rw, test_size=0.3, random_state=42)

X_train_rw_scaled = scaler.fit_transform(X_train_rw)
X_test_rw_scaled = scaler.transform(X_test_rw)

model_rw = LogisticRegression(max_iter=500)
model_rw.fit(X_train_rw_scaled, y_train_rw, sample_weight=compas_transf.instance_weights)

preds_rw = model_rw.predict(X_test_rw_scaled)

print("Accuracy After Debiasing:", accuracy_score(y_test_rw, preds_rw))

##Post-Mitigation Bias Metrics
test_rw = compas.copy()
test_rw.labels = preds_rw.reshape(-1, 1)

metrics_rw = ClassificationMetric(compas, test_rw,
                                  privileged_groups=privileged_groups,
                                  unprivileged_groups=unprivileged_groups)

print("### CLASSIFICATION METRICS (POST-MITIGATION) ###")
print("False Positive Rate Difference:", metrics_rw.false_positive_rate_difference())
print("False Negative Rate Difference:", metrics_rw.false_negative_rate_difference())
print("Equal Opportunity Difference:", metrics_rw.equal_opportunity_difference())

##Plot Improvement Comparison
plt.figure(figsize=(7,5))
plt.bar(['Before', 'After'], 
        [metrics.false_positive_rate_difference(), 
         metrics_rw.false_positive_rate_difference()])
plt.title("FPR Difference Before vs After Debiasing")
plt.ylabel("FPR Difference")
plt.show()