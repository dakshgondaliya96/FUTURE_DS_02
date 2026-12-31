# Customer Retention Analysis
import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# Clean
df = pd.read_csv("Telco_Customer_Churn.csv")
print("Shape:", df.shape, "| Duplicate IDs:", df.customerID.duplicated().sum())
df["TotalCharges"] = pd.to_numeric(df.TotalCharges, errors="coerce")
blank = df.TotalCharges.isna()
print("Blank TotalCharges:", blank.sum(), "| their tenure:", df[blank].tenure.unique())
df["TotalCharges"] = df.TotalCharges.fillna(0)
df["Churned"] = (df.Churn == "Yes").astype(int)
df["SeniorCitizen"] = df.SeniorCitizen.map({0: "No", 1: "Yes"})
df["Cohort"] = pd.cut(df.tenure, [-1, 6, 12, 24, 48, 72],
                      labels=["0-6 months", "7-12", "13-24", "25-48", "49-72"])
df.to_csv("churn_clean.csv", index=False)

def rate(col):
    g = df.groupby(col, observed=True).Churned.agg(customers="size", churn="mean")
    g["churn"] = (g.churn * 100).round(1); return g

print(f"\nOverall churn: {df.Churned.mean()*100:.2f}% ({df.Churned.sum()})")
for c in ["Cohort", "Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity",
          "SeniorCitizen", "Partner", "Dependents", "PaperlessBilling", "gender"]:
    print("\n", rate(c))
print("\nChurn % by cohort and contract:\n",
      (df.pivot_table(index="Cohort", columns="Contract", values="Churned", observed=True) * 100).round(1))
print(df.pivot_table(index="Cohort", columns="Contract", values="Churned", aggfunc="size", observed=True))

# Lifetime: Kaplan-Meier survival (share still subscribed after t months)
def survival(d, months=(1, 3, 6, 12, 24, 36, 48, 60, 72)):
    s, out = 1.0, {}
    for t in range(0, 73):
        at_risk = (d.tenure >= t).sum()
        if at_risk: s *= 1 - ((d.tenure == t) & (d.Churned == 1)).sum() / at_risk
        if t in months: out[t] = round(s * 100, 1)
    return out
print("\nSurvival all:", survival(df))
for k, d in df.groupby("Contract"): print(k, survival(d))
print("\nMedian tenure:", df.groupby("Churn").tenure.median().to_dict())
print("Monthly charges:", df.groupby("Churn").MonthlyCharges.mean().round(2).to_dict())
lost = df[df.Churned == 1].MonthlyCharges.sum()
print(f"Monthly revenue lost: {lost:,.0f} of {df.MonthlyCharges.sum():,.0f} ({lost/df.MonthlyCharges.sum()*100:.1f}%)")

# Drivers: logistic regression (effects holding other factors equal)
X = pd.get_dummies(df[["Contract","InternetService","PaymentMethod","TechSupport","OnlineSecurity",
                       "PaperlessBilling","SeniorCitizen","Dependents"]], drop_first=True, dtype=float)
X["tenure_years"] = df.tenure / 12
Xtr, Xte, ytr, yte = train_test_split(X, df.Churned, test_size=.2, random_state=42, stratify=df.Churned)
m = LogisticRegression(max_iter=5000).fit(Xtr, ytr)
print("\nTest AUC:", round(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]), 3))
print(pd.Series(np.exp(m.coef_[0]), index=X.columns).sort_values().round(2))

# Priority segment
seg = df[(df.Contract == "Month-to-month") & (df.tenure <= 12)]
print(f"\nMonth-to-month, first year: {len(seg)} customers, churn {seg.Churned.mean()*100:.1f}%, "
      f"{seg.Churned.sum()/df.Churned.sum()*100:.1f}% of all churners")

# Charts
import matplotlib.pyplot as plt
for col, name, title in [("Cohort", "churn_by_tenure.png", "Churn rate by months as a customer"),
                         ("Contract", "churn_by_contract.png", "Churn rate by contract")]:
    ax = rate(col).churn.plot.bar(figsize=(8, 5), rot=0)
    ax.bar_label(ax.containers[0], fmt="%.1f%%")
    ax.set_title(title); ax.set_xlabel(""); ax.set_ylabel("Churn (%)")
    plt.tight_layout(); plt.savefig(name, dpi=150); plt.close()
