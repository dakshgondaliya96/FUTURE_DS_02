# FUTURE_DS_02
<br>
# Customer Retention and Churn Analysis

Analysis of 7,043 telecom subscription customers (Telco Customer Churn dataset).

## Key findings
- 26.5% of customers churned, representing 30.5% of monthly charges.
- Month-to-month customers in their first year churn at 51.4% and make up 54.8% of all churners.
- Churn by contract: month-to-month 42.7%, one year 11.3%, two year 2.8%.
- Fibre internet and electronic check payment are linked with higher churn.

![Churn by tenure](churn_by_tenure.png)
![Churn by contract](churn_by_contract.png)

## Recommendations
1. Onboarding calls and check-ins in the first 90 days.
2. Offer a discount for moving to a one-year contract.
3. Review fibre price and service quality; add an exit survey.
4. Trial free tech support and online security for new users.
5. Encourage automatic payment.

## Method
Cleaning, cohort analysis by tenure and plan, Kaplan-Meier lifetime estimate and logistic regression (test AUC 0.84).

## Limits
Results show links, not proof of cause. The data has no signup dates, regions or recorded churn reasons.

## Run
    pip install pandas numpy scikit-learn matplotlib
    python churn_analysis.py
