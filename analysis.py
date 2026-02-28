import pandas as pd

# Load Excel file
df = pd.read_excel("European_Bank.csv.xlsx")

print("Shape of dataset:", df.shape)

print("\nColumns:")
print(df.columns)

print("\nFirst 5 rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print("\nChurn distribution:")
print(df['Exited'].value_counts())
churn_rate = df['Exited'].mean() * 100
print("Churn Rate: {:.2f}%".format(churn_rate))
engagement_churn = pd.crosstab(df['IsActiveMember'], df['Exited'], normalize='index') * 100
print(engagement_churn)
product_churn = pd.crosstab(df['NumOfProducts'], df['Exited'], normalize='index') * 100
print(product_churn)
print(df['NumOfProducts'].value_counts())
high_balance_threshold = df['Balance'].quantile(0.75)

high_balance_inactive = df[
    (df['Balance'] > high_balance_threshold) &
    (df['IsActiveMember'] == 0)
]

print("High balance threshold:", high_balance_threshold)
print("High balance inactive customers:", high_balance_inactive.shape[0])
print("Churn rate among them:", high_balance_inactive['Exited'].mean()*100)
df['EngagementScore'] = (
    df['IsActiveMember'] * 2 +
    df['HasCrCard'] * 1 +
    df['NumOfProducts'] * 1.5
)

print(df[['IsActiveMember','HasCrCard','NumOfProducts','EngagementScore']].head())
engagement_score_analysis = pd.crosstab(
    pd.qcut(df['EngagementScore'], 4),
    df['Exited'],
    normalize='index'
) * 100

print(engagement_score_analysis)
def risk_segment(row):
    if row['IsActiveMember'] == 0 and row['NumOfProducts'] == 1:
        return "High Risk"
    elif row['EngagementScore'] <= 2.5:
        return "Very High Risk"
    elif row['NumOfProducts'] == 2:
        return "Low Risk"
    else:
        return "Moderate Risk"

df['RiskSegment'] = df.apply(risk_segment, axis=1)

print(pd.crosstab(df['RiskSegment'], df['Exited'], normalize='index') * 100)
import matplotlib.pyplot as plt

risk_churn = df.groupby('RiskSegment')['Exited'].mean() * 100

risk_churn.plot(kind='bar')
plt.ylabel("Churn Percentage")
plt.title("Churn Rate by Risk Segment")
plt.show()
print("\n--- KPI SUMMARY ---")

engagement_retention_ratio = (
    df[df['IsActiveMember'] == 1]['Exited'].mean() /
    df[df['IsActiveMember'] == 0]['Exited'].mean()
)

product_depth_effect = (
    df[df['NumOfProducts'] == 1]['Exited'].mean() -
    df[df['NumOfProducts'] == 2]['Exited'].mean()
) * 100

high_balance_disengagement_rate = high_balance_inactive['Exited'].mean() * 100

print("Engagement Retention Ratio:", round(engagement_retention_ratio, 2))
print("Product Depth Impact (% difference 1 vs 2 products):", round(product_depth_effect, 2))
print("High-Balance Disengagement Rate:", round(high_balance_disengagement_rate, 2))