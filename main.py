import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

# Step 1: Load datasets
customers = pd.read_csv("customer_data.csv")
transactions = pd.read_csv("transaction_data.csv")

# Step 2: Preprocess customer data
customers.fillna(0, inplace=True)
if customers['gender'].dtype == 'object':
    encoder = LabelEncoder()
    customers['gender'] = encoder.fit_transform(customers['gender'])  # M=1, F=0

# Step 3: Process transaction data for sales trend
transactions['date'] = pd.to_datetime(transactions['date'])
transactions['month'] = transactions['date'].dt.to_period('M')
monthly_sales = transactions.groupby('month')['amount'].sum()

# Step 4: Plot and save monthly sales trend
plt.figure(figsize=(8,5))
monthly_sales.plot(kind='line', marker='o')
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.grid(True)
plt.tight_layout()
plt.savefig("monthly_sales_trend.png")
plt.show()
# Step 5: Prepare data for churn prediction
X = customers.drop(columns=['customer_id', 'churn'])  # remove ID and target
y = customers['churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Step 6: Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Step 7: Save classification report
report = classification_report(y_test, y_pred, zero_division=0)
with open("classification_report.txt", "w") as file:
    file.write(report)

print("✅ Model training complete. Check 'monthly_sales_trend.png' and 'classification_report.txt'")