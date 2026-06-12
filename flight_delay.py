import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Step 1: Locate the data file relative to this script.
base_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(base_dir, "full_data_flightdelay.csv")
# Step 2: Load a manageable slice of rows so the script runs fast.
print("Loading data (first 50000 rows)...")
data = pd.read_csv(data_path, nrows=50000)

# Step 3: Keep only the columns we need and drop missing values.
print("Picking easy columns...")
cols = ['DEP_DEL15', 'MONTH', 'DAY_OF_WEEK', 'DISTANCE_GROUP', 'CONCURRENT_FLIGHTS']
data = data[cols].dropna()
# Step 4: Separate features from the target label.
print("Preparing inputs...")
X = data[['MONTH', 'DAY_OF_WEEK', 'DISTANCE_GROUP', 'CONCURRENT_FLIGHTS']]
y = data['DEP_DEL15']
feature_names = X.columns.tolist()
# Step 5: Split the data into training and test sets.
print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
# Step 6: Train a simple logistic regression model.
print("Training model...")
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Step 7: Evaluate the model on the test set.
print("Checking performance...")
pred = model.predict(X_test)

accuracy = round(accuracy_score(y_test, pred) * 100, 2)
precision = round(precision_score(y_test, pred) * 100, 2)
recall = round(recall_score(y_test, pred) * 100, 2)
f1 = round(f1_score(y_test, pred) * 100, 2)

print("Accuracy:", accuracy, "%")
print("Precision:", precision, "%")
print("Recall:", recall, "%")
print("F1-score:", f1, "%")

# Step 8: Try a few hand-crafted examples.
print("Simple predictions:")
tests = [[6, 5, 3, 5], [12, 1, 4, 10], [3, 7, 2, 2], [9, 4, 6, 20]]
for month, day, dist, flights in tests:
    row = pd.DataFrame([[month, day, dist, flights]], columns=feature_names)
    guess = model.predict(row)[0]
    status = "Delayed" if guess else "On Time"
    print(f"Month {month}, Day {day}, Distance {dist}, Flights {flights} -> {status}")