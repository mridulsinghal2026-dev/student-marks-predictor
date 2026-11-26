# Student Marks Predictor
# A simple ML project using Linear Regression
# Made while learning Python and Machine Learning

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# 1. Load the data
data = pd.read_csv("students.csv")
print("First 5 rows of data:")
print(data.head())
print()

# 2. Separate inputs (X) and the thing we want to predict (y)
X = data[["hours_studied", "attendance", "previous_score"]]
y = data["final_marks"]

# 3. Split into training and testing data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Test the model
predictions = model.predict(X_test)
print("Mean Absolute Error:", round(mean_absolute_error(y_test, predictions), 2))
print("R2 Score:", round(r2_score(y_test, predictions), 2))
print()

# 6. Plot actual vs predicted marks
plt.scatter(y_test, predictions, color="blue")
plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.title("Actual vs Predicted Marks")
plt.savefig("result.png")
print("Graph saved as result.png")
print()

# 7. Let the user try it
print("--- Predict your own marks ---")
hours = float(input("Hours studied per day: "))
attendance = float(input("Attendance (%): "))
prev = float(input("Previous exam score: "))

new_student = pd.DataFrame(
    [[hours, attendance, prev]],
    columns=["hours_studied", "attendance", "previous_score"],
)
result = model.predict(new_student)[0]
print("Predicted final marks:", round(result, 1))
