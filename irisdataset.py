# TASK 1: IRIS DATASET - DECISION TREE CLASSIFIER

# 1. Import necessary libraries
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report

# 2. Load the Iris dataset
iris = datasets.load_iris()
X = iris.data  # These are the features (measurements of the flowers)
y = iris.target # This is the label (the species of the flower)

# 3. Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# This splits the data: 80% for training the model, 20% for testing it.

# 4. Create and train the Decision Tree model
model = DecisionTreeClassifier(random_state=42)
# This initializes our model, the Decision Tree.
model.fit(X_train, y_train)
# This is where the model LEARNS the patterns from the training data.

# 5. Use the model to make predictions on the test set
y_pred = model.predict(X_test)
# This is where the model PREDICTS the species for the test flowers it has never seen.

# 6. Evaluate the model's performance
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')

# Accuracy: How many did it get right overall?
# Precision: When it predicts a species, how often is it correct?
# Recall: For all flowers of a species, how many did it successfully find?

# 7. Print out the results
print("Model Evaluation Metrics:")
print(f"Accuracy:  {accuracy:.2f}")
print(f"Precision: {precision:.2f}")
print(f"Recall:    {recall:.2f}")
print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))
