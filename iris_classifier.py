import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Step 1: Load the dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = iris.target

# Step 2: Explore the data
print("First 5 rows:")
print(df.head())
print("\nDataset size (rows, columns):", df.shape)
print("\nNumber of flowers in each species (0=setosa, 1=versicolor, 2=virginica):")
print(df["species"].value_counts())
print("\nMissing values:")
print(df.isnull().sum())

# Step 3: Prepare the data
X = df[iris.feature_names]
y = df["species"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))

# Step 4: Train the model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# Step 5: Test the model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print("\nModel accuracy on test data:", round(accuracy * 100, 2), "%")

# Step 6: Predict a new flower
new_flower = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=iris.feature_names)
result = model.predict(new_flower)
print("\nPredicted species for the new flower:", iris.target_names[result[0]])