"""Train a Random Forest on the Iris dataset and save it to disk."""
import joblib
import sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
accuracy = model.score(X_test, y_test)
print("Test accuracy: {:.4f}".format(accuracy))
print("Classes: {}".format(iris.target_names.tolist()))
joblib.dump(model, "iris_model.pkl")
print("Saved iris_model.pkl")
print("Trained with scikit-learn {} - this MUST match requirements.txt".format(sklearn.__version__))
