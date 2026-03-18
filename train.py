from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# load data
X, y = load_iris(return_X_y=True)

# split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# train
model = RandomForestClassifier()
model.fit(X_train, y_train)

# save
joblib.dump(model, "model.pkl")

print("Model trained and saved")
