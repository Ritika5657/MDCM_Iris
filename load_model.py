import pickle
import numpy as np

# Load saved model
with open("iris_model.pkl", "rb") as file:
    model = pickle.load(file)

# Sample input: sepal length, sepal width, petal length, petal width
sample = np.array([[5.1, 3.5, 1.4, 0.2]])

prediction = model.predict(sample)
print("Predicted class:", prediction)
