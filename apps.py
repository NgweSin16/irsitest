import streamlit as st
import pickle

st.set_page_config(page_title="Iris Classifier", page_icon="🌸", layout="wide")


# App title
st.title("Iris Flower Classification")
st.write("Enter flower measurements to predict the species of the iris flower.")

# User inputs

sepal_length = st.slider(
    "Sepal Length (cm)",
    4.3, #minimum value
    7.9, #maximum value
    5.0 #default value
)

sepal_width = st.slider(
    "Sepal Width (cm)",
    2.0,
    4.4,
    3.0
)

petal_length = st.slider(
    "Petal Length (cm)",
    1.0,
    7.0,
    4.0
)

petal_width = st.slider(
    "Petal Width (cm)",
    0.1,
    2.5,
    1.0
)

inputs = [[sepal_length, sepal_width, petal_length, petal_width]]

# Prediction button
if st.button("Predict 🌸"):
        with open('knn_model.pkl', 'rb') as f:
            knn = pickle.load(f)

        prediction = knn.predict(inputs)[0] #want to get the first value of the prediction array
        print(prediction)
        class_names = ['Setosa', 'Versicolor', 'Virginica']
        st.success(f"The predicted species is: {class_names[prediction]}")