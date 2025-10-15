
import streamlit as st
import pickle
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

# Load the trained model
with open('best_classifier_model.pkl', 'rb') as f:
  model = pickle.load(f)

data = load_breast_cancer()
feature_names = data.feature_names

st.title('Breast Cancer Prediction')
st.write('Enter the values for each feature below:')

user_input = []
for feat in feature_names:
  val = st.number_input(feat, value=0.0, format='%f')
  user_input.append(val)

if st.button('Predict'):
  input_array = np.array(user_input).reshape(1, -1)
  pred = model.predict(input_array)[0]
  prediction = 'Benign' if pred == 1 else 'Malignant'
  st.success(f'Prediction: {prediction}')
