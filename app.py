import streamlit as st
import pandas as pd
import pickle
import numpy as np



model = pickle.load(open('house_price_predition.pkl','rb'))
scaler = pickle.load(open('scaling.pkl','rb'))

st.title("House Price Prediction App")
st.write("Enter the details of the house to predict its price ")


# 2. User inputs (Sidebar ya main page par)
def user_input_features():
    crim = st.number_input('CRIM (Crime rate)', value=0.0)
    zn = st.number_input('ZN (Residential land zoned)', value=0.0)
    indus = st.number_input('INDUS (Non-retail business acres)', value=0.0)
    chas = st.selectbox('CHAS (Charles River dummy variable)', [0, 1])
    nox = st.number_input('NOX (Nitric oxides concentration)', value=0.0)
    rm = st.number_input('RM (Average rooms per dwelling)', value=6.0)
    age = st.number_input('AGE (Built before 1940)', value=0.0)
    dis = st.number_input('DIS (Distance to employment centers)', value=0.0)
    rad = st.number_input('RAD (Accessibility to highways)', value=1.0)
    tax = st.number_input('TAX (Property-tax rate)', value=200.0)
    ptratio = st.number_input('PTRATIO (Pupil-teacher ratio)', value=15.0)
    b = st.number_input('B (Proportion of blacks)', value=350.0)
    lstat = st.number_input('LSTAT (Lower status of population)', value=10.0)

    data = {
        'CRIM': crim, 'ZN': zn, 'INDUS': indus, 'CHAS': chas,
        'NOX': nox, 'RM': rm, 'AGE': age, 'DIS': dis,
        'RAD': rad, 'TAX': tax, 'PTRATIO': ptratio, 'B': b, 'LSTAT': lstat
    }
    features = pd.DataFrame(data, index=[0])
    return features


input_df = user_input_features()

# 3. Prediction Button
if st.button('Predict Price'):
    # Scaling the input data exactly like training
    scaled_input = scaler.transform(input_df)

    # Prediction
    prediction = model.predict(scaled_input)

    st.subheader('Predicted Price :')

    st.write(f"${prediction[0]:.2f}k")