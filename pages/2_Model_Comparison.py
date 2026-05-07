import streamlit as st
import pandas as pd

st.title("🤖 Model Comparison")

data = {
    "Model": ["Random Forest", "SGD", "SVC"],
    "Accuracy": [0.91, 0.82, 0.88]
}

df = pd.DataFrame(data)

st.table(df)

st.bar_chart(df.set_index("Model"))