import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

st.title("📊 Wine Data Analysis")

df = pd.read_csv("winequality-red.csv")

# Remove Id column
if "Id" in df.columns:
    df = df.drop("Id", axis=1)

st.subheader("Dataset Preview")
st.write(df.head())

st.subheader("Dataset Shape")
st.write(df.shape)

st.subheader("Missing Values")
st.write(df.isnull().sum())

# Correlation heatmap
st.subheader("Correlation Heatmap")

fig, ax = plt.subplots(figsize=(12,8))

sns.heatmap(df.corr(), annot=True, cmap="coolwarm", ax=ax)

st.pyplot(fig)

# Quality distribution
st.subheader("Wine Quality Distribution")

fig2, ax2 = plt.subplots()

sns.countplot(x='quality', data=df, ax=ax2)

st.pyplot(fig2)