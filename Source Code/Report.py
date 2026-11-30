import streamlit as st
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(model = 'gemini-3.5-flash', temperature = 0.2)

st.title('AI-Assisted Data Science Report -  Exploring Seasonal Patterns in Renewable Energy Consumption')
st.write('This Data Science Report seeks to explore seasonal patterns in renewable energy consumption in the United States from 1973 to 2023.')


@st.cache_data
def load_data(file):
    return pd.read_csv(file)


upload_file = st.file_uploader(
    'Upload your CSV dataset',
    max_upload_size = 150,
    type = 'csv'
)

st.title('Part 1: Dataset overview')
st.write('Renewable Energy interests, especially in the United States, have been in the public spotlight for much of the late 20th and 21st centuries. The Clear Air Act (CAA) of 1970 set in place some of the first regulatory laws regarding air emissions in the United States, and as result the US has seen increased use of energy sources such as renewable energy and natural gases in an effort to curb widespread air pollution.')
st.write('According to the EPA, recent data, alongside forecasts, suggest that electricity demands will increase in the coming decades. It is important, then, that we examine how renewable energy sources may factor into this demand, alongside how this demand fluctuates throughout the year.')
st.write("**Research Question:** Do different types of renewable energy have seasonal patterns in their energy consumption?")

st.divider()
st.write('Before considering how our data may need to be cleaned, it is important to first discuss basic information about the dataset.')
st.write('This data is sourced from the U.S. Energy Information Administration (EIA).')


df = load_data(upload_file)

st.write('This dataset has ', df.shape[0], 'columns and ', df.shape[1], ' rows,')
st.write('Looking at the head of our data, we can see:')
st.write((df.head()))

st.write('We can observe the following columns:')
st.dataframe(df.columns)
st.write('Important to note for our columns containing our types of renewable energy, all measurements from this dataset were recorded in **trillion British Thermal Units (BTUs)**. For reference, 1 BTU is 1,055.06 joules.')

st.divider()
st.title('Part 2: Exploratory Analysis')
st.subheader('Part 2a: Data Cleaning')