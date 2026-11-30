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
st.write('Renewable Energy interests, especially in the United States, have been in the public spotlight for much of the late 20th and 21st centuries. The Clean Air Act (CAA) of 1970 set in place some of the first regulatory laws regarding air emissions in the United States, and as result the US has seen increased use of energy sources such as renewable energy and natural gases in an effort to curb widespread air pollution.')
st.write('According to the EPA, recent data, alongside forecasts, suggest that electricity demands will increase in the coming decades. It is important, then, that we examine how renewable energy sources may factor into this demand, alongside how this demand fluctuates throughout the year.')
st.write("**Research Question:** Do different types of renewable energy have seasonal patterns in their energy consumption?")

st.divider()
st.write('Before considering how our data may need to be cleaned, it is important to first discuss basic information about the dataset.')
st.write('This data is sourced from the U.S. Energy Information Administration (EIA).')


df = load_data(upload_file)

renewable_types = ['Hydroelectric Power', 'Geothermal Energy', 'Solar Energy', 'Wind Energy', 'Wood Energy', 'Waste Energy', 'Fuel Ethanol, Excluding Denaturant', 'Biomass Losses and Co-products', 'Biomass Energy', 'Renewable Diesel Fuel', 'Other Biofuels', 'Conventional Hydroelectric Power', 'Biodiesel']

st.write('This dataset has ', df.shape[0], 'rows and ', df.shape[1], ' columns.')
st.write('Looking at the head of our data, we can see:')
st.write((df.head()))

st.write('We can observe the following rows:')
st.dataframe(df.columns)
st.write('It is important to note for our rows containing our types of renewable energy, all measurements from this dataset were recorded in **trillion British Thermal Units (BTUs)**. For reference, 1 BTU is 1,055.06 joules.')

st.divider()
st.title('Part 2: Exploratory Analysis')
st.subheader('Part 2a: Data Cleaning')
st.write('As you may have observed from reviewing the row names, there is a spelling error in the "Sector" section. Commercial is mispelled as "Commerical". To keep this dataset consistent, this category will be changed to read the correct spelling, Commercial.')
st.code("df['Sector'] = df['Sector'].replace('Commerical', 'Commercial')")
df['Sector'] = df['Sector'].replace('Commerical', 'Commercial')

st.write(df['Sector'])

st.write('A general overview of important factors to consider in our data.')
st.write('Number of null values: ', df.isnull().sum().sum())
st.write('Number of duplicate values: ', df.duplicated().sum())
st.write('Number of unique values by categories: ', df.nunique())


st.divider()
st.write('Since our dataset is measuring energy *output*, we should expect to have all positive numbers, since logically a renewable energy source cannot have negative energy consumption.')
df_numbers = df.select_dtypes('number')
negatives = (df_numbers < 0).sum()
st.write(negatives)

st.write('Any other category may raise a concern, but it is actually plausible to have a negative value for Hydroelectric power consumption. According to the EIA, some plants require energy to pump water uphill. Because of this, "pumped storage hydroplants have net negative electricity generation balances, meaning that they consume more energy than they store".')

# Plan to use LLM here to discuss this negative value for later machine learning modeling

st.divider()
st.write('This dataset spans 51 years from 1973 to 2024. That means that we should have 3120 columns accounting for each Year -> Month -> Sector, but we only have 3060.')
st.write('Observing the bottom portion of our dataset:')
st.write(df.tail())
st.write('We can see that the data for 2024 is incomplete, since it only accounts for up to January of that year. Because of this, the data from 2024 will be dropped, since we cannot properly analyze its seasonal changes if only one month of data is present')
st.code("df = df[df['Year'] != 2024]")

df = df[df['Year'] != 2024]

st.write('To check that these values were dropped, we can once again look at the tail of our dataset:')
st.write(df.tail())

st.write('Similarly, I will also be dropping the Total Renewable Energy column. This is feasible for the scope of this project because this category does not represent new information. Instead, it combines all other renewable energy categories into one total amount. Since we will be examining individual energy consumption per renewable energy source, we do not need the total.')
st.code("df = df.drop(columns=['Total Renewable Energy'])")

df = df.drop(columns=['Total Renewable Energy'])
st.write('To check that this column was dropped, we can look at the head of our dataset:')
st.write(df.tail())

st.divider()
zero_rows = (df[renewable_types] == 0).sum()
st.write('Number of zero values:', zero_rows.sum())

plt.barh(zero_rows.index, zero_rows.values)
plt.title('Number of Zeros by Renewable Energy Type')

st.pyplot(plt.gcf())
st.caption('Figure 1: Displays the number of zero values broken up by category. We can observe that our fuel categories (Biodiesel, Renewable Diesel, and other biofuels) have the highest number of zero values while Biomass and Wood Energy have the least number of zero values. This makes sense considering fuels as renewable energy started to be used commercially in the United States around the 1990s, as compared to more established renewable energy sources.')

st.write('In the description of this dataset, 0 values are either "Not Available," "No Data Reported," or "Not Meaningful".')
st.write('Since there is no reliable way to determine what a particular 0 value might mean, especially because of how renewable energy trends shift over time, I have chosen to retain 0 values in this dataset.')
st.write('This will help to make sure that legitimate values, whether they are not meaningful or represent an actual recorded amount, are not changed unnecessarily. It is important to consider further along in this project though how these 0 values may influence our calculations, and care will be given to discussing these impacts later on in individual sections.')


st.divider()
# Outlier + anomoly detection to be implemented later


st.subheader('Part 2b. Descriptive Statistics')
df_descriptive_year = df.drop(columns=['Year'])
df_descriptive = df_descriptive_year.drop(columns=['Month'])
st.write(df_descriptive.describe())

st.write('Mean Energy consumption by type across months:')

df_means = df.groupby(['Year', 'Month'])[renewable_types].sum()
df_summation = df_means.groupby('Month')[renewable_types].mean()

st.write(df_summation)

# Line graph here w/ that same data, just visualized! 



st.divider()
st.header('Part 3: Statistical Analysis & Hypothesis Testing')