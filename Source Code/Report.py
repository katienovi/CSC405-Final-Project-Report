import streamlit as st
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats
from scipy.stats import f_oneway
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
 

from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(model = 'gemini-3.5-flash-lite', temperature = 0.2)

st.title('AI-Assisted Data Science Report -  Exploring Seasonal Patterns in Renewable Energy Consumption')
st.write('This Data Science Report seeks to explore seasonal patterns in renewable energy consumption in the United States from 1973 to 2023.')
st.write('A link to the accompanying GitHub Repository for this project can be found here: https://github.com/katienovi/CSC405-Final-Project-Report')

@st.cache_data
def load_data(file):
    return pd.read_csv(file)


upload_file = st.file_uploader(
    'Upload your CSV dataset',
    max_upload_size = 150,
    type = 'csv'
)

if upload_file is not None:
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

    st.write('We can observe the following columns:')
    st.dataframe(df.columns)
    st.write('It is important to note for our columns containing our types of renewable energy, all measurements from this dataset were recorded in **trillion British Thermal Units (BTUs)**. For reference, 1 BTU is 1,055.06 joules.')

    st.divider()
    st.title('Part 2: Exploratory Analysis')
    st.subheader('Part 2a: Data Cleaning')
    st.write('As you may have observed from reviewing the column names, there is a spelling error in the "Sector" section. Commercial is mispelled as "Commerical". To keep this dataset consistent, this category will be changed to read the correct spelling, Commercial.')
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

    if upload_file is not None:
        data = load_data(upload_file)

        summary = f"""
        Dataset shape: 
        {data.shape}

        Columns:
        {data.dtypes}

        Missing Values:
        {data.isnull().sum()}

        Basic statistics:
        {data.describe(include='all').transpose()}

        Negative values:
        {negatives}
        """

    if "overview" not in st.session_state:
        st.session_state.overview = None

    if st.session_state.overview is None:

        prompt = f"""
        You are a data analyst.

        Analyze the following dataset summary and negative value amounts and give a recommendation on what to do with negative values when doing machine learning.

        Dataset:
        {summary}

        """
        response = llm.invoke(prompt)

        st.session_state.overview = response.content


    st.subheader("AI Analysis Overview")

    with st.expander('AI Discussion'):
        st.write('Here I discussed with AI what do with my negative value in the context of later machine modeling steps. The response was:')
        with st.chat_message("assistant"):
            st.write('Recommendations for Machine Learning: Because there is only 1 negative value and the dataset is a complete time series, handle it based on your inspection and pipeline:')
            st.write('A. Do Not Drop the Row - Even though 1 row is only 0.03 percent of the data, dropping it breaks the monthly sequence (613 months per sector). That causes problems for lag features, rolling averages, and time-series splits.')
            st.write('B. Option 1: Clip to 0.0 (Recommended for Most ML Pipelines). If inspection shows a tiny rounding artifact (such as -0.001), a data-entry error, or a model/preprocessing step that requires non-negative values: Action: Replace the negative value with 0.0 (or interpolate between the previous and next month for that same Sector if it is a large obvious error). Why it works well here: Over half of Hydroelectric Power is already 0.0, so clipping 1 value to 0.0 has almost no effect on accuracy while avoiding math errors in log(x), sqrt(x), Box-Cox transforms, or non-negative models (such as Poisson/Gamma regression or Non-Negative Matrix Factorization). If Hydroelectric Power is used to predict Total Renewable Energy, check whether you need exact additivity. ')
            st.write('C. Option 2: Keep It As-Is. If inspection shows a legitimate negative net value (such as pumped storage consumption or a net adjustment) and you want to keep the real-world accounting: Action: Leave the value unchanged. Pipeline adjustments needed: Works with tree-based models (XGBoost, LightGBM, Random Forest), Linear/Ridge/Lasso regression, and neural networks using StandardScaler or RobustScaler. Avoid log or Box-Cox transforms on Hydroelectric Power. To reduce skewness across all energy columns, use a Yeo-Johnson transform (which supports negative values and zero) or np.arcsinh(x) instead of np.log1p(x). ') 
        with st.chat_message("user"):
            st.write('With this information in mind, I plan to keep the value and not drop the row. I agree with the LLMs analysis that dropping the row will disrupt the dataset. As we discussed earlier, this data point could genuinely be valid. Since the listed Machine Learning Models work with leaving the value unchanged, I will most likely keep it.')
            st.write('Decision: Tentatively Accept')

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
    st.write('I am choosing not to run a seperate step for outlier detection here. Between 1973 and 2023, different types of renewable energy consumption have seen massive changes in their usage, especially in the United States. We have already discussed our handling of negative values, and zero values will be handled in the step after this.')
    st.write('Removing any outliers/anomalies in this dataset runs the risk of removing real valid data points simply because we are not accounting for trend shifts over time, especially because this dataset covers a wide range of years. We want to be able to have all of our valid data values, and using outlier strategies like IQR run the risk of flagging actual values that occurred because of trends, or even because of seasonality.')


    st.divider()
    zero_rows = (df[renewable_types] == 0).sum()
    st.write('Number of zero values:', zero_rows.sum())

    plt.barh(zero_rows.index, zero_rows.values)
    plt.title('Number of Zeros by Renewable Energy Type')

    st.pyplot(plt.gcf())
    st.caption('Figure 1: Displays the number of zero values broken up by category. We can observe that our fuel categories (Biodiesel, Renewable Diesel, and other biofuels) have the highest number of zero values while Biomass and Wood Energy have the least number of zero values. This makes sense considering fuels as renewable energy started to be used commercially in the United States around the 1990s, as compared to more established renewable energy sources.')
    plt.clf()

    st.write('In the description of this dataset, 0 values are either "Not Available," "No Data Reported," or "Not Meaningful".')
    st.write('Since there is no reliable way to determine what a particular 0 value might mean, especially because of how renewable energy trends shift over time, I have chosen to retain 0 values in this dataset.')
    st.write('This will help to make sure that legitimate values, whether they are not meaningful or represent an actual recorded amount, are not changed unnecessarily. It is important to consider further along in this project though how these 0 values may influence our calculations.')


    st.divider()

    st.subheader('Part 2b. Descriptive Statistics')
    df_descriptive_year = df.drop(columns=['Year'])
    df_descriptive = df_descriptive_year.drop(columns=['Month'])
    st.write(df_descriptive.describe())

    st.write('Mean Energy consumption by type across months:')

    df_means = df.groupby(['Year', 'Month'])[renewable_types].sum()
    df_summation = df_means.groupby('Month')[renewable_types].mean()

    st.write(df_summation)
    x = df_summation.index

    for col in renewable_types:
        plt.plot(x, df_summation[col])
        plt.title(f'Mean Energy consumption for {col} across months')
        plt.xlabel('Month')
        plt.ylabel('Energy consumption in trillion BTUs')
        st.pyplot(plt.gcf())
        plt.clf()

    st.subheader('Line Graph Analysis:')
    st.write('Looking at each of our line graphs displaying the Mean Energy consumption per renewable energy source across each month, we can observe:')
    st.write('Hydroelectric Power: We can observe a large dip from June to August before it picks up again. This makes sense, as Summer seasons may see more frequent dry spells and heat waves that limit the available hydropower.')
    st.write('Geothermal Energy: We can observe the largest dip at the beginning of the year, although datapoints in this graph stay relatively consistent around 5-6, which makes sense considering Geothermal Energy is extracted from within the Earth and is therefore not entirely dependent on seasonal changes.')
    st.write('Solar Energy: We can observe that Solar Energy consumption has a curve that increases until mid-Summer months and then declines. This lines up with seasonal patterns in the United States, as the day is usually longer in the Summer months as compared to Winter.')
    st.write('Wind Energy: We can observe that Wind Energy consumption decreases around April and continues decreasing until August. This observation makes sense, since in the United States, Summer months usually see lighter winds.')
    st.write('Wood Energy: We can observe a dip from January to February that then rises and continues to fluctuate throughout the rest of the year. There is a notable increase in June.')
    st.write('Waste Energy: We can observe a similar pattern to Wood Energy in Waste energy, where there is a decrease in February that then rises and fluctuates for the rest of the year.')
    st.write('Fuel Ethanol: We can observe that Fuel Ethanol seems to increase throughout the year (although the graph only scales from 31 to 37) with occasional dips.')
    st.write('Biomass Losses and Co-Products: We can observe that Biomass Losses and Co-Products heavily fluctuates throughout the year. ')
    st.write('Biomass Energy: We can observe multiple fluctuations in this graph, which match up with how Biomass Energy usage may fluctuate throughout the year, instead of on a fixed pattern.')
    st.write('Renewable Diesel Fuel: We can observe that there is a steady rise until June, where there is a small dip until July that eventually rises again. These small fluctuations are normal in renewable diesel fuel consumption.')
    st.write('Other Biofuels: We can observe that, while the scale of this graph is not particularly large, there is an increase throughout the year, with a few small dips/plateus from August to October as fall begins.')
    st.write('Conventional Hydroelectric Power: We can observe a similar pattern to what we saw for Hydroelectric power, with a large dip beginning in June through August before it picks up again.')
    st.write('Biodiesel: We can observe that Biodiesel usage begins increasing in January and keeps increasing throughout the year.')

    st.write('These are preliminary findings based on the graphs. We will further analyse these seasonal patterns through Hypothesis Testing.')

    st.divider()
    st.header('Part 3: Statistical Analysis & Hypothesis Testing')
    if "analysis" not in st.session_state:
        st.session_state.analysis = None

    if st.session_state.analysis is None:

        prompt = f"""
        You are an expert data analyst and statistician.

        Analyze the following dataset and make recommendations on what type of Hypothesis testing should be used. The Research Question is Do different types of renewable energy have seasonal patterns in their energy consumption?

        Dataset:
        {summary}
        """
        response = llm.invoke(prompt)

        st.session_state.analysis = response.content


    st.subheader("AI Analysis Overview")

    with st.expander('AI Discussion'):
        st.write('For my Statistical Analysis & Hypothesis Testing step I asked AI what type of hypothesis testing I should consider. The response was:')
        with st.chat_message("assistant"):
            st.write('Recommended Hypothesis Testing Approach')
            st.write('To test whether different types of renewable energy exhibit seasonal patterns, evaluate whether energy consumption differs significantly across months or seasons (such as Spring, Summer, Autumn, and Winter). Because energy data is typically non-normal, heavily skewed, and exhibits temporal autocorrelation (time-series dependence over time), a tiered testing approach is recommended.')
            st.write('Approach A: Non-Parametric ANOVA (Best for Skewed Energy Data: Variables such as solar, wind, and biofuels often have non-normal distributions and contain many zeros, meaning standard parametric ANOVA may violate model assumptions. Test: Kruskal-Wallis $H$-test (one-way ANOVA on ranks). Null Hypothesis ($H_0$): The distribution of energy consumption is the same across all 12 months (no seasonal pattern). Alternative Hypothesis ($H_1$): At least one month has a significantly different distribution of energy consumption. Post-Hoc Test: If the Kruskal-Wallis test is significant, follow up with Dunn’s Test using a Bonferroni correction to identify which specific months differ from one another.')
            st.write('Approach B: Repeated Measures & Time-Series Decomposition (Best for Trend + Seasonality): Use this approach when accounting for multi-year time-series data (such as 1985 to 2024) where long-term growth trends and repeated yearly observations matter. Repeated Measures Tests: Use Repeated Measures ANOVA if the data can be normalized via transformation (such as $\log(x + 1)$), or use the Friedman Test as a non-parametric alternative for repeated measures across time blocks. Time-Series Modeling: Instead of relying solely on a cross-sectional test, apply Seasonal-Trend Decomposition using LOESS (STL) or fit a SARIMAX (Seasonal Autoregressive Integrated Moving-Average) model. You can then evaluate the seasonal component using periodograms, seasonal term significance in SARIMAX, or ANOVA on the extracted seasonal indices.')
        with st.chat_message('user'):
            st.write('I agree with the LLMs recommendation to use ANOVA testing here, although I will not be using the Friedman Test or Time-Series Modeling, since that is above the scope of my knowledge and the scope of this class. I will instead be using one-way ANOVA testing. This decision makes sense here because we are comparing a hypothesis concerning 13 groups based on seasonal trends. It is important to acknowledge though that our ANOVA analysis may be limited because our observations, especially considering there may be similarities between months in different years, are not necessarily independent. That being said, I still believe for the scope of this class and for my data that a one-way ANOVA will be effective.')
            st.write('Decision: Modified')

    st.write('I will be using ANOVA testing to further analyze my research question and observe if different types of renewable energy do in fact have seasonal trends.')
    st.write('Null Hypothesis: Energy consumption is consistent across all 12 months, and there is no link to seasonal patterns in energy consumption.')
    st.write('Alternate Hypothesis: Energy consumption is not consistent across all 12 months. There is at least 1 month where there is a statistically signficant difference in energy consumption.')

    if "anova" not in st.session_state:
        st.session_state.anova = None

    if st.session_state.anova is None:

        prompt = f"""
        You are an expert data analyst and python coder, with a speciality in statistical analysis.

        Using the provided dataset and columns to write executable python code to run ANOVA testing for each renewable energy source type.

        Requirements:
        - Ignore 'Total Renewable Energy'
        - Aggregate monthly values appropriately.
        - Only return back Python code. Do not give unneccessary comments.
        - Do not hallucinate rows or columns that are not present.

        Dataset:
        {summary}

        Renewable energy columns:
        {renewable_types}
        """
        response = llm.invoke(prompt)

        st.session_state.anova = response.content

    with st.expander('A quick note on my ANOVA testing'):
        with st.chat_message('User'):
            st.write('For the following ANOVA tests, I used my gemini LLM to generate code. I reviewed the code before implementing, and decided later to add another ANOVA test for more recent years (2015 to 2023) to account for new rises in renewable energy sources. I also slightly modified the code by removing unnecessary comment lines and adding a column in the final ANOVA table to quickly show which categories were significant')
            st.write('Decision: Modified')

    st.write('For ANOVA testing, I will be using a significance level of 0.05.')

    st.subheader('ANOVA results across 1973 to 2023')
    monthly_data = (
        df.groupby(['Year', 'Month'])[renewable_types]
        .sum()
        .reset_index()
    )


    anova_results = {}

    for source in renewable_types:


        groups = [
            group[source].values
            for name, group in monthly_data.groupby('Month')
        ]

        f_stat, p_val = f_oneway(*groups)

        anova_results[source] = {
            'F-statistic': f_stat,
            'p-value': p_val,
            'Significant': p_val < 0.05
        }

    anova_df = pd.DataFrame(anova_results).T

    st.write(anova_df)
    st.write('Looking at our p-values, we can see that only Hydroelectric Power, Wood energy, and Conventional Hydroelectric {ower are statistically significant. While our statistically significant renewable energy types do make sense when looking back at our graphs, there are also notable renewable energy types that are not present that we might expect to be.')
    st.write('Namely: Solar and Wind Energy. These are two renewable energy sources that we would expect to fluctuate seasonally. To answer why these values might not be statistically significant in our ANOVA, we need to discuss their use in the United States.')
    st.write('Both Solar energy and Wind Energy (alongside other forms of renewable energy in the United States) did not see widespread adoption in the United States until around 2010. When averaging with a dataset spanning from 1973 to 2023, we may not be able to see these trends easily.')
    st.write('Because of this, we will be conducting another ANOVA test from 2015 to 2023 to account for shifts in renewable energy interests. It is important to note though that doing this will shrink our sample size.')


    st.subheader('ANOVA results from 2015 to 2023')
    recent_df = df[df['Year'].between(2015, 2023)]


    recent_monthly_data = (
        recent_df.groupby(['Year', 'Month'])[renewable_types]
        .sum()
        .reset_index()
    )

    recent_anova_results = {}

    for source in renewable_types:

        groups = [
            group[source].values
            for name, group in recent_monthly_data.groupby('Month')
        ]

        f_stat, p_val = stats.f_oneway(*groups)


        recent_anova_results[source] = {
            'F-statistic': f_stat,
            'p-value': p_val,
            'Significant': p_val < 0.05
        }


    recent_anova_df = pd.DataFrame(recent_anova_results).T

    st.write(recent_anova_df)
    st.write('With this ANOVA table, we can see that Hydroelectric power, Geothermal Energy, Solar Energy, Fuel Ethanol, Biomass Losses, Conventional Hydroelectric power, and Biodiesel are now statistically significant.')
    st.write('Important Differences:')
    st.write('Solar energy is now statistically significant, meaning there is a seasonal difference. This makes sense considering that solar energy became more popular closer to the 2010s. As the Solar Energy Industries Association points out, solar costs fell to a historic low in the 2010s, making it more accessible for different sectors to begin using it more widely.')
    st.write('Wood energy is no longer statistically significant. This also makes sense considering historical patterns! According to estimates by Our World in Data, wood and other traditional biofuels in 2023 were only 6 percent of global primary energy consumption. When we compare this to the 1800s when these same resources accounted for 98 percent of global primary energy consumption, we can see why this value may have swapped in recent years.')
    st.write('Wind energy is still not statistically significant, although it is very close to becoming statistically significant at a p-value of 0.0521. This could once again be because of later rises in interest in Wind Energy not being able to be seen in this particular dataset because of a rise in interest in both the early and late 2010s, or there could simply not be a seasonal pattern.')

    st.divider()
    st.header('Machine Learning')
    st.write('For my 2 Machine Learning Models I will be using Linear Regression and Random Forest.')

    st.subheader('Linear Regression')

    if "regression" not in st.session_state:
        st.session_state.regression = None

    if st.session_state.regression is None:

        prompt = f"""
        You are an expert data analyst and python coder, with a speciality in statistical analysis and machine learning.

        Using the provided dataset and columns write executable python code to implement Linear Regression. Keep in mind that the research question this project seeks to answer is Do different types of renewable energy have seasonal patterns in their energy consumption? 

        Requirements:
        - Ignore 'Total Renewable Energy'
        - Aggregate monthly values appropriately.
        - Only return back Python code. Do not give unneccessary comments.
        - Do not hallucinate rows or columns that are not present.

        Dataset:
        {summary}

        Renewable energy columns:
        {renewable_types}
        """
        response = llm.invoke(prompt)

        st.session_state.regression = response.content

    with st.expander('A quick note on my Linear Regression Machine Learning Model'):
        with st.chat_message('User'):
            st.write('For my Linear Regression model, I used my gemini LLM to generate runnable code. I reviewed the code and modified it slightly to display a table instead of individual results for easier viewing. I also ended up deciding to not drop year, since trends and shifts in renewable energy consumption are important to acknowledge.')
            st.write('Decision: Modified')


    monthly_encoded = pd.get_dummies(
        monthly_data,
        columns=['Month'],
        drop_first=True
    )


    results = {}


    for energy in renewable_types:

        X = monthly_encoded.drop(columns= renewable_types)

        y = monthly_encoded[energy]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        model = LinearRegression()

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        r2 = r2_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)

        results[energy] = {
            'R2_Score': r2,
            'MSE': mse,
            'Coefficients': dict(zip(X.columns, model.coef_))
        }


    results_df = pd.DataFrame(results).T

    st.subheader('Linear Regression Results')

    st.dataframe(
        results_df[['R2_Score', 'MSE']],
        use_container_width=True
    )

    st.subheader('Linear Regression R2 Score')


    plt.bar(results_df.index,results_df['R2_Score']
    )

    plt.title('Linear Regression Model Performance')
    plt.ylabel('R2 Score')

    plt.xticks(rotation=90)

    st.pyplot(plt.gcf())
    plt.clf()

    st.write('From our model and graph, we can see that Geothermal energy, Fuel Ethanol, Biomass Loss and Co-Products, and Biomass Energy are all above 0.8 or close (80%), meaning that a majority of our test value variance could be explained by the prediction baseline.')
    st.write('Solar Energy, Wind Energy, Waste Energy, Conventional Hydroelectric Power, and Biodiesel are all above 0.5 or close (50%), meaning that around half of our model was able to successfully fit the data. This makes sense considering heavy shifts over time in renewable energy trends, especially with Wind and Solar Energy.')
    st.write('Hydroelectric Power, Renewable Diesel Fuel, and Other Biofuels are all under 0.3 or close (30%), meaning that our model was not able to successfully fit a majority of the data.')
    st.write('Wood Energy was a negative value, meaning it performed worse than expected under our baseline model.')

    st.subheader('Mean Squared Error')


    plt.bar(results_df.index, results_df['MSE'])

    plt.title('Linear Regression Prediction Error')
    plt.ylabel('Mean Squared Error')

    plt.xticks(rotation=90)

    st.pyplot(plt.gcf())
    plt.clf()

    st.write('From our model and graph, we can see that there is a large variation in MSE, ranging from 0 to 800. This makes sense, especially when considering the largest value, Biomass energy. Biomass energy includes wood and biofuel, among other things, so we can expect to see a larger value here.')
    st.write('Considering our dataset, we should be cautious when observing our MSE values because of the above stated reason. There may be different levels of consumption.')



    st.subheader('Random Forest')

    if "forest" not in st.session_state:
        st.session_state.forest = None

    if st.session_state.forest is None:

        prompt = f"""
        You are an expert data analyst and python coder, with a speciality in statistical analysis and machine learning.

        Using the provided dataset and columns write executable python code to implement a Random Forest machine learning model. Keep in mind that the research question this project seeks to answer is Do different types of renewable energy have seasonal patterns in their energy consumption? 

        Requirements:
        - Ignore 'Total Renewable Energy'
        - Aggregate monthly values appropriately.
        - Only return back Python code. Do not give unneccessary comments.
        - Do not hallucinate rows or columns that are not present.

        Dataset:
        {summary}

        Renewable energy columns:
        {renewable_types}
        """
        response = llm.invoke(prompt)

        st.session_state.forest = response.content


    with st.expander('A quick note on my Random Forest Machine Learning Model'):
        with st.chat_message('User'):
            st.write('Similar to my Linear Regression model, I used my gemini LLM to generate runnable code. I reviewed the code and changed n_estimators from 100 to 300, in order to improve accuracy.')
            st.write('Decision: Modified')

    def get_season(month):

        if month in [12, 1, 2]:
            return 'Winter'

        elif month in [3, 4, 5]:
            return 'Spring'

        elif month in [6, 7, 8]:
            return 'Summer'

        else:
            return 'Fall'


    monthly_data['Season'] = monthly_data['Month'].apply(get_season)


    X = monthly_data[renewable_types]
    y = monthly_data['Season']


    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )


    rf_model = RandomForestClassifier(
        n_estimators=300,
        random_state=42
    )

    rf_model.fit(X_train, y_train)


    y_pred = rf_model.predict(X_test)

    st.write((classification_report(y_test, y_pred)))

    st.write('This Random Forest model helps us to understand whether or not we can successfully predict renewable energy consumption data based on the season. In the context of our research question, using Random Forest in this way helps us to understand whether or not the provided data values in our dataset from the U.S. Energy Information Administration (EIA) would allow our Machine Learning model to accurately predict what energy consumption values fall under which months.')
    st.write('You may consider it like this: If our model observes that higher Solar Energy consumption can be found in the Summer months, it will then predict in our model that these higher values are directly associated with Summer.')

    st.write('From our Random Forest model, it performed with an accuracy of 67%. This means that it was able to successfully predict the energy consumption value 67 out of 100 times based on season.')
    st.write('Fall had the highest precision at 87%, while Spring had the lowest precision value of 53%, showing that our model was better at predicting Fall trends than Spring trends.')
    st.write('Winter had the highest recall at 77%, meaning it was able to identify 77 percent of its observations correctly. Spring and Summer both had the lowest recall at 57%.')
    st.write('**Conclusion:** Our Random Forest model showed an accuracy of 67%. This means that our model was able to classify 67 percent of energy consumption data points based on their season. This suggests that our model can contain information about identifying renewable energy consumption values through seasons, although it is important to ackowledge that this is not the only possiblity.')

    st.header('Conclusion')
    st.write('This report sought to answer the research question: Do different types of renewable energy have seasonal patterns in their energy consumption?')
    st.write('From our Data Analysis, Hypothesis Testing, and Machine Learning Models, **Yes**. Different types of renewable energy have seasonal patterns in their energy consumption, although this does not mean that *every* individual renewable energy source in our dataset may have a seasonal pattern.')
    st.write('**Hypothesis Testing:** Our ANOVA results showed that from 1973 to 2023 Hydroelectric Power, Wood Energy, and Conventional Hydroelectric Power were all statistically significant, meaning energy consumption was not consistent across all 12 months. This implies that energy consumption fluctuated between different seasons. This makes sense when considering Hydroelectric Power may vary in warmer months when drought conditions and heat waves are more likely to occur. Similarly, Wood Energy may have shifts as weather patterns change and heating is less important. When looking at our ANOVA test from 2015 to 2023, Hydroelectric power, Geothermal Energy, Solar Energy, Fuel Ethanol, Biomass Losses, Conventional Hydroelectric power, and Biodiesel were all statistically significant. This extra ANOVA calculation helped factor in trends towards certain renewable energy sources, but also shrunk our dataset by removing a significant number of years.')
    st.write('**Machine Learning:** I used Linear Regression and Random Forest for my Machine Learning Models based on the research question and dataset.')
    st.write('Linear Regression: Our Linear Regression model showed different levels of performance for predictions based on the renewable energy type. Energy types such as Geothermal energy, Fuel Ethanol, Biomass Loss and Co-Products, and Biomass Energy all had relatively high R2 values, while Hydroelectric Power, Renewable Diesel Fuel, Other Biofuels, and Wood Energy all had relatively low or negative R2 values.')
    st.write('Random Forest: The tested Random Forest model at 300 n_estimators and a random_state of 42 ended up having an accuracy of 67%. This means that, based on our data, our model could categorize 67 percent of renewable energy consumption values into their season (Summer, Spring, Fall, or Winter). This suggests that our model was able to predict renewable energy consumption values based on seasonal trends, which supports our earlier finding that there *are* seasonal patterns in renewable energy consumption.')