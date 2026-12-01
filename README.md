# CSC405-Final-Project-Report
This is my final project report for CSC 405 (Data Science).


Project title: Exploring Seasonal Patterns in Renewable Energy Consumption.


Dataset source (URL): https://www.kaggle.com/datasets/alistairking/renewable-energy-consumption-in-the-u-s 


Project objective: The objective of this Data Science project was to examine how the four seasons, Spring, Summer, Fall, and Winter, impact the consumption of renewable energy in the United States. More specifically, this project examines energy consumption across a range of renewable energy sources, including solar, wind, hydroelectric, and geothermal, from 1973 to 2023, noting not only the seasonal trends, but also *why* these trends might have occurred in the context of renewable energy interests in the United States.

**Project scaffolding:**
 ```
Figures/                                          # Generated figures that were used throughout the report
      Linear_Regression_MSE.png
      Linear_Regression_R2.png
      MeanEnergy_Biomass Losses.png
      MeanEnergy_BiomassEnergy.png
      MeanEnergy_ConventionalHydro.png
      MeanEnergy_Diesel.png
      MeanEnergy_FuelEthanol.png
      MeanEnergy_Geothermal.png
      MeanEnergy_Hydroelectric.png
      MeanEnergy_OtherBiofuels.png
      MeanEnergy_RenewableDiesel.png
      MeanEnergy_Solar.png
      MeanEnergy_Waste.png
      MeanEnergy_Wind.png
      MeanEnergy_Wood.png
      Zero_Numbers_By_Category.png

Source Code/Report.py                              # Source code for the report.

Streamlit Report/Streamlit_Report.pdf              # The exported PDF for the streamlit project, titled Streamlit_Report.pdf
    
U.S. Renewable Energy Consumption/dataset.csv      # The Dataset for this project, in csv format.

README.md                                          # The page you are currently viewing. Contains project information and instructions for how to run this report yourself.
        
  ```

**How to run this project:**

Prerequisites: This project runs through Streamlit and Python. Before doing anything, you will need to download both of these.

Streamlit can be installed here: https://docs.streamlit.io/get-started/installation
- There are instructions for whether you would prefer to use the command line or a graphical interface like Anaconda. For reference, this project was developed using Streamlit through Anaconda.

Python can be installed here: https://www.python.org/downloads/

This is an AI-Assisted Data Science Project using Langchain.

Langchain can be installed here:  https://docs.langchain.com/oss/python/langchain/install

Note that when configuring Langchain, this project uses Google Gemini. While you are free to switch out the model being used, I recommend for consistency sticking with the same one used in this report. You will need to obtain an API key for this project. If you are using Gemini, this can be done by going to https://aistudio.google.com/, navigating to Dashboard, and clicking into API Keys.

(Where xxx should be replaced with your unique API Key)

Windows:
 ```
pip install langchain-google-genai
setx GOOGLE_API_KEY “xxx"
  ```
Mac:
 ```
pip install langchain-google-genai
export GEMINI_API_KEY="xxx"
  ```
For Windows, after running this command, I would recommend restarting your terminal.


This project uses the pandas, matplotlib, seaborn, scipy, numpy, and sklearn libraries. To get these dependencies, open your terminal/command prompt and run:
 ```
pip install pandas matplotlib seaborn scipy numpy scikit-learn
  ```

The accompanying dataset for this project, dataset.csv, is located in the U.S. Renewable Energy Consumption Folder of this repository. Make sure that you have it downloaded so that you can select it to upload when running the project.

Once all dependencies and libraries are installed, you can begin working on running the project. 

To begin, clone this repository:
 ```
git clone https://github.com/katienovi/CSC405-Final-Project-Report.git
cd CSC405-Final-Project-Report
  ```

From your terminal, navigate to the folder for the source code of this project. Within this repository, it can be found under the Source Code folder. Make sure that you know where you saved this project when cloning the repository so that you can cd into the correct place. If you are not in the correct folder the next step will not work.

You can then connect the source code for the report, Report.py, to your Streamlit application by running:
 ```
python -m streamlit run Report.py
  ```
The project should open at http://localhost:8501/ if everything was successfully configured.



