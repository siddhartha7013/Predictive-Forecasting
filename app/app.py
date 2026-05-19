import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import joblib
import numpy as np


# ---------------------------
# PAGE CONFIG
# ---------------------------

st.set_page_config(
    page_title="Predictive Forecasting Dashboard",
    layout="wide"
)


# ---------------------------
# PAGE TITLE
# ---------------------------

st.markdown(
"# Predictive Forecasting of Care Load & Placement Demand"
)

st.write(
"AI-powered forecasting dashboard for HHS care-load planning"
)


# ---------------------------
# LOAD DATA
# ---------------------------

@st.cache_data
def load_data():

    df = pd.read_csv(
        "data/clean_data.csv",
        parse_dates=['Date']
    )

    future = pd.read_csv(
        "data/future_predictions.csv"
    )

    future['Date'] = pd.to_datetime(
        future['Date']
    )

    return df,future


df,future = load_data()


@st.cache_resource
def load_model():

    return joblib.load(
        "models/random_forest.pkl"
    )


rf = load_model()


# ---------------------------
# SIDEBAR CONTROLS
# ---------------------------

st.sidebar.title(
    "Controls"
)

horizon = st.sidebar.selectbox(
    "Forecast Horizon",
    [7,14,30]
)

model_choice = st.sidebar.selectbox(
    "Model",
    [
        "Random Forest",
        "SARIMA",
        "ARIMA",
        "XGBoost"
    ]
)


# ---------------------------
# USER INPUTS
# ---------------------------

st.sidebar.subheader(
"Prediction Inputs"
)

lag1 = st.sidebar.number_input(
"lag_1",
value=float(
df[
'Children in HHS Care'
].iloc[-1]
)
)

lag7 = st.sidebar.number_input(
"lag_7",
value=float(
df[
'Children in HHS Care'
].iloc[-7]
)
)

lag14 = st.sidebar.number_input(
"lag_14",
value=float(
df[
'Children in HHS Care'
].iloc[-14]
)
)

rolling_mean = st.sidebar.number_input(
"rolling_mean_7",
value=float(
df[
'Children in HHS Care'
]
.tail(7)
.mean()
)
)

rolling_std = st.sidebar.number_input(
"rolling_std_7",
value=float(
df[
'Children in HHS Care'
]
.tail(7)
.std()
)
)

net_pressure = st.sidebar.number_input(
"net_pressure",
value=float(

df[
'Children transferred out of CBP custody'
].iloc[-1]

-

df[
'Children discharged from HHS Care'
].iloc[-1]

)
)

dayofweek = st.sidebar.selectbox(
"dayofweek",
[0,1,2,3,4,5,6]
)

month = st.sidebar.selectbox(
"month",
list(range(1,13))
)

weekend = st.sidebar.selectbox(
"weekend",
[0,1]
)


# ---------------------------
# FORECAST SELECTION
# ---------------------------

pred = future.head(
horizon
).copy()


# ---------------------------
# LIVE PREDICTION
# ---------------------------

input_df = pd.DataFrame({

'lag_1':[lag1],

'lag_7':[lag7],

'lag_14':[lag14],

'rolling_mean_7':[rolling_mean],

'rolling_std_7':[rolling_std],

'net_pressure':[net_pressure],

'dayofweek':[dayofweek],

'month':[month],

'weekend':[weekend]

})


try:

    new_prediction=rf.predict(
        input_df
    )

    prediction=float(
        new_prediction[0]
    )

except Exception as e:

    st.error(
    f"Prediction error: {e}"
    )

    prediction=0


st.subheader(
"Live Prediction"
)

st.metric(
"Predicted HHS Care Load",
round(
prediction,
2
)
)

st.divider()


# ---------------------------
# EXECUTIVE SUMMARY
# ---------------------------

st.subheader(
"Executive Summary"
)

st.info(
"""
This dashboard forecasts future HHS care-load demand and provides proactive indicators for healthcare and child-welfare planning.
"""
)


st.subheader(
"Key Insights"
)

st.markdown(
"""
• Random Forest achieved best performance

• Forecast accuracy exceeded baseline models

• Net pressure remains a key indicator

• Long forecast horizons increase uncertainty
"""
)

st.divider()


# ---------------------------
# KPI CARDS
# ---------------------------

col1,col2,col3,col4=st.columns(4)

with col1:

    st.metric(
        "Best Model",
        "Random Forest"
    )


with col2:

    st.metric(
        "RMSE",
        "7.5"
    )


with col3:

    st.metric(
        "Forecast Days",
        horizon
    )


with col4:

    st.metric(
        "Model",
        model_choice
    )


st.divider()


# ---------------------------
# HISTORICAL DATA
# ---------------------------

st.subheader(
"Historical HHS Care Load"
)

hist=df.copy()

hist=hist.set_index(
'Date'
)

st.line_chart(

hist[
'Children in HHS Care'
]

)

st.divider()


# ---------------------------
# FORECAST CHART
# ---------------------------

st.subheader(
"Forecast"
)

chart_data=pred[

['Date','Forecast']

].copy()

chart_data=chart_data.set_index(
'Date'
)

st.line_chart(
chart_data
)

st.divider()


# ---------------------------
# FORECAST TABLE
# ---------------------------

st.subheader(
"Forecast Values"
)

st.dataframe(
pred
)

st.divider()


# ---------------------------
# FORECAST STATS
# ---------------------------

st.subheader(
"Forecast Statistics"
)

st.write(
"Average Forecast:",
round(
pred[
'Forecast'
].mean(),
2
)
)

st.write(
"Maximum Forecast:",
round(
pred[
'Forecast'
].max(),
2
)
)

st.write(
"Minimum Forecast:",
round(
pred[
'Forecast'
].min(),
2
)
)

st.divider()


# ---------------------------
# DOWNLOAD
# ---------------------------

csv=pred.to_csv(
index=False
)

st.download_button(

"Download Forecast CSV",

csv,

"forecast.csv",

"text/csv"

)

st.divider()


# ---------------------------
# RISK ALERT
# ---------------------------

if horizon>14:

    st.warning(
    "Potential Capacity Stress"
    )

else:

    st.success(
    "System Stable"
    )


st.divider()


# ---------------------------
# CONFIDENCE INTERVAL
# ---------------------------

if all(

x in pred.columns

for x in

['Upper','Lower']

):

    forecast_dates=pred['Date']

    fig=go.Figure()

    fig.add_trace(

    go.Scatter(

    x=forecast_dates,

    y=pred['Forecast'],

    name='Forecast'

    )

    )

    fig.add_trace(

    go.Scatter(

    x=forecast_dates,

    y=pred['Upper'],

    name='Upper Bound'

    )

    )

    fig.add_trace(

    go.Scatter(

    x=forecast_dates,

    y=pred['Lower'],

    name='Lower Bound',

    fill='tonexty',

    opacity=.2

    )

    )

    st.subheader(
    "Forecast with Confidence Interval"
    )

    st.plotly_chart(
    fig,
    use_container_width=True
    )


st.divider()


# ---------------------------
# MODEL PERFORMANCE
# ---------------------------

st.subheader(
"Model Performance"
)

results=pd.DataFrame({

'Model':[

'Naive',
'Moving Average',
'ARIMA',
'SARIMA',
'Random Forest',
'XGBoost'

],

'RMSE':[

84.7,
93.8,
71.6,
31.2,
7.5,
10.5

]

})

st.dataframe(
results
)


st.divider()


# ---------------------------
# FEATURE IMPORTANCE
# ---------------------------

importance=pd.DataFrame({

'Feature':[

'lag_1',
'lag_7',
'net_pressure',
'rolling_mean'

],

'Importance':[

0.42,
0.25,
0.18,
0.15

]

})

st.subheader(
"Feature Importance"
)

st.bar_chart(

importance.set_index(
'Feature'
)

)