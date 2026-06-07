import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv('data/train.csv')

# Convert Date column
df['Date'] = pd.to_datetime(df['Date'])

# Group by date
sales_data = df.groupby('Date')['Weekly_Sales'].sum().reset_index()

# Rename columns for Prophet
sales_data.columns = ['ds', 'y']

# Train model
model = Prophet()
model.fit(sales_data)

# Future prediction
future = model.make_future_dataframe(periods=30)

forecast = model.predict(future)

# Plot forecast
model.plot(forecast)

plt.title("Sales Forecast")

plt.show()

print("Forecasting completed successfully!")