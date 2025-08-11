# Prediction-of-Gold-Prices

!pip install pandas numpy matplotlib requests


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import requests
from datetime import datetime


TIINGO_API_TOKEN = "237ce474323c862525a2a74c55af9c6fcd0e9f70"


def fetch_tiingo_gold_data(token, ticker='gld', start_date='2020-01-01', end_date=None):
    if end_date is None:
        end_date = datetime.today().strftime('%Y-%m-%d')

    url = (
        f"https://api.tiingo.com/tiingo/daily/{ticker}/prices"
        f"?startDate={start_date}&endDate={end_date}&token={token}"
    )

    response = requests.get(url)
    if response.status_code != 200:
        raise Exception(f"Failed to fetch historical data: {response.status_code}")

    df = pd.DataFrame(response.json())
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)
    df.sort_index(inplace=True)
    df['close'] = df['adjClose']
    return df


def fetch_latest_price(token, ticker='gld'):
    url = f"https://api.tiingo.com/iex/{ticker}?token={token}"
    response = requests.get(url)
    if response.status_code != 200:
        raise Exception(f"Failed to fetch latest price: {response.status_code}")
    latest_data = response.json()[0]
    return latest_data['last'], latest_data['timestamp']


def add_features(df):
    df['S_3'] = df['close'].rolling(window=3).mean()
    df['S_9'] = df['close'].rolling(window=9).mean()
    df['next_day_price'] = df['close'].shift(-1)
    df.dropna(subset=['S_3', 'S_9', 'next_day_price'], inplace=True)
    return df

def generate_predictions(df):
    df['predicted_gold_price'] = df[['S_3', 'S_9']].mean(axis=1)
    return df

def generate_signals(df):
    df['signal'] = np.where(
        df['predicted_gold_price'].shift(1) < df['predicted_gold_price'],
        'Buy',
        'No Position'
    )

    if len(df) >= 2:
        last_signal = 'Buy' if df['predicted_gold_price'].iloc[-2] < df['predicted_gold_price'].iloc[-1] else 'No Position'
        df.iloc[-1, df.columns.get_loc('signal')] = last_signal
    return df

def plot_signals(df):
    buy_signals = df[df['signal'] == 'Buy']

    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df['predicted_gold_price'], label='Predicted Price')
    plt.scatter(buy_signals.index, buy_signals['predicted_gold_price'], label='Buy Signal', marker='^', color='green')
    plt.title('Predicted GLD Price & Buy Signals')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

df = fetch_tiingo_gold_data(TIINGO_API_TOKEN)


latest_price, timestamp = fetch_latest_price(TIINGO_API_TOKEN)
latest_date = pd.to_datetime(timestamp)

latest_row = pd.DataFrame({'close': [latest_price]}, index=[latest_date])
df = pd.concat([df, latest_row])
df = df[~df.index.duplicated(keep='last')]  # remove duplicates if any

df = add_features(df)
df = generate_predictions(df)
df = generate_signals(df)


plot_signals(df)

print("\n📈 Trading signals for the last 10 days including today:")
print(df[['signal']].tail(10))

df.to_csv("gold_predictions_with_signals.csv")
print("✅ Done. CSV saved.")

