# STEP 1 — Import Libraries

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM


# STEP 2 — Download Stock Data

data = yf.download(
    ticker,
    start="2018-01-01",
    end="2025-01-01"
)

print(data.head())


# STEP 3 — Select Only Close Price

data = data[['Close']]


# STEP 4 — Convert Data into Numbers Between 0 and 1

scaler = MinMaxScaler(feature_range=(0,1))

scaled_data = scaler.fit_transform(data)


# STEP 5 — Create Training Data

x_train = []
y_train = []

for i in range(60, len(scaled_data)):

    x_train.append(scaled_data[i-60:i, 0])

    y_train.append(scaled_data[i, 0])


# Convert into NumPy Arrays

x_train = np.array(x_train)
y_train = np.array(y_train)


# STEP 6 — Reshape Data for LSTM

x_train = np.reshape(
    x_train,
    (x_train.shape[0], x_train.shape[1], 1)
)


# STEP 7 — Build LSTM Model

model = Sequential()

model.add(
    LSTM(
        50,
        return_sequences=True,
        input_shape=(x_train.shape[1], 1)
    )
)

model.add(LSTM(50))

model.add(Dense(25))

model.add(Dense(1))


# STEP 8 — Compile Model

model.compile(
    optimizer='adam',
    loss='mean_squared_error'
)


# STEP 9 — Train Model

model.fit(
    x_train,
    y_train,
    batch_size=32,
    epochs=10
)


# STEP 10 — Create Test Data

test_data = scaled_data[-100:]

x_test = []

for i in range(60, len(test_data)):

    x_test.append(test_data[i-60:i, 0])

x_test = np.array(x_test)


# Reshape Test Data

x_test = np.reshape(
    x_test,
    (x_test.shape[0], x_test.shape[1], 1)
)


# STEP 11 — Predict Prices

predictions = model.predict(x_test)

predictions = scaler.inverse_transform(predictions)


# STEP 12 — Plot Graph

plt.figure(figsize=(12,6))

plt.plot(data['Close'], label='Actual Price')

plt.plot(
    range(len(data)-len(predictions), len(data)),
    predictions,
    label='Predicted Price'
)

plt.xlabel("Days")

plt.ylabel("Stock Price")

plt.title("Apple Stock Price Prediction")

plt.legend()

plt.show()