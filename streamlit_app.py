import streamlit as st
import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM

from sklearn.preprocessing import MinMaxScaler


# Title

st.title("AI Future Stock Price Prediction System")


# User Input

st.subheader("Enter Previous 60 Days Stock Prices")

prices_input = st.text_area(
    "Enter 60 stock prices separated by commas",
    height=200
)


# Predict Button

if st.button("Predict Next Day Price"):


    try:

        # Convert Input into List

        prices = list(
            map(
                float,
                prices_input.split(",")
            )
        )


        # Check Length

        if len(prices) != 60:

            st.error("Please enter exactly 60 stock prices")


        else:

            # Convert to NumPy Array

            data = np.array(prices).reshape(-1,1)


            # Scale Data

            scaler = MinMaxScaler(feature_range=(0,1))

            scaled_data = scaler.fit_transform(data)


            # Create Training Data

            x_train = []
            y_train = []

            for i in range(1, len(scaled_data)):

                x_train.append(scaled_data[i-1:i, 0])

                y_train.append(scaled_data[i, 0])


            x_train = np.array(x_train)
            y_train = np.array(y_train)


            # Reshape for LSTM

            x_train = np.reshape(
                x_train,
                (x_train.shape[0], x_train.shape[1], 1)
            )


            # Build LSTM Model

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


            # Compile

            model.compile(
                optimizer='adam',
                loss='mean_squared_error'
            )


            # Train

            model.fit(
                x_train,
                y_train,
                batch_size=1,
                epochs=10,
                verbose=0
            )


            # Take Last Input

            last_value = scaled_data[-1]


            # Reshape

            X_test = np.array([[last_value]])

            X_test = np.reshape(
                X_test,
                (X_test.shape[0], X_test.shape[1], 1)
            )


            # Predict Next Day

            prediction = model.predict(X_test)

            prediction = scaler.inverse_transform(prediction)

            predicted_price = prediction[0][0]


            # Show Result

            st.subheader("Prediction Result")

            st.success(
                f"Predicted Next Day Stock Price: {predicted_price:.2f}"
            )


            # Buy/Sell Signal

            current_price = prices[-1]


            if predicted_price > current_price:

                st.success("BUY SIGNAL")


            else:

                st.error("SELL SIGNAL")


            # Show Graph

            st.line_chart(prices + [predicted_price])


    except:

        st.error("Invalid Input Format")