import streamlit as st
import pandas as pd
import pickle
from datetime import datetime, timedelta
import pytz
import import_ipynb
from weather_prediction import get_current_weather, read_historical_data, prepare_data, train_rain_model, prepare_regression_data, train_regression_model, predict_future

st.set_page_config(page_title="🌦 Weather Prediction App", layout="wide")

st.title("🌦 Weather Forecast & Prediction")
st.write("Enter a city name to see current weather and AI-based predictions.")

# User input
city = st.text_input("Enter City Name", "Delhi")

if st.button("Get Weather"):
    with st.spinner("Fetching weather data..."):
        current_weather = get_current_weather(city)

    if current_weather is None:
        st.error(f"City '{city}' not found. Try another one.")
    else:
        # Display current weather
        st.subheader(f"Current Weather in {current_weather['city']}, {current_weather['country']}")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Temperature", f"{current_weather['current_temp']} °C")
            st.metric("Feels Like", f"{current_weather['feels_like']} °C")
        with col2:
            st.metric("Min Temp", f"{current_weather['temp_min']} °C")
            st.metric("Max Temp", f"{current_weather['temp_max']} °C")
        with col3:
            st.metric("Humidity", f"{current_weather['humidity']} %")
            st.metric("Pressure", f"{current_weather['pressure']} hPa")

        st.info(f"🌤 {current_weather['description'].title()}")

        # Load & prepare data
        historical_data = read_historical_data(r"D:\COLLEGE WORK\weather.csv")
        x, y, le_wind, le_rain = prepare_data(historical_data)
        rain_model = train_rain_model(x, y)

        # Encode wind direction
        wind_deg = current_weather['wind_gust_dir'] % 360
        compass_points = [
            ("N", 0, 11.25), ("NNE", 11.25, 33.75), ("NE", 33.75, 56.25),
            ("ENE", 56.25, 78.75), ("E", 78.75, 101.25), ("ESE", 101.25, 123.75),
            ("SE", 123.75, 146.25), ("SSE", 146.25, 168.75), ("S", 168.75, 191.25),
            ("SSW", 191.25, 213.75), ("SW", 213.75, 236.25), ("WSW", 236.25, 258.75),
            ("W", 258.75, 281.25), ("WNW", 281.25, 303.75), ("NW", 303.75, 326.25),
            ("NNW", 326.25, 348.75)
        ]
        compass_direction = next((point for point, start, end in compass_points if start <= wind_deg < end), "N")
        compass_direction_encoded = le_wind.transform([compass_direction])[0] if compass_direction in le_wind.classes_ else -1

        current_data = pd.DataFrame([{
            'MinTemp': current_weather['temp_min'],
            'MaxTemp': current_weather['temp_max'],
            'WindGustDir': compass_direction_encoded,
            'WindGustSpeed': current_weather['wind_gust_speed'],
            'Humidity': current_weather['humidity'],
            'Pressure': current_weather['pressure'],
            'Temp': current_weather['current_temp'],
        }])

        rain_prediction = rain_model.predict(current_data)[0]
        st.subheader("🌧 Rain Prediction")
        # st.success("Rain Expected Tomorrow ✅") if rain_prediction else st.info("No Rain Expected ❌")

        # Future predictions
        x_temp, y_temp = prepare_regression_data(historical_data, 'Temp')
        x_hum, y_hum = prepare_regression_data(historical_data, 'Humidity')
        temp_model = train_regression_model(x_temp, y_temp)
        hum_model = train_regression_model(x_hum, y_hum)

        # Save models (optional)
        with open("temp_model.pkl", "wb") as f:
            pickle.dump(temp_model, f)
        with open("hum_model.pkl", "wb") as f:
            pickle.dump(hum_model, f)
        with open("rain_model.pkl", "wb") as f:
            pickle.dump(rain_model, f)

        future_temp = predict_future(temp_model, current_weather['temp_min'])
        future_humidity = predict_future(hum_model, current_weather['humidity'])

        timezone = pytz.timezone("Asia/Calcutta")
        now = datetime.now(timezone)
        next_hour = now + timedelta(hours=1)
        next_hour = next_hour.replace(minute=0, second=0, microsecond=0)
        future_times = [(next_hour + timedelta(hours=i)).strftime("%H:00") for i in range(5)]

        # Display predictions
        st.subheader("📊 Future Predictions (Next 5 Hours)")
        col1, col2 = st.columns(2)

        with col1:
            st.write("🌡 Temperature Forecast")
            temp_df = pd.DataFrame({"Time": future_times, "Temp (°C)": [round(t, 1) for t in future_temp]})
            st.table(temp_df)

        with col2:
            st.write("💧 Humidity Forecast")
            hum_df = pd.DataFrame({"Time": future_times, "Humidity (%)": [round(h, 1) for h in future_humidity]})
            st.table(hum_df)
