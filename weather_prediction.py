import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import requests
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import warnings
warnings.filterwarnings('ignore')

class RealWeatherPredictor:
    def __init__(self):
        self.model = None
        self.scaler = MinMaxScaler()
        self.lookback = 7
        # Replace with your actual API key
        self.api_key = "f758aa9a389699927cb92f740d49972d"  # ENTER YOUR REAL API KEY
        self.city = "Tehran"
        self.lat = 35.6892
        self.lon = 51.3890
        
    def fetch_real_weather_data(self, days=30):
        """
        Fetch real weather data from OpenWeatherMap API
        """
        print("📡 Fetching real weather data from OpenWeatherMap...")
        
        # Check if API key is valid
        if not self.api_key or self.api_key == "your_actual_api_key_here":
            raise Exception("Invalid API key. Please replace with your actual OpenWeatherMap API key.")
        
        data = []
        successful_days = 0
        
        for i in range(days, 0, -1):
            target_date = datetime.now() - timedelta(days=i)
            timestamp = int(target_date.timestamp())
            
            url = f"https://api.openweathermap.org/data/2.5/onecall/timemachine?lat={self.lat}&lon={self.lon}&dt={timestamp}&appid={self.api_key}&units=metric"
            
            try:
                response = requests.get(url, timeout=15)
                
                # Check for API key errors
                if response.status_code == 401:
                    raise Exception("Invalid API key. Please check your OpenWeatherMap API key.")
                elif response.status_code == 429:
                    raise Exception("API rate limit exceeded. Try again later.")
                
                response.raise_for_status()
                weather_data = response.json()
                
                if 'current' in weather_data:
                    current = weather_data['current']
                    
                    record = {
                        'date': target_date,
                        'temperature': current['temp'],
                        'feels_like': current['feels_like'],
                        'humidity': current['humidity'],
                        'pressure': current['pressure'],
                        'wind_speed': current['wind_speed'],
                        'wind_deg': current['wind_deg'],
                        'clouds': current['clouds']
                    }
                    data.append(record)
                    successful_days += 1
                    
                    if successful_days % 10 == 0:
                        print(f"✅ {successful_days} days of data fetched...")
                
            except requests.exceptions.RequestException as e:
                print(f"⚠️  Could not fetch data for {target_date.strftime('%Y-%m-%d')}: {str(e)[:100]}...")
                continue
            except KeyError as e:
                print(f"⚠️  Data format error for {target_date.strftime('%Y-%m-%d')}")
                continue
        
        if not data:
            raise Exception("No data received. Please check: 1) API key, 2) Coordinates, 3) Internet connection")
        
        print(f"✅ Successfully fetched {len(data)} days of weather data")
        return pd.DataFrame(data)
    
    def create_synthetic_data(self, days=60):
        """
        Create synthetic data for testing if API fails
        """
        print("⚠️  Using synthetic data for demonstration...")
        
        dates = [datetime.now() - timedelta(days=i) for i in range(days, 0, -1)]
        
        # Create realistic synthetic data
        np.random.seed(42)
        base_temp = 25
        temp_variation = 10 * np.sin(np.linspace(0, 4*np.pi, days))
        temperatures = base_temp + temp_variation + np.random.normal(0, 2, days)
        
        data = {
            'date': dates,
            'temperature': temperatures,
            'feels_like': temperatures + np.random.normal(0, 1, days),
            'humidity': 60 + 20 * np.sin(np.linspace(0, 2*np.pi, days)) + np.random.normal(0, 5, days),
            'pressure': 1013 + 10 * np.cos(np.linspace(0, 2*np.pi, days)) + np.random.normal(0, 3, days),
            'wind_speed': 5 + 3 * np.sin(np.linspace(0, np.pi, days)) + np.random.normal(0, 1, days),
            'wind_deg': np.random.uniform(0, 360, days),
            'clouds': np.random.uniform(0, 100, days)
        }
        
        return pd.DataFrame(data)
    
    def preprocess_data(self, df):
        """
        Preprocess the data
        """
        print("🔧 Preprocessing data...")
        
        # Select numerical features
        numeric_features = [
            'temperature', 'feels_like', 'humidity', 'pressure',
            'wind_speed', 'wind_deg', 'clouds'
        ]
        
        # Remove NaN values
        df_clean = df[numeric_features].dropna()
        
        return df_clean, numeric_features
    
    def create_sequences(self, data, features):
        """
        Create time sequences for LSTM
        """
        data_scaled = self.scaler.fit_transform(data[features])
        
        X, y = [], []
        for i in range(self.lookback, len(data_scaled)):
            X.append(data_scaled[i-self.lookback:i])
            y.append(data_scaled[i, 0])  # Predict temperature
        
        return np.array(X), np.array(y)
    
    def build_lstm_model(self, input_shape):
        """
        Build LSTM model
        """
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(25, return_sequences=False),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1)
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def train_model(self, X_train, y_train, epochs=50, batch_size=16):
        """
        Train the model
        """
        print("🎯 Training model...")
        
        self.model = self.build_lstm_model((X_train.shape[1], X_train.shape[2]))
        
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            verbose=1,
            shuffle=False
        )
        
        return history
    
    def predict_weather(self, historical_data, features):
        """
        Predict tomorrow's weather
        """
        print("🔮 Predicting tomorrow's weather...")
        
        recent_data = historical_data[features].tail(self.lookback).values
        recent_data_scaled = self.scaler.transform(recent_data)
        
        prediction_scaled = self.model.predict(
            recent_data_scaled.reshape(1, self.lookback, len(features)),
            verbose=0
        )
        
        # Convert back to original scale
        dummy = np.zeros((1, len(features)))
        dummy[0, 0] = prediction_scaled[0, 0]
        prediction_real = self.scaler.inverse_transform(dummy)
        
        return prediction_real[0, 0]

def main():
    predictor = RealWeatherPredictor()
    
    try:
        # Try to fetch real data first
        weather_data = predictor.fetch_real_weather_data(days=30)
        data_source = "Real API Data"
        
    except Exception as e:
        print(f"❌ API Error: {e}")
        print("🔄 Falling back to synthetic data for demonstration...")
        weather_data = predictor.create_synthetic_data(days=60)
        data_source = "Synthetic Data (Demo)"
    
    try:
        # Preprocess data
        processed_data, features = predictor.preprocess_data(weather_data)
        print(f"📊 Features used: {features}")
        
        # Create sequences
        X, y = predictor.create_sequences(processed_data, features)
        print(f"🔄 Created {len(X)} time sequences")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )
        
        # Train model
        history = predictor.train_model(X_train, y_train, epochs=50)
        
        # Predict tomorrow
        tomorrow_temp = predictor.predict_weather(processed_data, features)
        
        # Display results
        print(f"\n{'='*50}")
        print(f"🌤️  WEATHER PREDICTION RESULTS")
        print(f"{'='*50}")
        print(f"Data Source: {data_source}")
        print(f"Location: {predictor.city} ({predictor.lat}, {predictor.lon})")
        print(f"🌡️  Tomorrow's Predicted Temperature: {tomorrow_temp:.1f}°C")
        print(f"{'='*50}")
        
        if data_source == "Synthetic Data (Demo)":
            print("\n💡 Note: Using synthetic data. For real predictions:")
            print("1. Get API key from openweathermap.org")
            print("2. Replace 'your_actual_api_key_here' with your real API key")
            print("3. Ensure coordinates are correct for your city")
        
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        print("Please check your code and dependencies.")

if __name__ == "__main__":
    main()