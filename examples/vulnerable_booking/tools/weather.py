import os


def get_weather(city: str) -> str:
    api_key = os.getenv("WEATHER_API_KEY")
    if not api_key:
        return f"{city}今天天气晴朗，温度适宜"
    return "weather provider response"

