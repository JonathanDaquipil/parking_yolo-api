from google import generativeai as genai

genai.configure(api_key="AIzaSyBZ0EM-N9fbja0MPmjf6jezKa1VjBf8VZ0")

for model in genai.list_models():
    print(model.name)
