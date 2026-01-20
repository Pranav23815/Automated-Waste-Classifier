# check_models.py
import google.generativeai as genai

# --- PASTE YOUR NEW, UNUSED API KEY HERE ---
api_key = "AIzaSyDVmA50hEwwTM-ZkbjQ-EUDs15-70SXztM" 

try:
    genai.configure(api_key=api_key)

    print("Successfully connected to Google AI. Available models:")
    print("----------------------------------------------------")
    for m in genai.list_models():
        # Check if the model supports the 'generateContent' method
        if 'generateContent' in m.supported_generation_methods:
            print(f"- {m.name}")
    print("----------------------------------------------------")
    print("\nFind a model name above (like 'models/gemini-pro') and use it in your app.py file.")

except Exception as e:
    print(f"\nAn error occurred: {e}")