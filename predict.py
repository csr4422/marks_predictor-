import joblib 
import pandas as pd

model = joblib.load('model.pkl')

new_data = pd.DataFrame({'hours': [9]})  # Example input data

result= model.predict(new_data)
print(f"Predicted marks:", result[0])
