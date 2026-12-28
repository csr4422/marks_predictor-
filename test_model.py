import joblib
import pandas as pd

def test_model():
    model = joblib.load('model.pkl')
    input_data = pd.DataFrame({'hours': [5]}) 
    predict= model.predict(input_data)

    assert  predict[0]>0

    assert len(predict) == 1
