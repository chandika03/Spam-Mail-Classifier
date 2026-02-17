from typing import Annotated
from fastapi import FastAPI
from pydantic import BaseModel, Field
import pickle

with open('model2.pkl','rb') as f:
    model = pickle.load(f)

app = FastAPI()

class UserInput(BaseModel):
    message: Annotated[str, Field(..., description="Enter the mail content")]

@app.get('/')
def hello():
    return {'message': "Welcome to Email Spam Detection API"}

@app.post('/detect')
def spam_detect(data: UserInput):
    prediction = model.predict([data.message])[0]
    probability = model.predict_proba([data.message])[0]

    spam_prob = probability[1]
    ham_prob = probability[0]

    result = "SPAM" if prediction == 1 else "NOT SPAM"

    return {
        "prediction":result,
        "spam confidence": round(float(spam_prob),3),
        "ham confidence": round(float(ham_prob),3)
    }
