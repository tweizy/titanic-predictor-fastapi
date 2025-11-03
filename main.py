import pickle
import pandas as pd  # Import pandas
from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse

# Initialize the FastAPI app
app = FastAPI()

# Setup the template directory
templates = Jinja2Templates(directory="templates")

# Load your saved Titanic model (which is a full pipeline)
try:
    model = pickle.load(open('titanic_model.pkl', 'rb'))
    print("Model loaded successfully.")
except FileNotFoundError:
    print("CRITICAL ERROR: 'titanic_model.pkl' not found. Make sure it's in the same directory.")
    model = None

@app.get("/", response_class=HTMLResponse)
def read_root(request: Request):
    """
    This endpoint serves the main page (index.html) with the input form.
    """
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict", response_class=HTMLResponse)
def predict(
    request: Request,
    pclass: int = Form(...),
    sex: str = Form(...),
    age: float = Form(...),
    siblings_spouses: int = Form(...),
    parents_children: int = Form(...),
    fare: float = Form(...)
):
    """
    This endpoint receives the form data, processes it just like your
    original app.py, and returns the result page.
    """
    if model is None:
        return templates.TemplateResponse("index.html", {
            "request": request,
            "prediction_text": "Error: Model file is not loaded. Check server logs."
        })

    try:
        # 1. Perform feature engineering just like in your app.py
        family_size = siblings_spouses + parents_children + 1
        is_alone = 1 if family_size == 1 else 0
        
        # 2. Create a DataFrame from the input
        #    Your model pipeline expects this exact format and column names
        input_data = pd.DataFrame({
            'Pclass': [pclass],
            'Sex': [sex],
            'Age': [age],
            'Fare': [fare],
            'FamilySize': [family_size],
            'IsAlone': [is_alone]
        })

        # 3. Make prediction and get probabilities
        prediction = model.predict(input_data)
        prediction_proba = model.predict_proba(input_data)

        # 4. Format output (matching your app.py)
        if prediction[0] == 1:
            result_text = "This passenger would have SURVIVED."
            result_class = "survived"
        else:
            result_text = "This passenger would NOT have survived."
            result_class = "not-survived"
        
        # Get the probability confidence
        proba_percent = f"{prediction_proba[0][prediction[0]] * 100:.2f}%"
        result_prob = f"Confidence: {proba_percent}"

    except Exception as e:
        result_text = f"An error occurred: {e}"
        result_prob = ""
        result_class = "not-survived"
    
    # 5. Render the result template
    return templates.TemplateResponse("result.html", {
        "request": request, 
        "prediction_text": result_text,
        "prediction_prob": result_prob,
        "result_class": result_class
    })