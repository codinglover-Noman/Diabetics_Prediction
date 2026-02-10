import gradio as gr
import pandas as pd

# Function to make predictions
def predict_diabetes(pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, pedigree, age):
    # Calculate BMI_Age_Ratio
    bmi_age_ratio = bmi / age if age != 0 else 0

    # Prepare the input data
    input_data = [[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, pedigree, age, bmi_age_ratio]]

    # Convert the input data into a DataFrame with column names
    input_columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                     'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'BMI_Age_Ratio']
    input_data_df = pd.DataFrame(input_data, columns=input_columns)

    # Get the probability of the prediction using the best model
    probabilities = best_model.predict_proba(input_data_df)

    # Return the result and probability
    if probabilities[0][1] > 0.6:  # Class 1 ("Diabetic") has a higher probability
        return f"Diabetic (Probability: {probabilities[0][1]:.2f})"
    else:
        return f"Non-diabetic (Probability: {probabilities[0][0]:.2f})"

# Create the Gradio interface
interface = gr.Interface(
    fn=predict_diabetes,
    inputs=[
        gr.Slider(minimum=0, maximum=20, value=1, label="Pregnancies"),
        gr.Slider(minimum=0, maximum=200, value=100, label="Glucose"),
        gr.Slider(minimum=0, maximum=200, value=70, label="Blood Pressure"),
        gr.Slider(minimum=0, maximum=100, value=25, label="Skin Thickness"),
        gr.Slider(minimum=0, maximum=200, value=80, label="Insulin"),
        gr.Slider(minimum=0, maximum=50, value=30, label="BMI"),
        gr.Slider(minimum=0, maximum=3, value=0.5, label="Diabetes Pedigree Function"),
        gr.Slider(minimum=0, maximum=100, value=25, label="Age")
    ],
    outputs="text"
)

# Launch the interface
interface.launch(debug=True)
