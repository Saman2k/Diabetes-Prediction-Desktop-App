import tkinter as tk
from tkinter import messagebox
import numpy as np
import joblib

# Load saved model and scaler
model = joblib.load('diabetes_model.pkl')
scaler = joblib.load('scaler.pkl')

# Create main window
root = tk.Tk()
root.title("Diabetes Prediction System")
root.geometry("500x600")
root.config(bg="#f0f8ff")

title = tk.Label(root, text="Diabetes Prediction System", 
                 font=("Arial", 18, "bold"), bg="#f0f8ff")
title.pack(pady=20)

# Function to predict diabetes
def predict_diabetes():
    try:
        input_data = np.array([
            float(preg_entry.get()),
            float(glucose_entry.get()),
            float(bp_entry.get()),
            float(skin_entry.get()),
            float(insulin_entry.get()),
            float(bmi_entry.get()),
            float(dpf_entry.get()),
            float(age_entry.get())
        ]).reshape(1, -1)

        std_data = scaler.transform(input_data)
        prediction = model.predict(std_data)

        if prediction[0] == 0:
            result_label.config(text="Result: Not Diabetic", fg="green")
        else:
            result_label.config(text="Result: Diabetic", fg="red")

    except:
        messagebox.showerror("Error", "Please enter valid numeric values")

# Labels and Entry Fields
def create_label_entry(text):
    label = tk.Label(root, text=text, font=("Arial", 12), bg="#f0f8ff")
    label.pack()
    entry = tk.Entry(root, width=30)
    entry.pack(pady=5)
    return entry

preg_entry = create_label_entry("Pregnancies")
glucose_entry = create_label_entry("Glucose Level")
bp_entry = create_label_entry("Blood Pressure")
skin_entry = create_label_entry("Skin Thickness")
insulin_entry = create_label_entry("Insulin Level")
bmi_entry = create_label_entry("BMI")
dpf_entry = create_label_entry("Diabetes Pedigree Function")
age_entry = create_label_entry("Age")

# Predict Button
predict_btn = tk.Button(root, text="Predict", 
                        command=predict_diabetes,
                        bg="#4CAF50", fg="white",
                        font=("Arial", 12, "bold"),
                        width=15)
predict_btn.pack(pady=20)

# Result Label
result_label = tk.Label(root, text="", font=("Arial", 14, "bold"), bg="#f0f8ff")
result_label.pack(pady=10)

root.mainloop()
