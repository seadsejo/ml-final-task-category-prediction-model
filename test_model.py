import joblib


# Load the saved model
model = joblib.load("model/category_prediction_model.pkl")


print("\nModel loaded successfully!")
print("Type 'exit' to quit.\n")


while True:
    title = input("Enter product title: ").strip().lower()

    if title.lower() == "exit":
        print("Exiting...")
        break

    # Predict product category
    prediction = model.predict([title])[0]

    print(f"Predicted category: {prediction}\n" + "-" * 40)