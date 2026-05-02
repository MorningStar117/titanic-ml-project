import os

print("Titanic Survival Prediction Project")
print("1. Train Model")
print("2. Evaluate Model")
print("3. Run Prediction")

choice = input("Choose option: ")

if choice == "1":
    os.system("python src/train_model.py")

elif choice == "2":
    os.system("python src/evaluate_model.py")

elif choice == "3":
    os.system("python src/predict.py")