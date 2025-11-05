# test_firestore_input.py
from connect_firebase import init_firebase

# Initialize Firebase and get Firestore client
db = init_firebase()

# Take input
user_name = input("Enter your First Name: ")
last_name = input("Enter your Surname: ")
age = input("Enter your age: ")

# Save to Firestore
doc_ref = db.collection("user_test_data").document()  # Auto-generated ID
doc_ref.set({
    "name": user_name,
    "surname": last_name,
    "age": age
})

print(f"✅ '{user_name},{last_name}, and the age {age}' has been added to Firestore.")
