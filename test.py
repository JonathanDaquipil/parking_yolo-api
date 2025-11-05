from connect_firebase import init_firebase
db = init_firebase()
test_ref = db.collection("parking_area").document("test_doc")
test_ref.set({"status": "connected"})
print("✅ Firebase connection OK!")
