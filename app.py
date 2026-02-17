import streamlit as st
import pickle

# Load trained model
with open("model2.pkl", "rb") as f:
    model = pickle.load(f)

st.set_page_config(page_title="Spam Detection App")

st.title("📧 Email Spam Detection")
st.write("Enter an email message below to check whether it is SPAM or NOT SPAM.")

message = st.text_area("Enter Email Content")

if st.button("Check Spam"):
    if message.strip() == "":
        st.warning("Please enter a message.")
    else:
        prediction = model.predict([message])[0]
        probabilities = model.predict_proba([message])[0]

        spam_prob = probabilities[0]   
        ham_prob = probabilities[1]

        if prediction == 0:
            result = "🚨 SPAM"
            confidence = spam_prob
        else:
            result = "✅ NOT SPAM"
            confidence = ham_prob

        st.subheader("Result:")
        st.write(result)
        st.write(f"Confidence: {round(float(confidence)*100, 2)}%")
