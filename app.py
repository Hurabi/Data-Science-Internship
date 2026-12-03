import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Small training data
messages = [
    "You won free lottery claim now", "Congratulations you won prize",
    "Free money click here now", "Win iPhone free offer limited",
    "Urgent your account blocked verify now", "Get rich quick free cash",
    "Hi how are you", "Dinner ki vasthava",
    "Meeting tomorrow at 10am", "Homework submit chesava",
    "Call me when free", "Happy birthday have great day",
    "Project report ready", "Mom called you call back"
]
labels = [1,1,1,1,1,1, 0,0,0,0,0,0,0,0] # 1=Spam, 0=Not Spam

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(messages)
model = MultinomialNB()
model.fit(X, labels)

st.title("📩 Task 6 - Spam Detector")
st.write("Message type chey, AI Spam aa kadha chepthundi!")

msg = st.text_area("Message ikkada type chey:")

if st.button("Check"):
    if msg.strip() == "":
        st.warning("Mundu message type chey!")
    else:
        pred = model.predict(vectorizer.transform([msg]))[0]
        if pred == 1:
            st.error("🔴 SPAM! Mosam, nammaku!")
        else:
            st.success("🟢 NOT SPAM! Safe message.")