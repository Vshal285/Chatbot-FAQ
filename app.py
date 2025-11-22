

from flask import Flask, request, jsonify, render_template
import nltk
import string
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt')
nlp = spacy.load('en_core_web_md')

app = Flask(__name__)

# --- FAQ Database ---
faq_data = {
    "What is your return policy?": "You can return any product within 30 days.",
    "How can I contact customer support?": "Email support@example.com.",
    "Do you offer free delivery?": "Yes, on orders above ₹500.",
    "How long does delivery take?": "It usually takes 3–5 business days.",
    "Where can I track my order?": "Go to the Orders section in your account.",
    "mere malik ka name kya hai ":" vishal yadav"
}

questions = list(faq_data.keys())
answers = list(faq_data.values())

# --- Text Cleaning ---
def clean_text(text):
    text = text.lower()
    return "".join([ch for ch in text if ch not in string.punctuation])

vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform([clean_text(q) for q in questions])

# --- Best Answer via TF-IDF + SpaCy (Hybrid Matching) ---
def get_best_answer(user_question):
    user_clean = clean_text(user_question)
    user_tfidf = vectorizer.transform([user_clean])
    
    similarity_scores = cosine_similarity(user_tfidf, faq_vectors)
    best_match = similarity_scores.argmax()
    
    if similarity_scores[0][best_match] < 0.1:
        return "I'm not sure about this. Can you rephrase?"
    
    # Also evaluate semantic similarity using SpaCy
    user_doc = nlp(user_question)
    max_similarity = 0
    final_answer = answers[best_match]
    
    for q, ans in zip(questions, answers):
        doc = nlp(q)
        sim = user_doc.similarity(doc)
        if sim > max_similarity:
            max_similarity = sim
            final_answer = ans
    
    return final_answer

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    data = request.json
    user_q = data["question"]
    response = get_best_answer(user_q)
    return jsonify({"answer": response})

if __name__ == "__main__":
    app.run(debug=True)
