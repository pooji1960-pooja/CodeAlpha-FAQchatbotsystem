import json
import nltk
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# download tokenizer
nltk.download('punkt')

# ---------------------------
# Load FAQs
# ---------------------------
with open("faqs.json", "r") as file:
    faqs = json.load(file)

questions = [faq["question"] for faq in faqs]
answers = [faq["answer"] for faq in faqs]

# ---------------------------
# Preprocessing
# ---------------------------
def preprocess(text):
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    tokens = [word for word in tokens if word not in string.punctuation]
    return " ".join(tokens)

processed_questions = [preprocess(q) for q in questions]

# ---------------------------
# Vectorization
# ---------------------------
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(processed_questions)

# ---------------------------
# Chatbot Function
# ---------------------------
def get_answer(user_query):
    user_query = preprocess(user_query)
    user_vec = vectorizer.transform([user_query])

    similarity = cosine_similarity(user_vec, X)
    index = similarity.argmax()

    score = similarity[0][index]

    # threshold check
    if score < 0.3:
        return "Sorry, I don't understand your question."

    return answers[index]

# ---------------------------
# Run Chatbot
# ---------------------------
print("FAQ Chatbot (type 'exit' to stop)\n")

while True:
    query = input("You: ")

    if query.lower() == "exit":
        print("Bot: Goodbye!")
        break

    answer = get_answer(query)
    print("Bot:", answer)