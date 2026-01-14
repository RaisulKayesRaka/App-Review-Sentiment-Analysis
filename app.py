import joblib
from flask import Flask, request, jsonify, render_template
from preprocess import preprocess

app = Flask(__name__)

# Load Models
with open("vectorizer.pkl", "rb") as f:
    vectorizer = joblib.load(f)

with open("model.pkl", "rb") as f:
    model = joblib.load(f)


# Routes
@app.route("/")
def home():
    """Renders the frontend HTML page."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Receives text and returns a sentiment prediction."""
    data = request.get_json()
    if "text" not in data:
        return jsonify({"error": "The 'text' key is required."}), 400

    input_text = data["text"]
    preprocessed_text = preprocess(input_text)
    vectorized_text = vectorizer.transform([preprocessed_text])
    prediction = model.predict(vectorized_text)
    sentiment = prediction[0]

    return jsonify({"sentiment": str(sentiment)})


if __name__ == "__main__":
    app.run(debug=True)