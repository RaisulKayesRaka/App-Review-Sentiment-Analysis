import re
import nltk
import emoji
import inflect
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
from nltk.tokenize import word_tokenize
import contractions

# Download necessary NLTK resources
try:
    nltk.data.find("corpora/stopwords.zip")
except LookupError:
    nltk.download("stopwords")
try:
    nltk.data.find("corpora/wordnet.zip")
except LookupError:
    nltk.download("wordnet")
try:
    nltk.data.find("taggers/averaged_perceptron_tagger_eng.zip")
except LookupError:
    nltk.download("averaged_perceptron_tagger_eng")
try:
    nltk.data.find("tokenizers/punkt_tab.zip")
except LookupError:
    nltk.download("punkt_tab")

# Components
stop_words = set(stopwords.words("english"))
negation_words = {
    "not",
    "no",
    "nor",
    "don't",
    "didn't",
    "wasn't",
    "weren't",
    "won't",
    "can't",
    "isn't",
    "couldn't",
    "shouldn't",
    "wouldn't",
    "doesn't",
    "haven't",
    "hasn't",
    "hadn't",
    "won",
    "isn",
    "aren",
    "wasn",
    "weren",
}
contrast_words = {"but", "however", "although", "though"}
intensity_words = {"very", "too", "so", "extremely", "super", "really"}
final_stopwords = stop_words - negation_words - contrast_words - intensity_words
lemmatizer = WordNetLemmatizer()
inflect_engine = inflect.engine()


# Map NLTK POS tags to WordNet POS tags
def get_wordnet_pos(tag):
    if tag.startswith("J"):
        return wordnet.ADJ
    elif tag.startswith("V"):
        return wordnet.VERB
    elif tag.startswith("N"):
        return wordnet.NOUN
    elif tag.startswith("R"):
        return wordnet.ADV
    else:
        return wordnet.NOUN


# Replace numerics with words (supports decimals, ordinals, fractions, cardinals)
def replace_numbers(text):
    # Convert ordinals
    text = re.sub(
        r"\b(\d+)(st|nd|rd|th)\b",
        lambda m: inflect_engine.number_to_words(
            inflect_engine.ordinal(int(m.group(1)))
        ).replace(" ", "-"),
        text,
    )
    # Convert decimals
    text = re.sub(
        r"\b\d+\.\d+\b",
        lambda m: inflect_engine.number_to_words(m.group()).replace(" ", "-"),
        text,
    )
    # Convert cardinals
    text = re.sub(
        r"\b\d+\b",
        lambda m: inflect_engine.number_to_words(m.group()).replace(" ", "-"),
        text,
    )
    return text


# Main preprocessing function
def preprocess(text):
    # Lowercase
    text = text.lower()

    # Expand contractions (e.g., "can't" → "can not")
    text = contractions.fix(text)

    # Convert emojis to text
    text = emoji.demojize(text)

    # Convert all number types
    text = replace_numbers(text)

    # Remove URLs, emails
    text = re.sub(r"http\S+|www\S+|@\S+|\S+@\S+", "", text)

    # Remove special characters except apostrophes and hyphens
    text = re.sub(r"[^\w\s'-]", " ", text)

    # Tokenize
    tokens = word_tokenize(text)

    # Remove stopwords but preserve negations, contrasts, and intensity words
    tokens = [
        word
        for word in tokens
        if word not in final_stopwords and (len(word) > 1 or word in negation_words)
    ]

    # POS tagging
    pos_tags = pos_tag(tokens)

    # Lemmatize
    tokens = [
        lemmatizer.lemmatize(word, get_wordnet_pos(pos)) for word, pos in pos_tags
    ]

    return " ".join(tokens)
