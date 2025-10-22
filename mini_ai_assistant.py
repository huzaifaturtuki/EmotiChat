# smart_mood_chatbot.py
# Intermediate mood-aware chatbot:
# - VADER sentiment for polarity + negation
# - Small TF-IDF + LogisticRegression intent classifier (train from small built-in dataset)
# - Session memory saved to JSON
# - Multi-turn context-aware conversation flows

import os
import json
import random
import time
from pathlib import Path

# ML / NLP
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from joblib import dump, load

# ensure nltk assets
nltk.download("vader_lexicon", quiet=True)
nltk.download("punkt", quiet=True)

# === Files ===
MODEL_FILE = "intent_model.joblib"
VECT_FILE = "tfidf_vectorizer.joblib"
MEMORY_FILE = "chat_memory.json"

# === Simple training dataset for intent classification ===
# Add examples for each intent — expand as you like.
training_data = [
    # happy follow-ups
    ("I'm great, thanks!", "mood_positive"),
    ("Feeling amazing today", "mood_positive"),
    ("I'm good and excited", "mood_positive"),
    ("I feel wonderful", "mood_positive"),
    ("I'm happy", "mood_positive"),

    # sad / down
    ("I'm sad", "mood_negative"),
    ("I feel down today", "mood_negative"),
    ("Not feeling great", "mood_negative"),
    ("Feeling depressed", "mood_negative"),
    ("I feel lonely", "mood_negative"),

    # anxious/stressed
    ("I'm anxious", "mood_anxious"),
    ("I feel stressed about exams", "mood_anxious"),
    ("I'm nervous and can't sleep", "mood_anxious"),
    ("My anxiety is high today", "mood_anxious"),

    # ask for joke
    ("Tell me a joke", "request_joke"),
    ("Make me laugh", "request_joke"),
    ("I need a joke", "request_joke"),
    ("Do you know any jokes?", "request_joke"),

    # ask for coping tips / help
    ("How can I cheer up?", "request_help"),
    ("How do I stop feeling sad?", "request_help"),
    ("Give me tips to manage stress", "request_help"),
    ("What can I do to feel better?", "request_help"),

    # ask reason / introspection
    ("Why am I feeling like this?", "ask_reason"),
    ("Why do I feel anxious?", "ask_reason"),
    ("Why do I get sad out of nowhere?", "ask_reason"),

    # small talk / neutral
    ("I'm okay", "mood_neutral"),
    ("Not bad", "mood_neutral"),
    ("Could be better", "mood_neutral"),
    ("I'm fine", "mood_neutral"),

    # gratitude / thank you
    ("Thanks", "thanks"),
    ("Thank you", "thanks"),
    ("That helps, thanks", "thanks"),
]

# === Responses bank (customize and expand) ===
REPLIES = {
    "greeting": [
        "Hey {name}! How are you doing today?",
        "What’s up, {name}? How are you feeling right now?",
        "Yo {name}, how’s your mood today?"
    ],
    "mood_positive": [
        "That's awesome, {name}! What specifically made you feel good today?",
        "Love that, {name}! Want to share the highlight?",
        "Good energy. Tell me more about what's going well."
    ],
    "mood_negative": [
        "I'm sorry you're feeling down, {name}. Want to tell me what's happening?",
        "That sounds rough. Do you want to talk about what's making you feel this way?",
        "I hear you. Would it help if I asked a few quick questions to figure things out?"
    ],
    "mood_anxious": [
        "Anxiety sucks. Are you feeling physical symptoms (racing heart, sweaty, can't sleep)?",
        "Do you know what triggered it or did it come out of the blue?",
        "Small breathing exercise might help. Want to try a quick one?"
    ],
    "mood_neutral": [
        "Okay, steady vibes. Want something to spice up your day — a joke, tip, or a quick question?",
        "Not bad is still fine. Want to explore why or hear something to lift the mood?"
    ],
    "request_help": [
        "Small steps: 1) Breathe 2) Move your body for 5 min 3) Talk to someone. Want a tailored tip?",
        "When sad/stressed, try grounding: name 5 things you can see, 4 you can touch, 3 you hear. Want more?",
        "I can give breathing exercises, micro-tasks to win your day, or a joke. Which one?"
    ],
    "ask_reason": [
        "Moods can be caused by a bunch of things: sleep, diet, stress, social stuff. Is any of those on your mind?",
        "We can try to map recent events — sleep, food, social contact, something awkward? Pick one to examine."
    ],
    "request_joke": [
        "Why don't scientists trust atoms? Because they make up everything.",
        "Why did the scarecrow become a motivational speaker? He was outstanding in his field.",
        "I told my computer I needed a break — it froze. Classic."
    ],
    "thanks": [
        "You’re welcome. I'm here when you need.",
        "No problem — glad it helped.",
        "Anytime, {name}."
    ],
    "fallback": [
        "Hmm, I didn't quite get that. Can you rephrase?",
        "I’m not sure how to answer that. Do you want a joke, a tip, or to talk more about your mood?"
    ],
    "breathing": [
        "Let's try 4-4-4 breathing: breathe in 4s, hold 4s, breathe out 4s. Do it 3 times and tell me how you feel.",
    ],
    "goodbye": [
        "Take care, {name}. I'm here if you need me.",
        "Catch you later. Remember little steps add up."
    ]
}

# === Helper utilities ===

def save_memory(memory: dict):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(memory, f, indent=2)

def load_memory() -> dict:
    default = {"name": None, "last_mood": None, "history": []}
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                memory = json.load(f)
                # Ensure all required keys exist
                for key in default:
                    if key not in memory:
                        memory[key] = default[key]
                return memory
        except Exception:
            return default
    return default


# Build / load intent model (train tiny model if not exists)
def build_and_save_intent_model():
    texts = [t for t, _ in training_data]
    labels = [l for _, l in training_data]
    vect = TfidfVectorizer(ngram_range=(1,2), max_features=2000)
    X = vect.fit_transform(texts)
    clf = LogisticRegression(max_iter=500)
    clf.fit(X, labels)
    dump((vect, clf), MODEL_FILE)
    return vect, clf

def load_intent_model():
    if os.path.exists(MODEL_FILE):
        vect, clf = load(MODEL_FILE)
        return vect, clf
    else:
        return build_and_save_intent_model()

# Sentiment analyzer (VADER)
sid = SentimentIntensityAnalyzer()

def sentiment_from_text(text: str):
    scores = sid.polarity_scores(text)
    # compound handles negation well
    compound = scores["compound"]
    if compound >= 0.25:
        return "positive"
    elif compound <= -0.25:
        return "negative"
    else:
        return "neutral"

# Predict intent (returns label and confidence)
def predict_intent(vect, clf, text: str):
    x = vect.transform([text])
    probs = clf.predict_proba(x)[0]
    label = clf.classes_[probs.argmax()]
    confidence = probs.max()
    return label, float(confidence)

# Small utilities for conversation logic
def choose_reply(intent_label, memory, user_text):
    name = memory.get("name") or "friend"

    # If intent is mood_* we reply from REPLIES directly
    if intent_label in REPLIES:
        reply = random.choice(REPLIES[intent_label]).format(name=name)
        return reply

    # For intents mapped from trained labels
    mapping = {
        "mood_positive": "mood_positive",
        "mood_negative": "mood_negative",
        "mood_anxious": "mood_anxious",
        "mood_neutral": "mood_neutral",
        "request_help": "request_help",
        "ask_reason": "ask_reason",
        "request_joke": "request_joke",
        "thanks": "thanks"
    }
    if intent_label in mapping:
        key = mapping[intent_label]
        reply = random.choice(REPLIES.get(key, REPLIES["fallback"])).format(name=name)
        return reply

    # fallback
    return random.choice(REPLIES["fallback"]).format(name=name)

# Conversation engine
def chat_loop():
    vect, clf = load_intent_model()
    memory = load_memory()

    # Greeting and name
    if memory.get("name"):
        name = memory["name"]
        print(f"🤖 ChatMoodAI: Welcome back, {name}! I remember last time you were {memory.get('last_mood')}.")
    else:
        print("🤖 ChatMoodAI: Hey — what's your name?")
        name = input("You: ").strip()
        memory["name"] = name
        save_memory(memory)

    time_sleep = lambda: time.sleep(0.6)
    time_sleep()

    # Ask how they are — pick random phrasing
    print("🤖 ChatMoodAI:", random.choice(REPLIES["greeting"]).format(name=name))
    user_first = input(f"{name}: ").strip()
    memory["history"].append({"role":"user","text":user_first})

    # sentiment + intent
    sentiment = sentiment_from_text(user_first)
    intent_label, conf = predict_intent(vect, clf, user_first)

    # fix mismatch: if sentiment strongly negative but model predicted positive, we prefer sentiment for mood decisions
    mood_from_intent = None
    if intent_label.startswith("mood_"):
        mood_from_intent = intent_label.split("_",1)[1]  # e.g. "positive", "negative"
    else:
        # map some labels
        if intent_label == "mood_positive":
            mood_from_intent = "positive"
        elif intent_label == "mood_negative":
            mood_from_intent = "negative"
        elif intent_label == "mood_anxious":
            mood_from_intent = "anxious"
        elif intent_label == "mood_neutral":
            mood_from_intent = "neutral"

    # Prioritize VADER compound to determine high-level mood with negation handling
    if sentiment == "positive":
        detected_mood = "positive"
    elif sentiment == "negative":
        detected_mood = "negative"
    else:
        # fallback to intent label if neutral sentiment
        detected_mood = mood_from_intent or "neutral"

    memory["last_mood"] = detected_mood
    save_memory(memory)

    # craft initial reply
    reply = choose_reply(intent_label, memory, user_first)

    # If user asked for joke directly via intent, handle specially
    if intent_label == "request_joke":
        print("🤖 ChatMoodAI:", reply)
        memory["history"].append({"role":"bot","text":reply})
    else:
        # If mood negative, be empathetic + offer options
        if detected_mood == "negative":
            print("🤖 ChatMoodAI:", reply)
            memory["history"].append({"role":"bot","text":reply})
            # Ask whether they want tips, to talk more, or a joke
            print("🤖 ChatMoodAI: Would you like: (1) to talk more, (2) quick coping tips, (3) a joke? (type 1/2/3)")
            choice = input(f"{name}: ").strip()
            memory["history"].append({"role":"user","text":choice})
            if choice == "1":
                print("🤖 ChatMoodAI: I'm listening. Tell me what's been going on.")
                extra = input(f"{name}: ").strip()
                memory["history"].append({"role":"user","text":extra})
                # short analysis
                sentiment2 = sentiment_from_text(extra)
                if sentiment2 == "negative":
                    print("🤖 ChatMoodAI: That still sounds heavy. Small step: name one tiny thing you can control right now.")
                else:
                    print("🤖 ChatMoodAI: Thanks for sharing. Sometimes saying it out loud helps.")
            elif choice == "2":
                print("🤖 ChatMoodAI:", random.choice(REPLIES["request_help"]).format(name=name))
            elif choice == "3":
                print("😂", random.choice(REPLIES["request_joke"]))
            else:
                print("🤖 ChatMoodAI: Okay, no pressure. I'm here if you want to continue.")
        elif detected_mood == "positive":
            print("🤖 ChatMoodAI:", reply)
            memory["history"].append({"role":"bot","text":reply})
            # follow-up questions to make it multi-turn
            print("🤖 ChatMoodAI: Want to tell me more (y/n)?")
            ans = input(f"{name}: ").strip().lower()
            memory["history"].append({"role":"user","text":ans})
            if ans.startswith("y"):
                print("🤖 ChatMoodAI: Nice — tell me about one highlight.")
                highlight = input(f"{name}: ").strip()
                memory["history"].append({"role":"user","text":highlight})
                print("🤖 ChatMoodAI: That sounds awesome. Keep feeding that good energy.")
        else:
            # neutral or unknown
            print("🤖 ChatMoodAI:", reply)
            memory["history"].append({"role":"bot","text":reply})
            print("🤖 ChatMoodAI: Want a joke, a quick tip to feel better, or a random conversation starter? (joke/tip/start)")
            choice = input(f"{name}: ").strip().lower()
            memory["history"].append({"role":"user","text":choice})
            if choice.startswith("j"):
                print("😂", random.choice(REPLIES["request_joke"]))
            elif choice.startswith("t"):
                print("🤖 ChatMoodAI:", random.choice(REPLIES["request_help"]).format(name=name))
            elif choice.startswith("s"):
                starters = [
                    "What's a small win you had recently?",
                    "If you could teleport anywhere now, where to and why?",
                    "What's a song that always lifts you up?"
                ]
                print("🤖 ChatMoodAI:", random.choice(starters))

    # Save final memory & history
    save_memory(memory)
    print("🤖 ChatMoodAI: I logged this chat to my memory. Type 'bye' anytime to exit.")
    # continue mini-loop for extra turns until user says bye
    while True:
        user = input(f"{name}: ").strip()
        if user.lower() in ("bye", "exit", "quit"):
            print("🤖 ChatMoodAI:", random.choice(REPLIES["goodbye"]).format(name=name))
            memory["history"].append({"role":"user","text":user})
            memory["history"].append({"role":"bot","text":random.choice(REPLIES["goodbye"]).format(name=name)})
            save_memory(memory)
            break
        # classify next input, respond lightly using same pipeline
        intent_label, conf = predict_intent(vect, clf, user)
        sentiment = sentiment_from_text(user)
        memory["history"].append({"role":"user","text":user})
        # priority rules
        if intent_label == "request_joke":
            print("😂", random.choice(REPLIES["request_joke"]))
            memory["history"].append({"role":"bot","text":random.choice(REPLIES["request_joke"])})
            continue
        # if user expresses negative sentiment strongly, offer coping tips
        if sentiment == "negative":
            print("🤖 ChatMoodAI:", random.choice(REPLIES["mood_negative"]).format(name=name))
            print("🤖 ChatMoodAI: Want coping tips or a joke? (tips/joke/no)")
            choice = input(f"{name}: ").strip().lower()
            if choice.startswith("t"):
                print("🤖 ChatMoodAI:", random.choice(REPLIES["request_help"]).format(name=name))
            elif choice.startswith("j"):
                print("😂", random.choice(REPLIES["request_joke"]))
            else:
                print("🤖 ChatMoodAI: Alright. I'm here if you want to keep talking.")
            memory["history"].append({"role":"bot","text":"Follow-up offered"})
            save_memory(memory)
            continue
        # default: contextual reply
        reply = choose_reply(intent_label, memory, user)
        print("🤖 ChatMoodAI:", reply)
        memory["history"].append({"role":"bot","text":reply})
        save_memory(memory)

if __name__ == "__main__":
    print("Starting ChatMoodAI (intermediate) — training/loading model may take a sec.")
    chat_loop()
