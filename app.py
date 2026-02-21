import streamlit as st
from groq import Groq
import os

# -------------------- CONFIG --------------------
st.set_page_config(page_title="GenAI Llama 3.3 70B App", layout="wide")

# Set your Groq API key in Streamlit secrets or environment variable
GROQ_API_KEY = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("Please set your GROQ_API_KEY in environment variables or Streamlit secrets.")
    st.stop()

client = Groq(api_key=GROQ_API_KEY)

MODEL_NAME = "llama-3.3-70b-versatile"

# -------------------- SIDEBAR --------------------
st.sidebar.title("⚡ GenAI App")
feature = st.sidebar.radio(
    "Choose a Feature:",
    [
        "💬 Chat Assistant",
        "📝 Text Summarizer",
        "🌍 Language Translator",
        "💻 Code Generator",
        "🎯 Sentiment Analyzer",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown("Powered by Llama 3.3 70B on Groq")

# -------------------- HELPER FUNCTION --------------------
def generate_response(prompt, system_prompt="You are a helpful AI assistant."):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
        max_tokens=1024,
        stream=True,
    )

    full_response = ""
    placeholder = st.empty()

    for chunk in response:
        if chunk.choices[0].delta.content:
            full_response += chunk.choices[0].delta.content
            placeholder.markdown(full_response)

    return full_response


# -------------------- FEATURE 1: CHAT --------------------
if feature == "💬 Chat Assistant":
    st.title("💬 Chat Assistant")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    user_input = st.chat_input("Type your message...")

    if user_input:
        st.session_state.chat_history.append(("user", user_input))

        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            response = generate_response(user_input)
            st.session_state.chat_history.append(("assistant", response))


# -------------------- FEATURE 2: SUMMARIZER --------------------
elif feature == "📝 Text Summarizer":
    st.title("📝 Text Summarizer")

    text = st.text_area("Enter text to summarize:", height=250)

    if st.button("Summarize"):
        if text.strip():
            prompt = f"Summarize the following text clearly and concisely:\n\n{text}"
            generate_response(prompt)
        else:
            st.warning("Please enter some text.")


# -------------------- FEATURE 3: TRANSLATOR --------------------
elif feature == "🌍 Language Translator":
    st.title("🌍 Language Translator")

    text = st.text_area("Enter text to translate:", height=200)
    target_lang = st.text_input("Translate to (e.g., French, Hindi, Spanish):")

    if st.button("Translate"):
        if text and target_lang:
            prompt = f"Translate the following text to {target_lang}:\n\n{text}"
            generate_response(prompt)
        else:
            st.warning("Please enter text and target language.")


# -------------------- FEATURE 4: CODE GENERATOR --------------------
elif feature == "💻 Code Generator":
    st.title("💻 Code Generator")

    requirement = st.text_area("Describe the code you need:", height=200)
    language = st.selectbox("Select Programming Language:", 
                             ["Python", "JavaScript", "Java", "C++", "Go"])

    if st.button("Generate Code"):
        if requirement:
            system_prompt = "You are an expert software developer. Provide clean, well-commented code."
            prompt = f"Write {language} code for the following requirement:\n\n{requirement}"
            generate_response(prompt, system_prompt)
        else:
            st.warning("Please describe your requirement.")


# -------------------- FEATURE 5: SENTIMENT ANALYSIS --------------------
elif feature == "🎯 Sentiment Analyzer":
    st.title("🎯 Sentiment Analyzer")

    text = st.text_area("Enter text to analyze sentiment:", height=200)

    if st.button("Analyze"):
        if text:
            prompt = f"""
            Analyze the sentiment of the following text.
            Classify it as Positive, Negative, or Neutral.
            Also provide a short explanation.

            Text:
            {text}
            """
            generate_response(prompt)
        else:
            st.warning("Please enter text.")
