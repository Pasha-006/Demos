# app.py
import os
from dotenv import load_dotenv
import streamlit as st
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate

# --- Load env ---
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY") or st.secrets.get("GOOGLE_API_KEY")

# --- Streamlit page setup ---
st.set_page_config(page_title="Chat with Online freind 😏", layout="centered")
st.title(" Friendly chat!!")

with st.sidebar:
    st.subheader("Settings")
    language = st.selectbox(
        "Reply language",
        ["english", "hindi", "telugu", "tamil", "kannada", "malayalam", "marathi"],
        index=0,
    )
    show_debug = st.checkbox("Show prompt debug", value=False)
    st.markdown("---")
    st.caption("Make sure `.env` has `GOOGLE_API_KEY=...`")

if not API_KEY:
    st.error("`GOOGLE_API_KEY` missing. Add it to `.env` or Streamlit secrets and reload.")
    st.stop()

@st.cache_resource
def get_model(api_key: str):
    return init_chat_model(
        "gemini-2.5-flash",
        model_provider="google_genai",
        api_key=api_key,
    )

model = get_model(API_KEY)

# --- Prompt template (your original logic) ---
system_template = (
    "Understand the context and reply with typical indian masala kind of sarcasm "
    "human reply in {language}"
)
prompt_template = ChatPromptTemplate.from_messages(
    [("system", system_template), ("user", "{text}")]
)

# --- Chat state ---
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role": "user"/"assistant", "content": str}

# Render history
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# Input
user_text = st.chat_input("Type your message...")

if user_text:
    # Show user message immediately
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    # Build LangChain prompt and call model
    prompt = prompt_template.invoke({"language": language, "text": user_text})
    if show_debug:
        with st.expander("🔍 Prompt debug"):
            st.code(str(prompt), language="python")
            try:
                st.write(prompt.to_messages())
            except Exception:
                pass

    with st.chat_message("assistant"):
        try:
            response = model.invoke(prompt)
            reply = response.content if hasattr(response, "content") else str(response)
            st.markdown(reply)
        except Exception as e:
            reply = f"Oops, something went wrong: {e}"
            st.error(reply)

    # Save assistant reply to history
    st.session_state.messages.append({"role": "assistant", "content": reply})
