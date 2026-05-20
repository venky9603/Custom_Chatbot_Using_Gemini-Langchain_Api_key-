import os
import streamlit as st

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()
# GROQ API KEY
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

# Prompt
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful AI assistant."),
        ("user", "Question: {question}")
    ]
)

# Streamlit UI
st.title("🤖 Groq Chatbot")

input_text = st.text_input("Ask anything:")

# Groq Model
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.2,
)

# Chain
output_parser = StrOutputParser()
chain = prompt | llm | output_parser

# Response
if input_text:
    try:
        response = chain.invoke({"question": input_text})
        st.write(response)

    except Exception as e:
        st.error(f"Error: {e}")