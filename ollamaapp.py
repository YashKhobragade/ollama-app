from langchain_community.llms import Ollama
import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Define prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant, please respond to the question asked"),
    ("user", "Question: {question}")
])

st.title('Langchain demo chat app with gemma 2:2b')

# Correct input field
input_text = st.text_input("What question do you have in mind")

# Ollama LLM model
llm = Ollama(model="gemma2:2b")
output_parser = StrOutputParser()
chain = prompt | llm | output_parser

if input_text:
    st.write(chain.invoke({"question": input_text}))