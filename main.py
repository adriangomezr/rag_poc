import sys

from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pdfplumber
import streamlit as st

st.header("3Pillar Incomes")

with st.sidebar:
    st.title("Incomes Documents")
    file = st.file_uploader("Upload a PDF file to start asking questions", type="pdf")

if file is None:
    sys.exit()

# extract text
with pdfplumber.open(file) as pdf:
    text = ''
    for page in pdf.pages:
        text += page.extract_text() + '\n'

# chunk text
text_splitter = RecursiveCharacterTextSplitter(
    separators=['\n\n', '\n', '. ', ' ', ''],
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_text(text)

# generate embeddings
embeddings = OllamaEmbeddings(model = 'qwen3-embedding')

vector_store = FAISS.from_texts(chunks, embeddings)

# get user questions
user_question = st.text_input('Type your question here')

# the concept of chain comes into picture, where multiple events come in to play a role (LANGCHAIN)

# combine individual texts returned by the vector in a single block
def format_docs(docs):
    return '\n\n'.join([doc.page_content for doc in docs])

# similarity search
retriever = vector_store.as_retriever(
    search_type = 'mmr', # algorithm on how to search into the vector store
    search_kwargs = {'k': 4} # number of top coincidences
)

# define LLM
llm = ChatOllama(
    model = 'llama3.2:3b',
    temperature = 0.3, # the randomness of the answers. The higher the value is, the more random answers. Up to 0.5 is OK
    max_tokens = 1000
)

# define prompt applying Prompt Engineering
prompt = ChatPromptTemplate.from_messages([
    ('system',
     'You are a helpful assistant answering questions about a PDF document.\n\n'
     'Guidelines:\n'
     '1. Provide complete, well-explained answers using the context below.\n'
     '2. Include relevant details, numbers, and explanation to give a thorough response.\n'
     '3. If the context mentions related information, include it to give fuller picture.\n'
     '4. Use only information from the provided context - do not use outside knowledge.\n'
     '5. Summarize long information, ideally in bullets where needed.\n'
     '6. If the information is not in the context, say so politely.\n\n'
     'Context: \n{context}'),
    ('human', '{question}')
])

chain = (
    {
        'context': retriever | format_docs,
        'question': RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

# generate answers
if user_question:
    response = chain.invoke(user_question)
    st.write(response)
