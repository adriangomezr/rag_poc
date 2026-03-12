# RAG Chatbot
This small application was created to demonstrate the usage of *Langchain* as a main tool to implement *RAG* solutions.

## Tools
### Streamlit
Streamlit is an open-source Python framework for data scientists and AI/ML engineers to deliver dynamic data apps with only a few lines of code. Some of their components are used to enable user interactions:
- PDF File Uploader
- Text Input
- Sidebar

### Langchain
The fundamental building block, LangChain is the platform for agent engineering. Offers out-of-the-box plugins to start creating AI solutions:
- `RecursiveCharacterTextSplitter` to generate text chunks
- `ChatPromptTemplate` to generate prompts to pass in to the LLM model
- Chains, to link all of the pieces together (context - prompt - llm and output)
- `OllamaEmbeddings` as a LLM to generate embeddings
- `FAISS` as a vector store
- `ChatOllama` to start interacting with the LLM model

### Ollama
This POC uses `qwen3-embedding` and `llama3.2:3b` LLM models. Unfortunately, there were problems trying to add a valid payment method in OpenAI and the 3Pillar user account is restricted to access to Google AI APIs hence the need of using local models with **Ollama**.

## Run the app
From the root folder of the app, open a command line and run `streamlit run main.py`. Need to make sure you have the above tools installed on your local computer.

### References
- [Langchain](https://docs.langchain.com/)
- [Ollama - Installation](https://ollama.com/)
- [Ollama - llama3.2:3b](https://ollama.com/library/llama3.2)
- [Ollama - qwen3-embedding](https://ollama.com/library/qwen3-embedding)
- [Streamlit](https://docs.streamlit.io/)
