import os
from flask import Flask, render_template, request, jsonify
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Flask app
app = Flask(__name__)

# Path to your PDF
PDF_PATH = "static/docs/sample.pdf"

# Step 1: Load PDF and split into pages
loader = PyPDFLoader(PDF_PATH)
pages = loader.load_and_split()

# Step 2: Create embeddings and store in Chroma
embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
vectordb = Chroma.from_documents(pages, embedding=embeddings, persist_directory="db")

# Step 3: LLM setup
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, openai_api_key=os.getenv("OPENAI_API_KEY"))

# Prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that answers questions based on a given document."),
    ("human", "{context}\n\nQuestion: {question}")
])

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    try:
        # Get question from frontend
        data = request.get_json()
        question = data.get("question", "").strip()

        if not question:
            return jsonify({"error": "Question is required"}), 400

        # Retrieve relevant chunks
        retriever = vectordb.as_retriever(search_kwargs={"k": 3})
        docs = retriever.get_relevant_documents(question)

        context = "\n\n".join([d.page_content for d in docs])

        # Format prompt
        final_prompt = prompt.format(context=context, question=question)

        # Get LLM response
        response = llm.invoke(final_prompt)

        return jsonify({"answer": response.content})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)