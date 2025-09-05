import os
import json
import logging
import threading
from datetime import datetime
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from dotenv import find_dotenv, load_dotenv
from langchain.chains.question_answering import load_qa_chain
from langchain.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain_huggingface.llms import HuggingFaceEndpoint
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from loguru import logger
import re
import traceback

# --- Configuration and Initialization ---
_ = load_dotenv(find_dotenv())
app = Flask(__name__)
CORS(app)

# In-memory storage for jobs and chat history (for demonstration)
jobs = {}
chat_history = {}  # Now a dictionary to store history per PDF
processed_pdfs = {}
vector_dbs = {}  # Store vector dbs by filename

# --- RAG Backend Class ---


class RAGBackend:
    """Core RAG logic for processing documents and answering questions."""

    # Expanded list of models, including mini, tiny, and open-source options
    MODELS = {
        # OpenAI Models
        "gpt-4o-2024-08-06": {"display_name": "GPT-4o", "provider": "OpenAI"},
        "gpt-4-turbo": {"display_name": "GPT-4 Turbo", "provider": "OpenAI"},
        "gpt-3.5-turbo-instruct": {"display_name": "GPT-3.5 Turbo Instruct", "provider": "OpenAI"},

        # Google Gemini Models
        "gemini-1.5-flash": {"display_name": "Google Gemini 1.5 Flash", "provider": "Google"},
        "gemini-1.5-pro": {"display_name": "Google Gemini 1.5 Pro", "provider": "Google"},

        # Hugging Face Models
        "google/flan-t5-large": {"display_name": "Flan-T5-Large", "provider": "HuggingFace"},
        "tiiuae/falcon-7b": {"display_name": "Falcon-7B", "provider": "HuggingFace"},
        "microsoft/phi-2": {"display_name": "Microsoft Phi-2", "provider": "HuggingFace"},
        "HuggingFaceH4/zephyr-7b-beta": {"display_name": "Zephyr-7B-Beta", "provider": "HuggingFace"},

        # Local Models (Ollama)
        "llama3": {"display_name": "Ollama Llama3 (Local)", "provider": "Ollama"},
        "mistral": {"display_name": "Ollama Mistral (Local)", "provider": "Ollama"},
    }

    def __init__(self):
        self.persist_directory = "db"

        # We will use a consistent, reliable embedding model for all RAG tasks
        # This prevents issues with different models having different embedding requirements.
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2")

    def load_and_split(self, file_path):
        """Loads a PDF and splits it into chunks."""
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200)
        return text_splitter.split_documents(documents)

    def process_pdf(self, file_name, file_path):
        """Creates/Updates vector DB from PDF content using the specified embedding model."""
        try:
            pdf_content = self.load_and_split(file_path)

            # Store the vector DB in the global dictionary
            vector_dbs[file_name] = Chroma.from_documents(
                documents=pdf_content,
                embedding=self.embeddings
            )
            logger.info(f"Vector database created in memory for {file_name}")
            return {"success": True}
        except Exception as e:
            logger.error(f"Error processing PDF: {e}")
            return {"success": False, "error": str(e)}

    def get_llm_model(self, model_name, api_key=None):
        """Dynamically gets the correct LLM model class based on the provider."""
        provider = self.MODELS.get(model_name, {}).get("provider")

        if provider == "OpenAI":
            return ChatOpenAI(model=model_name, openai_api_key=api_key, temperature=0)
        elif provider == "Google":
            return ChatGoogleGenerativeAI(model=model_name, google_api_key=api_key, temperature=0)
        elif provider == "HuggingFace":
            return HuggingFaceEndpoint(
                repo_id=model_name,
                huggingfacehub_api_token=api_key
            )
        elif provider == "Ollama":
            return Ollama(model=model_name)
        else:
            raise ValueError(f"Provider for model {model_name} not supported.")

    def ask_question(self, file_name, question, model_name, api_key):
        """Asks a question and gets an answer from the RAG pipeline."""
        vectordb = vector_dbs.get(file_name)
        if not vectordb:
            return {"success": False, "answer": "Error: Vector database not found for the selected PDF. Please upload and process the PDF first."}

        try:
            llm = self.get_llm_model(model_name, api_key)
            qa_chain = load_qa_chain(llm, chain_type="stuff")

            q_rs = vectordb.similarity_search(question, k=3)
            answer = qa_chain.run(input_documents=q_rs, question=question)

            # Store chat history
            if file_name not in chat_history:
                chat_history[file_name] = []
            chat_history[file_name].append(
                {"question": question, "answer": answer})
            return {"success": True, "answer": answer}
        except Exception as e:
            logger.error(f"Error asking question: {e}")
            return {"success": False, "detail": f"An error occurred: {str(e)}"}


# Instantiate the RAG Backend
rag_app = RAGBackend()

# --- API Endpoints ---


@app.route('/')
def dashboard():
    return render_template('dashboard.html', models=rag_app.MODELS)


@app.route('/jobs')
def jobs_page():
    return render_template('jobs.html', models=rag_app.MODELS)


@app.route('/playground')
def playground_page():
    return render_template('playground.html')


@app.route('/api/models', methods=['GET'])
def get_models():
    """Returns the list of available LLM models."""
    models_list = [{"name": key, **value}
                   for key, value in rag_app.MODELS.items()]
    return jsonify(models_list)


@app.route('/api/upload_pdf', methods=['POST'])
def upload_pdf():
    """Processes an uploaded PDF and performs a basic analysis."""
    if 'file' not in request.files:
        return jsonify({'success': False, 'detail': 'No file part'}), 400

    file = request.files['file']
    model_name = request.form.get('model_name')

    if file.filename == '':
        return jsonify({'success': False, 'detail': 'No selected file'}), 400

    if not model_name:
        return jsonify({'success': False, 'detail': 'Model not specified'}), 400

    try:
        # Save file to a temporary location
        file_path = os.path.join("temp_pdfs", file.filename)
        os.makedirs("temp_pdfs", exist_ok=True)
        file.save(file_path)

        # Process the PDF and create the vector database
        processing_result = rag_app.process_pdf(file.filename, file_path)
        if not processing_result["success"]:
            os.remove(file_path)
            return jsonify({'success': False, 'detail': processing_result["error"]}), 500

        # Store a record of the processed file
        processed_pdfs[file.filename] = {
            "name": file.filename,
            "uploaded_at": datetime.now().isoformat(),
            "model": model_name
        }

        # Clean up the temporary file after processing
        os.remove(file_path)

        return jsonify({'success': True, 'message': 'PDF uploaded and processed successfully'})

    except Exception as e:
        logger.error(f"Error in upload_pdf: {e}")
        return jsonify({'success': False, 'detail': str(e)}), 500


@app.route('/api/create_job', methods=['POST'])
def create_job_api():
    """Creates a new job entry for the dashboard."""
    data = request.get_json()
    file_name = data.get('file_name')
    model_name = data.get('model_name')

    if not file_name or not model_name:
        return jsonify({'success': False, 'detail': 'Missing job details'}), 400

    job_id = f"job_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    jobs[job_id] = {
        'name': job_id,
        'model': model_name,
        'status': 'Completed',
        'progress': 100,
        'created': datetime.now().isoformat(),
        'actions': 'view'
    }

    return jsonify({'success': True, 'message': 'Job created successfully', 'job': jobs[job_id]})


@app.route('/api/ask', methods=['POST'])
def ask_question():
    """Endpoint for asking a question and getting a RAG response."""
    data = request.get_json()
    file_name = data.get('file_name')
    question = data.get('question')
    model_name = data.get('model_name')
    api_key = data.get('api_key')

    if not file_name or not question or not model_name:
        return jsonify({'success': False, 'detail': 'Missing file name, question or model'}), 400

    response = rag_app.ask_question(file_name, question, model_name, api_key)
    return jsonify(response)


@app.route('/api/history', methods=['POST'])
def get_history():
    """Returns the chat history for a specific PDF."""
    data = request.get_json()
    file_name = data.get('file_name')
    history = chat_history.get(file_name, [])
    return jsonify({"history": history})


@app.route('/api/clear_history', methods=['POST'])
def clear_history():
    """Clears the chat history for a specific PDF."""
    data = request.get_json()
    file_name = data.get('file_name')
    if file_name in chat_history:
        del chat_history[file_name]
    return jsonify({'success': True, 'message': f'History for {file_name} cleared'})


@app.route('/api/jobs_list', methods=['GET'])
def get_jobs_list():
    """Returns the list of jobs for the dashboard."""
    return jsonify({"jobs": list(jobs.values())})


@app.route('/api/pdfs', methods=['GET'])
def get_pdfs():
    """Returns the list of processed PDFs for the playground."""
    return jsonify({"pdfs": list(processed_pdfs.values())})


@app.route('/api/dashboard_stats', methods=['GET'])
def get_dashboard_stats():
    """Returns stats for the dashboard cards."""
    total_jobs = len(jobs)
    running_jobs = sum(1 for job in jobs.values()
                       if job['status'] == 'Running')
    completed_jobs = sum(1 for job in jobs.values()
                         if job['status'] == 'Completed')
    data_files = len(processed_pdfs)
    return jsonify({
        "total_jobs": total_jobs,
        "running_jobs": running_jobs,
        "completed_jobs": completed_jobs,
        "data_files": data_files
    })


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
