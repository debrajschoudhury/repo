from langchain_openai import ChatOpenAI
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

# Use a single, consistent filename which will be used as input to the program for setting the context.
FILENAME = "Demo-RAG.pdf"

# Resolve path relative to this script so the script finds files in its own folder

def get_file_path(filename):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    filepath = os.path.join(script_dir, filename)
    print("Script dir:", script_dir)
    print("Working dir:", os.path.abspath(os.getcwd()))
    print("Checking for file:", filepath)
    return filepath
    
#filepath = os.path.join(script_dir, FILENAME)

def check_file_exists(filepath):
    if os.path.exists(filepath):
        print(f"The file '{filepath}' already exists.")
        return True
    else:
        print(f"File not found: {filepath}")
        return False


def load_pdf(filepath):
    loader = PyPDFLoader(filepath)
    text_data= loader.load()
    print(f"Loaded {len(text_data)} pages from the PDF.")
    return text_data

# Load the PDF document
if(check_file_exists(get_file_path(FILENAME))):
    text_data = load_pdf(get_file_path(FILENAME))
    #print(f"Loaded {len(text_data)} pages from the PDF.")
else:    
    print("Exiting program due to missing file.")
    exit(1)

# Chunk the text into smaller pieces

def chunk_text(text_data):
    print("Entering chunk_text function.")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(text_data)
    print(f"Split the text into {len(chunks)} chunks.")
    return chunks


# Create embeddings for the chunks

def create_embeddings():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", dimensions=1024)
    print("Created embedding model.")
    return embeddings


# creating embeddings and storing them in vector databases (Chroma DB)
def create_chroma_db(chunks, embeddings):
        print("Entering create_chroma_db function.")
        chroma_db = Chroma.from_documents(chunks, embeddings, persist_directory="./chroma_db")
        print("Created Chroma vector database and stored embeddings.")
        return chroma_db


# Connection to Chroma DB and retrieval of data

def connect_chroma_db(embeddings):
    chroma_db_con = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)      
    return chroma_db_con


def retrieve_ChunksFromDB(chroma_db_con, query):
    retrieved_chunks = chroma_db_con.similarity_search(query, k=3)  
    print(f"Retrieved {len(retrieved_chunks)} chunks.")
    return retrieved_chunks


def integrate_with_LLM(user_query, chroma_db_con):
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)    
    related_chunks = chroma_db_con.similarity_search(user_query, k=3)
    related_chunks_data = []
    for i, chunk in enumerate(related_chunks):
        related_chunks_data.append(f"Chunk {i+1}:\n{chunk.page_content}\n")

    print("Related Chunks:\n", "\n".join(related_chunks_data))    
    prompt = f"{user_query}, based on the following context answer the question:\n\n{chr(10).join(related_chunks_data)}"
    response = llm.invoke(prompt)
    print("LLM response:", response.content)
    return response


def main():
    chunks = chunk_text(text_data)
    embeddings = create_embeddings()
    chroma_db = create_chroma_db(chunks, embeddings)
    chroma_db_con = connect_chroma_db(embeddings)
    query = "What is the main topic of the document?"
    retrieved_chunks = retrieve_ChunksFromDB(chroma_db_con, query)  

    user_query = input("Enter your query:   ")
    integrate_with_LLM(user_query, chroma_db_con)


main()