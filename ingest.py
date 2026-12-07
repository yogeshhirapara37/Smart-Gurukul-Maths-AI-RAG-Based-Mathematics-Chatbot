import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

CHROMA_PATH = "./vectorstore"
DATA_PATH = "./data"

def run_maths_ingestion():
    print("⏳ એમ્બેડિંગ મોડલ લોડ થઈ રહ્યું છે...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    classes = ["class_9", "class_10", "class_11", "class_12"]
    all_chunks = []

    for cls in classes:
        cls_path = os.path.join(DATA_PATH, cls)
        if not os.path.exists(cls_path):
            continue
        
        loader = PyPDFDirectoryLoader(cls_path)
        docs = loader.load()
        if not docs:
            print(f"⚠️ {cls} માં કોઈ PDF મળી નથી.")
            continue

        print(f"📄 {cls} માંથી {len(docs)} પેજ લોડ થયા. ચંકિંગ શરૂ થાય છે...")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=900, 
            chunk_overlap=150,
            separators=["\n\n", "\n", "Example", "Exercise", "પ્રમેય", "દાખલો", " "]
        )
        chunks = splitter.split_documents(docs)

        for chunk in chunks:
            chunk.metadata["class_level"] = cls
            chunk.metadata["subject"] = "mathematics"
        
        all_chunks.extend(chunks)

    if not all_chunks:
        print("❌ કોઈ PDF ડેટા મળ્યો નથી.")
        return

    print(f"📦 કુલ {len(all_chunks)} ચંક્સ મળ્યા. ChromaDB માં બેચિંગ દ્વારા સેવ થઈ રહ્યા છે...")
    
    # Initialize ChromaDB Vector Store
    vector_db = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )

    # Batch Insertion (150 chunks per batch to prevent freezing)
    batch_size = 150
    total_chunks = len(all_chunks)
    
    for i in range(0, total_chunks, batch_size):
        batch = all_chunks[i:i + batch_size]
        vector_db.add_documents(documents=batch)
        print(f"➡️ પ્રગતિ: {min(i + batch_size, total_chunks)} / {total_chunks} ચંક્સ સેવ થયા...")

    print("\n✅ સફળતાપૂર્વક તમામ ચંક્સ ChromaDB માં સ્ટોર થઈ ગયા છે!")

if __name__ == "__main__":
    run_maths_ingestion()