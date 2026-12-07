import os
from typing import TypedDict, List
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, END

load_dotenv()

class MathsAgentState(TypedDict):
    messages: List[BaseMessage]
    class_level: str
    context_docs: str
    final_response: str

# 100% Active અને શક્તિશાળી 120B મોડેલ
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.1,
    api_key=os.getenv("GROQ_API_KEY")
)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

vector_db = Chroma(persist_directory="./vectorstore", embedding_function=embeddings)

def maths_retriever_node(state: MathsAgentState):
    try:
        user_query = state["messages"][-1].content
        class_level = state.get("class_level", "class_10")
        
        results = vector_db.similarity_search(
            user_query, 
            k=3, 
            filter={"class_level": class_level}
        )
        if results:
            docs_text = "\n\n---\n\n".join([r.page_content for r in results])
        else:
            docs_text = "સંદર્ભ પુસ્તક: NCERT/GSEB ગણિત નિયમો."
    except Exception:
        docs_text = "સંદર્ભ ઉપલબ્ધ નથી."
        
    return {"context_docs": docs_text}

def maths_teacher_node(state: MathsAgentState):
    user_query = state["messages"][-1].content
    context = state.get("context_docs", "")
    cls_display = state.get("class_level", "class_10").replace("_", " ").title()

    prompt = f"""You are an elite, encouraging Gujarati Mathematics Teacher for {cls_display} (NCERT/GSEB).

Reference Material:
{context}

Format your response cleanly in Gujarati using this structure:
### 💡 મુખ્ય સિદ્ધાંત અને સૂત્ર
- Explain the basic formula or theorem.

### 📝 સ્ટેપ-બાય-સ્ટેપ ગણતરી (Solution)
- Provide crystal-clear step-by-step arithmetic/algebraic derivation.

### ⚠️ ધ્યાનમાં રાખવાની બાબતો (Tips & Mistakes)
- Common pitfalls or sign errors students make.

CRITICAL FORMATTING RULES:
1. Write explanation in clean, natural Gujarati.
2. Format ALL mathematical equations, variables, and numbers strictly in valid LaTeX:
   - Use $...$ for inline equations (e.g., $x^2 + 5x + 6 = 0$, $a = 2$, $b = 3$).
   - Use $$...$$ on a new line for large standalone formulas (e.g., $$x = \\frac{{-b \\pm \\sqrt{{b^2 - 4ac}}}}{{2a}}$$).
3. Never use raw brackets like \\( \\) or \\[ \\]. Only use $ and $$."""

    try:
        response = llm.invoke([
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_query}
        ])
        return {"final_response": response.content}
    except Exception as e:
        return {"final_response": f"⚠️ મોડેલ રિસ્પોન્સમાં ખામી આવી: `{e}`"}

workflow = StateGraph(MathsAgentState)
workflow.add_node("retriever", maths_retriever_node)
workflow.add_node("maths_teacher", maths_teacher_node)

workflow.set_entry_point("retriever")
workflow.add_edge("retriever", "maths_teacher")
workflow.add_edge("maths_teacher", END)

gurukul_maths_graph = workflow.compile()