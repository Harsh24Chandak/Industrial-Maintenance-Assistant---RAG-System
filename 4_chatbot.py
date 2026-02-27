# WORKING VERSION - Sources fixed

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import google.generativeai as genai
import time

def get_working_models(api_key):
    genai.configure(api_key=api_key)
    models = genai.list_models()
    working = []
    for m in models:
        if 'gemini' in m.name.lower() and 'generateContent' in m.supported_generation_methods:
            working.append(m.name.replace('models/', ''))
    return working

def create_qa_chain(vectorstore, gemini_api_key, working_models):
    print(f"\n🤖 Setting up Gemini AI...")
    
    preferred = ["gemini-2.0-flash", "gemini-2.5-flash", "gemini-flash-latest"]
    to_try = [m for m in preferred if m in working_models]
    if not to_try:
        to_try = [m for m in working_models if "flash" in m]
    
    print(f"  Trying: {to_try[:3]}")
    
    llm = None
    working_model = None
    
    for model_name in to_try[:3]:
        try:
            print(f"  🔄 {model_name}...")
            llm = ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=gemini_api_key,
                temperature=0.1,
                max_output_tokens=300
            )
            test = llm.invoke("Test")
            if test:
                print(f"  ✅ Working: {model_name}")
                working_model = model_name
                break
        except Exception as e:
            if "429" in str(e):
                print(f"  ⏳ Rate limit, waiting...")
                time.sleep(5)
                try:
                    llm = ChatGoogleGenerativeAI(model=model_name, google_api_key=gemini_api_key, temperature=0.1, max_output_tokens=300)
                    if llm.invoke("Test"):
                        print(f"  ✅ Retry success: {model_name}")
                        working_model = model_name
                        break
                except:
                    print(f"  ❌ Retry failed")
            else:
                print(f"  ❌ {str(e)[:60]}")
    
    if not llm:
        raise Exception("No working model")
    
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
    
    def format_docs(docs):
        return "\n\n---\n\n".join(doc.page_content for doc in docs)
    
    template = """You are a technical maintenance assistant. Answer based ONLY on the manual context. If not in context, say "Not in manual." Be concise (1-2 sentences).

MANUAL CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""
    
    prompt = PromptTemplate(template=template, input_variables=["context", "question"])
    
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    print(f"✅ Ready: {working_model}")
    return chain, retriever

def ask_question(chain, retriever, question):
    print(f"\n❓ {question}")
    print("🤖 Thinking...")
    
    for attempt in range(2):
        try:
            answer = chain.invoke(question)
            print(f"💡 {answer}")
            
            # FIXED: Get sources using invoke (new LangChain way)
            try:
                docs = retriever.invoke(question)
                if docs:
                    print(f"\n📚 Sources:")
                    for i, doc in enumerate(docs[:2], 1):
                        text = doc.page_content[:90].replace("\n", " ").strip()
                        print(f"  {i}. {text}...")
            except Exception as e:
                # Silently skip sources if error
                pass
            
            return answer
            
        except Exception as e:
            if "429" in str(e) and attempt == 0:
                print(f"  ⏳ Rate limit, waiting 3s...")
                time.sleep(3)
            else:
                print(f"❌ Error: {str(e)[:120]}")
                return "Error"

if __name__ == "__main__":
    print("="*60)
    print("🔧 INDUSTRIAL MANUAL ASSISTANT")
    print("="*60)
    
    api_key = input("\nAPI key: ").strip()
    
    try:
        models = get_working_models(api_key)
        print(f"✅ {len(models)} models available")
    except Exception as e:
        print(f"❌ API error: {e}")
        exit(1)
    
    print("📂 Loading database...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
    print(f"✅ {vectorstore._collection.count()} chunks")
    
    try:
        chain, retriever = create_qa_chain(vectorstore, api_key, models)
    except Exception as e:
        print(f"\n❌ Setup failed: {e}")
        exit(1)
    
    print("\n" + "="*60)
    print("🧪 TEST")
    ask_question(chain, retriever, "When should I change the oil?")
    
    print("\n" + "="*60)
    print("💬 Questions (type 'exit')")
    
    while True:
        q = input("\n❓ ").strip()
        if q.lower() in ['exit', 'quit', 'q']:
            print("👋 Bye!")
            break
        if q:
            ask_question(chain, retriever, q)