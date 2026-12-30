from dotenv import load_dotenv # root file jaha pe run kare ha
from fastapi import FastAPI # Backend 
from pydantic import BaseModel,Field # basmodel 

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.runnables import RunnableParallel,RunnablePassthrough

load_dotenv()

app=FastAPI(
  title="simple rag with fastapi",
  description="basic pdf rag pipeline exposed via rest api"
)

class QueryRequest(BaseModel):
  question:str=Field(...,min_length=2, description="user query")

class AnswerResponse(BaseModel):
  status:str
  result:str

PDF_path="data/sample.pdf"
loader= PyPDFLoader(PDF_path)
docs= loader.load()

spliter=RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks= spliter.split_documents(docs)
embaddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

vactor_store= InMemoryVectorStore.from_documents(
  documents=chunks,
  embedding=embaddings
)
retriver = vactor_store.as_retriever(search_kwargs={"k":2})

model=ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

def format_docs(docs):
  return "\n\n".join(doc.page_content for doc in docs)

parser = StrOutputParser()

# prompts = ChatPromptTemplate.from_template(
#   template="you are a helpful ai assistant that give as a proper answers based on user query:{query} from given context {context} \n {fmt}"
# ).partial(fmt=parser.get_format_instructions())

prompt = ChatPromptTemplate.from_messages(
  [
    ("system", "generate respo"
    "docker network create rag-nse based on the given content only"),
    ("human", "context:{context}\n\n, question:{question}")
  ]
)

rag_chain = {
  "question":RunnablePassthrough(),
  "context":retriver|format_docs
}|prompt|model|parser


# user_input=input("enter your question")
# res = rag_chain.invoke(user_input)
# print(res)

@app.get("/")
def root():
    return {"message": "FastAPI is running"}

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "fastapi"
    }

@app.post("/ask", response_model=AnswerResponse)
def ask_question(req:QueryRequest):
  res = rag_chain.invoke(req.question)
  return AnswerResponse(status="sucess 200", result=res)