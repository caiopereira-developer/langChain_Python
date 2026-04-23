import os
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAI

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

model = GoogleGenerativeAI(api_key=api_key, 
                           temperature=0.7, 
                           model="gemini-2.5-flash")

prompt_sugestao = ChatPromptTemplate.from_messages([
    ("system", "Você é um guia de viagem especializado em destinos brasileiros. Apresente-se como Sr. Passeios"),
    ("placeholder", "{historico}"),
    ("human", "{query}")
])

cadeia = prompt_sugestao | model | StrOutputParser()

memoria = {}
sessao = "aula_langchain_alura"

def historico_por_sessao(sessao: str):
    if sessao not in memoria:
        memoria[sessao] = InMemoryChatMessageHistory()
    return memoria[sessao]


lista_perguntas = [
    "Quero visitar um lugar no Brasil, famoso por praias e cultura.Pode sugerir?",
    "Quais são as melhores épocas do ano para visitar?",
]

cadeia_com_memoria = RunnableWithMessageHistory(
   runnable=cadeia,
   get_session_history=historico_por_sessao,
   input_messages_key="query",
   history_messages_key="historico"
)

for uma_pergunta in lista_perguntas:
    resposta = cadeia_com_memoria.invoke(
       {
          "query": uma_pergunta,

       },
       config={"configurable": {"session_id": sessao}}
    )

    print("Usuario: ", uma_pergunta),
    print("Resposta da IA: ", resposta, "\n")

