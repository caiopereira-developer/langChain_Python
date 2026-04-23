from langchain_google_genai import GoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.globals import set_debug
from pydantic import Field, BaseModel
from dotenv import load_dotenv
import os

set_debug(True)


load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

if api_key is None:
    raise ValueError("A chave da API não foi definida no .env")

print("Chave carregada com sucesso!\n--------------------------------")

class Destino(BaseModel):
    cidade: str = Field(..., description="A cidade sugerida para a viagem")
    motivo: str = Field(..., description="O motivo pelo qual é interessante a cidade foi sugerida")

class Restaurante(BaseModel):
    cidade : str = Field(..., description="A cidade sugerida para a viagem")
    Restaurante: str = Field(..., description="O restaurante sugerido para a viagem")

parsel_destino = JsonOutputParser(pydantic_object=Destino)    
parsel_restaurante = JsonOutputParser(pydantic_object=Restaurante)



prompt_cidade = PromptTemplate(
       template="""
            Sugira uma cidade dado o meu interesse por {interesse}.
            {format_outputs}
            """,
            input_variables=["interesse"],
            partial_variables={'format_outputs': parsel_destino.get_format_instructions()}

)


prompt_restaurante = PromptTemplate(
       template="""
            Sugira restaurantes populares entre locais em {cidade}.
            {format_outputs}
            """,
            partial_variables={'format_outputs': parsel_restaurante.get_format_instructions()}

)



prompt_cultural = PromptTemplate(
    template="Sugira atrações culturais em {cidade}.",
)

modelo = GoogleGenerativeAI(
    google_api_key=api_key,
    model="gemini-2.5-flash",
    temperature=0.7
)



cadeia_1 = prompt_cidade | modelo | parsel_destino
cadeia_2 = prompt_restaurante | modelo | parsel_restaurante
cadeia_3 = prompt_cultural | modelo | StrOutputParser()

cadeia = (cadeia_1 | cadeia_2 | cadeia_3)

resposta = cadeia.invoke(
    {
        "interesse": "parques temáticos no Brasil"
    }
)
print(resposta)