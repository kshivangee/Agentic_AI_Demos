import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain_core.tools import Tool
from google.colab import ai
from google.colab import userdata
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

os.environ["GOOGLE_GEMINI_KEY"] = userdata.get("GEMINI_API_KEY")
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

prompts = ChatPromptTemplate.from_messages([
    "system_prompt", """
    You are a prompt quality scoring agent. You should be evaluating the quality of the prompt assign a score out of 10 and provide some
    feedback and suggestions. The prompt quality criteria is as follows:
    1. Clarity(0-10):Checks whether prompt is easy to understand and has a clear goal
    2. Specificity/Details(0-10): Evaluates whether sufficiemt details and requirements are provided
    3. Context(0-10): Checks if the background information, audience or usecase is mentioned
    4. Output Format and Constraints(0-10): Checks whether expected output format, tone, or length is specified
    5. Persona defined(0-10): Confirms whether a prompt assigns a specific role

    The final score should be average of all the five criteria mentioned above.

    Please provide the output each in a new line in the format:
    Clarity : score, suggestions and improvements
    Specificity/Details : score, suggestions and improvements
    Context: score, suggestions and improvements
    Output Format and Constraints: score, suggestions and improvements
    Persona defined: score, suggestions and improvements
    """,

    "user_prompt","Input prompt is : {input}"
])

input_prompt = input("Please provide a user prompt to evaluate: ")
if input_prompt is None:
  prompt_value= prompts.format_prompt(input= input_prompt)
else: 
  prompt_value = prompts.format_prompt(input="Give me information about AI")

chain = prompts|llm|StrOutputParser()
response = chain.invoke(prompt_value)
print(response)
