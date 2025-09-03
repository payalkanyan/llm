import argparse
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFacePipeline
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline
from dotenv import load_dotenv
from langchain.chains import LLMChain
from langchain.prompts import ChatPromptTemplate
import json

load_dotenv()

DATA_PATH = "data/book.md"
OUTPUT_FILE = "finetuning_data.json"

def generate_question(text_chunk, llm):
    question_prompt_template = """
    Generate a concise question based on the following context:
    Context: {context}
    Question:
    """
    question_prompt = ChatPromptTemplate.from_template(question_prompt_template)
    question_chain = LLMChain(prompt=question_prompt, llm=llm)
    response = question_chain.run({"context": text_chunk})
    return response.strip()

def generate_answer(question, context, llm):
    answer_prompt_template = """
    Answer the following question based only on the provided context.
    Question: {question}
    Context: {context}
    Answer:
    """
    answer_prompt = ChatPromptTemplate.from_template(answer_prompt_template)
    answer_chain = LLMChain(prompt=answer_prompt, llm=llm)
    response = answer_chain.run({"question": question, "context": context})
    return response.strip()

def main():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        book_content = f.read()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_text(book_content)

    model_name = "google/flan-t5-small"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    pipe = pipeline("text2text-generation", model=model, tokenizer=tokenizer)
    llm = HuggingFacePipeline(pipeline=pipe)

    qa_data = []
    for i, chunk in enumerate(chunks):
        print(f"Processing chunk {i+1}/{len(chunks)}")
        question = generate_question(chunk, llm)
        if question:
            answer = generate_answer(question, chunk, llm)
            if answer:
                qa_data.append({"question": question, "answer": answer, "context": chunk})
    
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(qa_data, f, indent=4)
    
    print(f"Generated {len(qa_data)} QA pairs and saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
