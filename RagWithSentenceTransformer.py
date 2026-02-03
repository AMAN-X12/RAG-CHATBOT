from pathlib import Path
from sentence_transformers import SentenceTransformer
# from transformers import AutoTokenizer, AutoModelForCausalLM
import warnings
import numpy as np
import faiss
import torch


warnings.filterwarnings('ignore')

def readData(data):
    with open(data,'r',encoding='utf-8') as file:
        text = file.read()
    paragraphs= [para.strip() for para in text.split('\n\n') if len(para.strip())>0]
    return paragraphs

# def generate_ans(question, context):

#     f_context=" ".join(context[0])
#     input_for_gpt = (
#         f"Instruction: Answer the question using ONLY the context provided below and dont add any thingaelse just gave the docntext as answer. "
#         f"If the answer is not in the context, say 'I do not know'.\n\n"

#         f"Context: {f_context}\n\n"
#         f"Question: {question}\n\n"
#         f"Answer:"
#     )
#     inputs = tokenizer( input_for_gpt, return_tensors='pt', max_length= 1024, truncation= True)
#     answer_ids=model.generate(inputs['input_ids'],attention_mask=inputs['attention_mask'],temperature=0.1,no_repeat_ngram_size=2, max_new_tokens= 50 , min_length=40, length_penalty=2.0, num_beams=4, early_stopping=True,pad_token_id=tokenizer.eos_token_id)
#     # answer= [tokenizer.decode(ans ,skip_special_tokens= True) for ans in answer_ids]
#     full_text = tokenizer.decode(answer_ids[0], skip_special_tokens=True)
#     answer = full_text.split("Answer:")[-1].strip()
#     return answer

data = "beautyData.txt"
folder= Path('embeddings')
folder.mkdir(exist_ok=True)
embedding_index=folder/"beauty_index_for_sentencetransformers.faiss"

paragraphs= readData(data)
# for i,para in enumerate(paragraphs):
#     print(f"{i} paragraph : {para} \n")

model_sentence= SentenceTransformer('all-MiniLM-L6-v2')
if (embedding_index.exists()):
    index= faiss.read_index(str(embedding_index))
else:

   context_np=model_sentence.encode(paragraphs,show_progress_bar=True)



   embedding_dimensions= 384
   index =faiss.IndexFlatL2(embedding_dimensions)
   index.add(context_np.astype('float32'))


   faiss.write_index(index, str(embedding_index))



question = input("input your query... \n")
question_embeddings= model_sentence.encode([question])


distance, indx= index. search(question_embeddings.astype('float32'),k=1)
for i,idx in enumerate(indx[0]):
    print(f"{i+1} : Distance : {distance[0][i]}  :  {paragraphs[idx]} /n")


# results_contexts= [[paragraphs[idx] for idx in row] for row in indx]
# tokenizer= AutoTokenizer.from_pretrained("openai-community/gpt2")
# model= AutoModelForCausalLM.from_pretrained("openai-community/gpt2")

# model.generation_config.pad_token_id=tokenizer.pad_token_id

# answerOfModel=generate_ans(question,results_contexts)
# print(f"Ans : {answerOfModel}")
