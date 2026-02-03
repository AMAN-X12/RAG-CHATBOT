from pathlib import Path
from transformers import DPRContextEncoder , DPRContextEncoderTokenizer
from transformers import DPRQuestionEncoder , DPRQuestionEncoderTokenizer
from transformers import AutoTokenizer, AutoModelForCausalLM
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

def generate_ans(question, context):
    # input_For_gpt=question+' '+' '.join(context)
    # input_For_gpt = [q + " " + " ".join(c) for q, c in zip(question,context)]
    f_context=" ".join(context[0])
    input_For_gpt = f"Context: {f_context}\n\nQuestion: {question}\n\nAnswer:"
    inputs = tokenizer(input_For_gpt, return_tensors='pt', max_length= 1024, truncation= True)
    answer_ids=model.generate(inputs['input_ids'],attention_mask=inputs['attention_mask'],no_repeat_ngram_size=2, max_new_tokens= 50 , min_length=40, length_penalty=2.0, num_beams=4, early_stopping=True,pad_token_id=tokenizer.eos_token_id)
    # answer= [tokenizer.decode(ans ,skip_special_tokens= True) for ans in answer_ids]
    full_text = tokenizer.decode(answer_ids[0], skip_special_tokens=True)
    answer = full_text.split("Answer:")[-1].strip()
    return answer

data = "beautyData.txt"
folder= Path('embeddings')
folder.mkdir(exist_ok=True)
embedding_index=folder/"beauty_index.faiss"

paragraphs= readData(data)
# for i,para in enumerate(paragraphs):
#     print(f"{i} paragraph : {para} \n")


if (embedding_index.exists()):
    index= faiss.read_index(str(embedding_index))
else:

    contextTokenizer = DPRContextEncoderTokenizer.from_pretrained('facebook/dpr-ctx_encoder-single-nq-base')
    contextEncoder = DPRContextEncoder.from_pretrained('facebook/dpr-ctx_encoder-single-nq-base')

    tokens = contextTokenizer(paragraphs[:], return_tensors ='pt', padding = True , truncation=True , max_length= 256)
    output = contextEncoder(**tokens)



    embedding_dimensions= 768
    context_embeddings= [output.pooler_output]
    context_np= np.array(torch.cat(context_embeddings).detach().numpy()).astype('float32')


    index =faiss.IndexFlatL2(embedding_dimensions)
    index.add(context_np)


    faiss.write_index(index, str(embedding_index))


# question encoding
question_encoder = DPRQuestionEncoder.from_pretrained('facebook/dpr-question_encoder-single-nq-base')
question_tokenizer = DPRQuestionEncoderTokenizer.from_pretrained('facebook/dpr-question_encoder-single-nq-base')

question = input("input your query... \n")
questions_tokens= question_tokenizer(question,return_tensors='pt')
question_embeddings= question_encoder(**questions_tokens).pooler_output.detach().numpy()


distance, indx= index. search(question_embeddings,k=2)
# for i,idx in enumerate(indx[0]):
#     print(f"{i+1} : Distance : {distance[0][i]}  :  {paragraphs[idx]} /n")


results_contexts= [[paragraphs[idx] for idx in row] for row in indx]
tokenizer= AutoTokenizer.from_pretrained("openai-community/gpt2")
model= AutoModelForCausalLM.from_pretrained("openai-community/gpt2")

model.generation_config.pad_token_id=tokenizer.pad_token_id

answerOfModel=generate_ans(question,results_contexts)
print(f"Ans : {answerOfModel}")
