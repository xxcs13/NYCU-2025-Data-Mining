# step1_prompt_generator.py
import pandas as pd

# 載入資料
train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

# 建立 uid -> (q,r) 歷史表
user_histories = train_df.groupby("uid").apply(lambda x: list(zip(x["question_id"], x["response"]))).to_dict()

# 建立測試集 prompt
test_prompts = []
for _, row in test_df.iterrows():
    uid = row["uid"]
    qid = row["question_id"]
    history = user_histories.get(uid, [])

    prompt = "students answer history："
    for q, r in history:
        prompt += f" Q{q} ({'correct' if r == 1 else 'wrong'}),"
    prompt = prompt.rstrip(",") + f"\nplease predict students answers Q{qid} result"

    test_prompts.append({"uid": uid, "question_id": qid, "prompt": prompt})

# 儲存成 DataFrame
prompt_df = pd.DataFrame(test_prompts)
prompt_df.to_csv("llm_kt_prompts.csv", index=False)
print("已儲存 llm_kt_prompts.csv")


from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

model_id = "meta-llama/Llama-2-7b-chat-hf"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).to(device)
def get_prediction(prompt, max_new_tokens=10):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    output = model.generate(**inputs, max_new_tokens=max_new_tokens)
    decoded = tokenizer.decode(output[0], skip_special_tokens=True)
    return decoded
def extract_prob_from_output(output_text):
    if "correct" in output_text.lower():
        return 1.0
    elif "wrong" in output_text.lower():
        return 0.0
    else:
        return 0.5  
import pandas as pd
from tqdm import tqdm

prompt_df = pd.read_csv("llm_kt_prompts.csv")
preds = []

for _, row in tqdm(prompt_df.iterrows(), total=len(prompt_df)):
    prompt = row["prompt"]
    output = get_prediction(prompt)
    prob = extract_prob_from_output(output)
    preds.append(prob)

submission = pd.DataFrame({
    "uid": prompt_df["uid"],
    "response": preds
})
submission.to_csv("submission.csv", index=False)
print("Saved submission.csv")
