import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

# Dataset for training/validation
class LFBKTDataset(Dataset):
    def __init__(self, df, seq_len=100):
        self.samples = []
        for _, user_df in df.groupby("uid"):
            user_df = user_df.sort_values("timestamp")
            for i in range(0, len(user_df), seq_len):
                chunk = user_df.iloc[i:i + seq_len]
                if len(chunk) < 2:
                    continue
                self.samples.append({
                    "uid": chunk["uid"].values,
                    "question_id": chunk["question_id"].values,
                    "concept_id": chunk["concept_id"].values,
                    "difficulty": chunk["question_correct_rate"].values,
                    "response": chunk["response"].values,
                    "ans_time": chunk["timestamp_diff"].values,
                    "hints": chunk["uid_concept_cnt"].values,
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        item = {k: v for k, v in item.items()}
        data = {k: torch.tensor(v, dtype=torch.float if k not in ["question_id", "concept_id"] else torch.long)
                for k, v in item.items()}
        return data, len(item["response"]), None

# Dataset for test set with row_idx tracking
class HistoryBasedTestDataset(Dataset):
    def __init__(self, df, test_row_idx_set, seq_len=100):
        self.samples = []
        self.row_indices = []
        for _, user_df in df.groupby("uid"):
            user_df = user_df.sort_values("timestamp")
            for i in range(0, len(user_df), seq_len):
                chunk = user_df.iloc[i:i + seq_len]
                if len(chunk) < 2:
                    continue
                rows = chunk.index.values
                if not any(r in test_row_idx_set for r in rows):
                    continue
                self.samples.append({
                    "uid": chunk["uid"].values,
                    "question_id": chunk["question_id"].values,
                    "concept_id": chunk["concept_id"].values,
                    "difficulty": chunk["question_correct_rate"].values,
                    "response": chunk["response"].values,
                    "ans_time": chunk["timestamp_diff"].values,
                    "hints": chunk["uid_concept_cnt"].values,
                })
                self.row_indices.append(rows)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        row_idx = self.row_indices[idx]
        item = {k: v for k, v in item.items()}
        data = {k: torch.tensor(v, dtype=torch.float if k not in ["question_id", "concept_id"] else torch.long)
                for k, v in item.items()}
        return data, len(item["response"]), row_idx

def collate_fn(batch):
    max_len = max([l for _, l, _ in batch])
    B = len(batch)
    out = {}
    for k in batch[0][0]:
        dtype = torch.float if k not in ["question_id", "concept_id"] else torch.long
        out[k] = torch.zeros(B, max_len, dtype=dtype)
    mask = torch.zeros(B, max_len)
    rowidx_batch = []
    for i, (data, l, row_idx_seq) in enumerate(batch):
        for k in data:
            out[k][i, :l] = data[k]
        mask[i, :l] = 1
        rowidx_batch.append(row_idx_seq[:l] if row_idx_seq is not None else [None]*l)
    return out, mask, rowidx_batch

class LFBKT(nn.Module):
    def __init__(self, num_q, num_c, dim=128):
        super().__init__()
        self.q_embed = nn.Embedding(num_q, dim)
        self.c_embed = nn.Embedding(num_c, dim)
        self.diff_proj = nn.Linear(1, dim)
        self.beh_proj = nn.Linear(3, dim)
        self.ka_proj = nn.Linear(dim * 2, dim)
        self.absorb_gate = nn.Linear(dim * 3 + 2, dim)
        self.forget_gate = nn.Linear(dim * 2 + 1, dim)
        self.pred_proj = nn.Linear(dim * 3, 1)

    def forward(self, batch, mask):
        B, T = batch["question_id"].shape
        device = batch["question_id"].device
        q_embed = self.q_embed(batch["question_id"])
        c_embed = self.c_embed(batch["concept_id"])
        d_embed = self.diff_proj(batch["difficulty"].unsqueeze(-1))
        beh = self.beh_proj(torch.stack([batch["response"], batch["ans_time"], batch["hints"]], dim=-1))
        skill = q_embed + c_embed + d_embed + beh
        knowledge = torch.zeros(B, self.q_embed.embedding_dim, device=device)
        preds = []
        for t in range(T):
            st_prev = knowledge
            ka = torch.tanh(self.ka_proj(torch.cat([skill[:, t], st_prev], dim=-1)))
            ka = (ka + 1) / 2
            absorb = torch.sigmoid(self.absorb_gate(torch.cat([skill[:, t], st_prev, ka, batch["response"][:, t:t+1], batch["ans_time"][:, t:t+1]], dim=-1)))
            knowledge = knowledge + absorb * ka
            forget = torch.sigmoid(self.forget_gate(torch.cat([knowledge, st_prev, batch["ans_time"][:, t:t+1]], dim=-1)))
            knowledge = forget * knowledge
            pred = torch.sigmoid(self.pred_proj(torch.cat([q_embed[:, t], d_embed[:, t], knowledge], dim=-1))).squeeze(-1)
            preds.append(pred)
        preds = torch.stack(preds, dim=1) * mask
        return preds

# preprocess
train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")
test_df["row_idx"] = range(len(test_df))

le_q = LabelEncoder().fit(train_df["question_id"])
le_c = LabelEncoder().fit(train_df["concept_id"])
qid2idx = {v: i for i, v in enumerate(le_q.classes_)}
cid2idx = {v: i for i, v in enumerate(le_c.classes_)}
UNK_Q, UNK_C = len(le_q.classes_), len(le_c.classes_)

for df in [train_df, test_df]:
    df["question_id"] = df["question_id"].map(lambda x: qid2idx.get(x, UNK_Q))
    df["concept_id"] = df["concept_id"].map(lambda x: cid2idx.get(x, UNK_C))

q_stats = train_df.groupby("question_id")["response"].mean().reset_index()
q_stats.columns = ["question_id", "question_correct_rate"]
for df in [train_df, test_df]:
    df["timestamp_diff"] = df.groupby("uid")["timestamp"].diff().fillna(0)
    df["uid_concept_cnt"] = df.groupby(["uid", "concept_id"]).cumcount()
train_df = train_df.merge(q_stats, on="question_id", how="left")
test_df = test_df.merge(q_stats, on="question_id", how="left").fillna(0.5)

full_df = pd.concat([train_df, test_df], ignore_index=True)
full_df.sort_values(["uid", "timestamp"], inplace=True)

# train
num_q, num_c = UNK_Q + 1, UNK_C + 1
train_part, val_part = train_test_split(train_df, test_size=0.2, random_state=42)
train_loader = DataLoader(LFBKTDataset(train_part), batch_size=32, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(LFBKTDataset(val_part), batch_size=32, shuffle=False, collate_fn=collate_fn)

model = LFBKT(num_q, num_c).cuda()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
bce = nn.BCELoss()

for epoch in range(1):
    model.train()
    for batch, mask, _ in tqdm(train_loader, desc=f"Epoch {epoch}"):
        batch = {k: v.cuda() for k, v in batch.items()}
        mask = mask.cuda()
        pred = model(batch, mask)
        loss = bce(pred[mask == 1], batch["response"][mask == 1])
        opt.zero_grad(); loss.backward(); opt.step()

    model.eval()
    all_p, all_t = [], []
    with torch.no_grad():
        for batch, mask, _ in val_loader:
            batch = {k: v.cuda() for k, v in batch.items()}
            mask = mask.cuda()
            pred = model(batch, mask).cpu()
            all_p += [pred[i, :int(mask[i].sum())] for i in range(pred.size(0))]
            all_t += [batch["response"][i, :int(mask[i].sum())].cpu() for i in range(pred.size(0))]
    print("Validation AUC:", roc_auc_score(torch.cat(all_t), torch.cat(all_p)))

# ===== 測試集預測（用 row_idx 精準對齊）=====
test_row_idx_set = set(test_df["row_idx"])
test_set = HistoryBasedTestDataset(full_df, test_row_idx_set)
test_loader = DataLoader(test_set, batch_size=512, shuffle=False, collate_fn=collate_fn)

model.eval()
rowidx_to_pred = {}
with torch.no_grad():
    for batch, mask, row_idx_batch in tqdm(test_loader, desc="Predicting"):
        batch = {k: v.cuda() for k, v in batch.items()}
        mask = mask.cuda()
        output = model(batch, mask).cpu()
        for i in range(output.shape[0]):
            l = int(mask[i].sum())
            for t in range(l):
                idx = row_idx_batch[i][t]
                if idx in test_df["row_idx"].values:
                    rowidx_to_pred[int(idx)] = output[i, t].item()


preds = [rowidx_to_pred.get(i, 0.5) for i in test_df["row_idx"]]
submission_df = pd.DataFrame({
    "uid": test_df["uid"],
    "response": preds  
})
submission_df.to_csv("submission.csv", index=False)
print("Saved submission.csv with correct row alignment")
