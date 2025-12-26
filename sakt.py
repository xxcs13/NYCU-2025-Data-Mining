
import argparse
import os
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


SEQ_LEN        = 300    # max history length per student
EMB_DIM        = 128    # embedding dimension for question / response
NUM_HEADS      = 4        # attention heads
NUM_LAYERS     = 2        # transformer decoder layers
DROPOUT        = 0.1
BATCH_SIZE     = 1024
LR             = 1e-3
EPOCHS         = 20
PATIENCE       = 3      
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"

DATA_DIR       = Path("data")            
MODEL_CKPT     = "model.pt"              
SUBMISSION_CSV = "submission.csv"          
class SAKTDataset(Dataset):
    """Construct (history, target_response) pairs for SAKT training / validation."""

    def __init__(self, df: pd.DataFrame, seq_len: int = SEQ_LEN, mode: str = "train"):
        assert mode in {"train", "val"}
        self.seq_len = seq_len
        self.mode = mode
        self.samples: List[Tuple[np.ndarray, np.ndarray]] = []

        for _, u_df in df.groupby("uid"):
            u_df = u_df.sort_values("timestamp")
            qids = u_df["question_enc"].values
            resps = u_df["response"].values
            if len(qids) < 2:
                continue  

            for end_idx in range(1, len(qids)):
                start_idx = max(0, end_idx - seq_len)
                hist_q = qids[start_idx:end_idx]
                hist_r = resps[start_idx:end_idx]
                pad_len = seq_len - len(hist_q)
                hist_q = np.pad(hist_q, (pad_len, 0))
                hist_r = np.pad(hist_r, (pad_len, 0))
                self.samples.append((np.stack([hist_q, hist_r], axis=1), resps[end_idx]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.float32)



class SAKT(nn.Module):
    def __init__(self, n_questions: int, emb_dim: int = EMB_DIM,
                 n_heads: int = NUM_HEADS, n_layers: int = NUM_LAYERS,
                 dropout: float = DROPOUT):
        super().__init__()
        self.q_embed = nn.Embedding(n_questions + 1, emb_dim, padding_idx=0)
        self.r_embed = nn.Embedding(3, emb_dim, padding_idx=0)  
        self.pos_embed = nn.Embedding(SEQ_LEN, emb_dim)

        decoder_layer = nn.TransformerDecoderLayer(d_model=emb_dim, nhead=n_heads,
                                                   dim_feedforward=emb_dim*4, dropout=dropout,
                                                   batch_first=True)
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=n_layers)
        self.out = nn.Linear(emb_dim, 1)

    def forward(self, x):
        q, r = x[:,:,0], x[:,:,1]
        r_shifted = r.clone()
        r_shifted[r_shifted == 1] = 2  

        q_emb = self.q_embed(q)
        r_emb = self.r_embed(r_shifted)
        pos_ids = torch.arange(SEQ_LEN, device=x.device).unsqueeze(0).expand(q.size(0), -1)
        pos_emb = self.pos_embed(pos_ids)

        src = q_emb + r_emb + pos_emb

        seq_mask = torch.triu(torch.ones(SEQ_LEN, SEQ_LEN, device=x.device), diagonal=1).bool()
        out = self.transformer(tgt=src, memory=src, tgt_mask=seq_mask)

        logits = self.out(out).squeeze(-1) 
        last_idx = (r > 0).sum(dim=1) - 1
        preds = logits[torch.arange(logits.size(0), device=x.device), last_idx]
        return preds 



def encode_questions(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
    encoder = LabelEncoder()
    encoder.fit(pd.concat([train_df["question_id"], test_df["question_id"]]))
    train_df["question_enc"] = encoder.transform(train_df["question_id"]) + 1  
    test_df["question_enc"] = encoder.transform(test_df["question_id"]) + 1
    return train_df, test_df, int(train_df["question_enc"].max())



def train_and_validate(train_df: pd.DataFrame):
    uids = train_df["uid"].unique()
    np.random.shuffle(uids)
    split_idx = int(0.9 * len(uids))
    train_uid, val_uid = uids[:split_idx], uids[split_idx:]
    tr_df = train_df[train_df["uid"].isin(train_uid)].reset_index(drop=True)
    vl_df = train_df[train_df["uid"].isin(val_uid)].reset_index(drop=True)

    train_ds = SAKTDataset(tr_df, mode="train")
    val_ds   = SAKTDataset(vl_df, mode="val")
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    model = SAKT(n_questions=N_QUESTIONS).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_auc = 0.0
    patience_left = PATIENCE

    for epoch in range(1, EPOCHS+1):
        model.train()
        total_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}"):
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            preds = model(x)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
        avg_loss = total_loss / len(train_loader.dataset)

        # ----- validation -----
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                preds = torch.sigmoid(model(x))
                all_preds.append(preds.cpu().numpy())
                all_labels.append(y.cpu().numpy())
        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)
        val_auc = roc_auc_score(all_labels, all_preds)
        print(f"[Epoch {epoch}] TrainLoss: {avg_loss:.4f}  ValAUC: {val_auc:.4f}")

        if val_auc > best_auc + 1e-4:
            best_auc = val_auc
            patience_left = PATIENCE
            torch.save(model.state_dict(), MODEL_CKPT)
            print("  Saved new best model.")
        else:
            patience_left -= 1
            if patience_left == 0:
                print("Early stopping triggered.")
                break

    print(f"Best Val AUC = {best_auc:.4f}")



def generate_submission(train_df: pd.DataFrame, test_df: pd.DataFrame, ckpt_path: str):
    model = SAKT(n_questions=N_QUESTIONS).to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()

    history = {uid: [] for uid in pd.concat([train_df["uid"], test_df["uid"]]).unique()}
    for _, row in train_df.sort_values("timestamp").iterrows():
        uid = row.uid
        q_enc = row.question_enc
        r = row.response
        history[uid].append((q_enc, r))
        if len(history[uid]) > SEQ_LEN:
            history[uid].pop(0)

    preds = []
    with torch.no_grad():
        for _, row in tqdm(test_df.sort_values("timestamp").iterrows(), total=len(test_df), desc="Predicting test set"):
            uid = row.uid
            q_enc = row.question_enc
            hist = history[uid].copy()

            q_hist = [h[0] for h in hist]
            r_hist = [h[1] for h in hist]
            if len(q_hist) < SEQ_LEN:
                pad_len = SEQ_LEN - len(q_hist)
                q_hist = [0]*pad_len + q_hist
                r_hist = [0]*pad_len + r_hist
            else:
                q_hist = q_hist[-SEQ_LEN:]
                r_hist = r_hist[-SEQ_LEN:]
            x = torch.tensor(np.stack([q_hist, r_hist], axis=1), dtype=torch.long).unsqueeze(0).to(DEVICE)

            x[0, -1, 0] = q_enc
            pred = torch.sigmoid(model(x)).item()
            preds.append(pred)

            history[uid].append((q_enc, int(pred>0.5)))
            if len(history[uid]) > SEQ_LEN:
                history[uid].pop(0)

    submission = pd.DataFrame({"uid": test_df["uid"], "response": preds})
    submission.to_csv(SUBMISSION_CSV, index=False)
    print(f"Saved submission to {SUBMISSION_CSV}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Train the model and save best checkpoint")
    parser.add_argument("--predict", action="store_true", help="Generate submission.csv using saved checkpoint")
    parser.add_argument("--ckpt", type=str, default=MODEL_CKPT, help="Path to model checkpoint (*.pt)")
    args = parser.parse_args()

    train_file = DATA_DIR / "train.csv"
    test_file  = DATA_DIR / "test.csv"
    if not train_file.exists() or not test_file.exists():
        raise FileNotFoundError("Missing data files under ./data directory. Please prepare train.csv & test.csv")

    train_df = pd.read_csv(train_file)
    test_df  = pd.read_csv(test_file)


    train_df, test_df, N_QUESTIONS = encode_questions(train_df, test_df)

    if args.train:
        train_and_validate(train_df)

    if args.predict:
        if not Path(args.ckpt).exists():
            raise FileNotFoundError(f"Checkpoint {args.ckpt} not found. Train first or specify correct path.")
        generate_submission(train_df, test_df, args.ckpt)

    if not args.train and not args.predict:
        print("Nothing to do. Use --train and/or --predict flags.")
