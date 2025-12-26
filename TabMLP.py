import sys
import subprocess
import os

def install_package(pkg):
    print(f"Installing {pkg}...")
    try:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', pkg])
        print(f"Successfully installed {pkg}")
    except subprocess.CalledProcessError as e:
        print(f"Error installing {pkg}: {e}")
        sys.exit(1)


REQUIRED = [
    'numpy',
    'pandas',
    'scikit-learn',
    'torch',
    'tqdm',
    'transformers'
]

print("Checking and installing required packages...")
for pkg in REQUIRED:
    install_package(pkg)

import pandas as pd
import numpy as np
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tqdm import tqdm



device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
print(f"Train shape: {train.shape}, Test shape: {test.shape}")


def add_stats(tr, te, key, prefix):
    stats = tr.groupby(key)["response"].agg(["mean", "count", "sum", "std"]).reset_index()
    stats.columns = [key, f"{prefix}_correct_rate", f"{prefix}_answer_count", 
                    f"{prefix}_correct_sum", f"{prefix}_answer_std"]
    return tr.merge(stats, on=key, how="left"), te.merge(stats, on=key, how="left")


train, test = add_stats(train, test, "uid", "user")
train, test = add_stats(train, test, "question_id", "question")
train, test = add_stats(train, test, "concept_id", "concept")


train["timestamp_diff"] = train.groupby("uid")["timestamp"].diff().fillna(0)
test["timestamp_diff"] = test.groupby("uid")["timestamp"].diff().fillna(0)


train["hour"] = pd.to_datetime(train["timestamp"], unit='ms').dt.hour
test["hour"] = pd.to_datetime(test["timestamp"], unit='ms').dt.hour


train["day"] = pd.to_datetime(train["timestamp"], unit='ms').dt.dayofweek
test["day"] = pd.to_datetime(test["timestamp"], unit='ms').dt.dayofweek


train["is_train"] = 1
test["is_train"] = 0
df_all = pd.concat([train, test], ignore_index=True).sort_values(["uid", "timestamp"])


window_sizes = [5, 15, 25, 50]
for k in window_sizes:
    df_all[f"user_recent_acc_k{k}"] = (
        df_all.groupby("uid")["response"]
              .apply(lambda s: s.shift().rolling(k, 1).mean())
              .reset_index(level=0, drop=True)
    )
    df_all[f"user_recent_cnt_k{k}"] = (
        df_all.groupby("uid").cumcount().clip(upper=k).astype("int16")
    )


df_all["uid_concept_acc"] = (
    df_all.groupby(["uid", "concept_id"])["response"]
          .apply(lambda s: s.shift().expanding().mean())
          .reset_index(level=[0,1], drop=True)
)
df_all["uid_concept_cnt"] = df_all.groupby(["uid", "concept_id"]).cumcount()


df_all["uid_question_acc"] = (
    df_all.groupby(["uid", "question_id"])["response"]
          .apply(lambda s: s.shift().expanding().mean())
          .reset_index(level=[0,1], drop=True)
)
df_all["uid_question_cnt"] = df_all.groupby(["uid", "question_id"]).cumcount()


for window in [10, 20]:
    df_all[f'user_correct_last{window}'] = df_all.groupby('uid')['response'].transform(
        lambda x: x.shift(1).rolling(window).sum())
    df_all[f'user_attempts_last{window}'] = df_all.groupby('uid')['response'].transform(
        lambda x: x.shift(1).rolling(window).count())
    df_all[f'user_accuracy_last{window}'] = df_all[f'user_correct_last{window}'] / df_all[f'user_attempts_last{window}']


train = df_all[df_all["is_train"]==1].drop(columns="is_train").reset_index(drop=True)
test = df_all[df_all["is_train"]==0].drop(columns="is_train").reset_index(drop=True)


label_encoders = {}
cat_cols = ["uid", "question_id", "concept_id"]
for col in cat_cols:
    le = LabelEncoder()
    le.fit(list(train[col].unique()) + list(test[col].unique()))
    train[f"{col}_enc"] = le.transform(train[col])
    test[f"{col}_enc"] = le.transform(test[col])
    label_encoders[col] = le


train.fillna(-1, inplace=True)
test.fillna(-1, inplace=True)


features = [
    "uid_enc", "question_id_enc", "concept_id_enc",
    "user_correct_rate", "user_answer_count", "user_correct_sum", "user_answer_std",
    "question_correct_rate", "question_answer_count", "question_correct_sum", "question_answer_std",
    "concept_correct_rate", "concept_answer_count", "concept_correct_sum", "concept_answer_std",
    "timestamp_diff", "hour", "day"
]


for k in window_sizes:
    features.append(f"user_recent_acc_k{k}")
    features.append(f"user_recent_cnt_k{k}")

features.extend([
    "uid_concept_acc", "uid_concept_cnt", 
    "uid_question_acc", "uid_question_cnt"
])

for window in [10, 20]:
    features.extend([
        f'user_correct_last{window}', 
        f'user_attempts_last{window}', 
        f'user_accuracy_last{window}'
    ])


scaler = StandardScaler()
train_features = scaler.fit_transform(train[features].astype(float))
test_features = scaler.transform(test[features].astype(float))

print(f"Feature count: {len(features)}")


class KnowledgeTracingDataset(Dataset):
    def __init__(self, features, labels=None):
        self.features = torch.tensor(features, dtype=torch.float32)
        if labels is not None:
            self.labels = torch.tensor(labels, dtype=torch.float32)
        else:
            self.labels = None
            
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        if self.labels is not None:
            return self.features[idx], self.labels[idx]
        else:
            return self.features[idx]



class DeepKnowledgeTracer(nn.Module):
    def __init__(self, input_dim, embedding_dims=None, hidden_dims=[256, 128]):
        super(DeepKnowledgeTracer, self).__init__()
        
        self.embedding_dims = embedding_dims
        self.embeddings = nn.ModuleList()
        

        if embedding_dims:
            for vocab_size, embed_dim in embedding_dims:
                self.embeddings.append(nn.Embedding(vocab_size, embed_dim))
            
            embedding_total_dim = sum(dim for _, dim in embedding_dims)
            self.input_dim = input_dim - len(embedding_dims) + embedding_total_dim
        else:
            self.input_dim = input_dim
        

        self.bn_input = nn.BatchNorm1d(self.input_dim)
        

        layers = []
        prev_dim = self.input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.Dropout(0.3))
            prev_dim = hidden_dim
            
        self.mlp = nn.Sequential(*layers)
        self.output = nn.Linear(prev_dim, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        if self.embedding_dims:

            embedded_features = []
            col_idx = 0
            
            for i, (_, _) in enumerate(self.embedding_dims):
                cat_col = x[:, col_idx].long()
                embedded = self.embeddings[i](cat_col)
                embedded_features.append(embedded)
                col_idx += 1
                

            numerical_features = x[:, col_idx:]
            
            
            all_embedded = torch.cat([emb for emb in embedded_features], dim=1)
            x = torch.cat([all_embedded, numerical_features], dim=1)
            

        x = self.bn_input(x)
        

        x = self.mlp(x)
        

        x = self.output(x)
        return self.sigmoid(x).squeeze()


def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, device, num_epochs=5, patience=3):
    best_val_auc = 0
    patience_counter = 0
    best_model_state = None
    prev_val_loss = float('inf')
    
    for epoch in range(num_epochs):

        model.train()
        train_loss = 0.0
        
        for features, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            features, labels = features.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        

        model.eval()
        val_preds = []
        val_labels = []
        val_loss = 0.0
        
        with torch.no_grad():
            for features, labels in val_loader:
                features, labels = features.to(device), labels.to(device)
                outputs = model(features)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                val_preds.extend(outputs.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())
        
        val_loss /= len(val_loader)
        val_auc = roc_auc_score(val_labels, val_preds)
        
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]['lr']

        if old_lr != new_lr:
            print(f"Learning rate reduced from {old_lr} to {new_lr}")
            
        
        
        print(f"Epoch {epoch+1}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val AUC: {val_auc:.4f}")
        

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    model.load_state_dict(best_model_state)
    return model, best_val_auc


def main():

    n_splits = 8
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    test_preds = np.zeros(len(test))
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(train_features, train['response'])):
        print(f"\n==== Fold {fold+1}/{n_splits} ====")
        

        X_train, y_train = train_features[train_idx], train['response'].values[train_idx]
        X_val, y_val = train_features[val_idx], train['response'].values[val_idx]
        

        train_dataset = KnowledgeTracingDataset(X_train, y_train)
        val_dataset = KnowledgeTracingDataset(X_val, y_val)
        test_dataset = KnowledgeTracingDataset(test_features)
        
        train_loader = DataLoader(train_dataset, batch_size=1024, shuffle=True, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=1024, shuffle=False, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=1024, shuffle=False, pin_memory=True)
        

        input_dim = X_train.shape[1]
        model = DeepKnowledgeTracer(input_dim, hidden_dims=[256, 128, 64]).to(device)
        

        criterion = nn.BCELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=2)
        

        model, val_auc = train_model(
            model, train_loader, val_loader, criterion, optimizer, scheduler, device, 
            num_epochs=15, patience=3
        )
        
        print(f"Fold {fold+1} - Final validation AUC: {val_auc:.4f}")
        

        model.eval()
        fold_preds = []
        
        with torch.no_grad():
            for features in test_loader:
                features = features.to(device)
                outputs = model(features)
                fold_preds.extend(outputs.cpu().numpy())
        
        test_preds += np.array(fold_preds) / n_splits
    

    submission = pd.DataFrame({"uid": test["uid"], "response": test_preds})
    submission.to_csv("submission.csv", index=False)
    print("\nSaved submission.csv")


if __name__ == "__main__":
    main()
