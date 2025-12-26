
import pandas as pd
import numpy as np
import json
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from category_encoders import TargetEncoder
from tqdm import tqdm


train = pd.read_csv("data/train.csv")
test  = pd.read_csv("data/test.csv")

def add_stats(tr, te, key, prefix):
    stats = tr.groupby(key)["response"].agg(["mean", "count"]).reset_index()
    stats.columns = [key, f"{prefix}_correct_rate", f"{prefix}_answer_count"]
    return tr.merge(stats, on=key, how="left"), te.merge(stats, on=key, how="left")

train, test = add_stats(train, test, "uid",        "user")
train, test = add_stats(train, test, "question_id","question")
train, test = add_stats(train, test, "concept_id", "concept")


train["timestamp_diff"] = train.groupby("uid")["timestamp"].diff().fillna(0)
test ["timestamp_diff"] = test .groupby("uid")["timestamp"].diff().fillna(0)

k = 20
train["is_train"] = 1
test ["is_train"] = 0
df_all = pd.concat([train, test], ignore_index=True).sort_values(["uid", "timestamp"])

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

train = df_all[df_all["is_train"]==1].drop(columns="is_train").reset_index(drop=True)
test  = df_all[df_all["is_train"]==0].drop(columns="is_train").reset_index(drop=True)

kf = KFold(n_splits=5, shuffle=True, random_state=42)
train["uid_te"] = np.nan
test["uid_te"]  = 0
te_encoder = TargetEncoder(cols=["uid"], smoothing=10)

for tr_idx, val_idx in kf.split(train):
    te_encoder.fit(train.loc[tr_idx, ["uid"]], train.loc[tr_idx, "response"])
    train.loc[val_idx, "uid_te"] = te_encoder.transform(
        train.loc[val_idx, ["uid"]]
    ).values.ravel()
    test["uid_te"] += te_encoder.transform(test[["uid"]]).values.ravel() / kf.n_splits


global_mean = train["response"].mean()
train["uid_te"].fillna(global_mean, inplace=True)
test ["uid_te"].fillna(global_mean, inplace=True)


features = [
    "question_id", "concept_id",
    "user_correct_rate", "user_answer_count",
    "question_correct_rate", "question_answer_count",
    "concept_correct_rate", "concept_answer_count",
    "timestamp", "timestamp_diff",
    f"user_recent_acc_k{k}", f"user_recent_cnt_k{k}",
    "uid_concept_acc", "uid_concept_cnt",
    "uid_te",
]

train.fillna(-1, inplace=True)
test .fillna(-1, inplace=True)

cat_cols = ["question_id", "concept_id"]

for col in cat_cols:
    train[col] = train[col].astype("category")
    test [col] = test [col].astype("category")


train[features] = train[features].apply(pd.to_numeric, errors="coerce")
test [features] = test [features].apply(pd.to_numeric, errors="coerce")

N_BAGS = 5
test_rank_sum = np.zeros(len(test))

for seed in tqdm(range(N_BAGS), desc="Bagging"):
    X_tr, X_val, y_tr, y_val = train_test_split(
        train[features], train["response"],
        test_size=0.2, random_state=seed, stratify=train["response"]
    )

    model = LGBMClassifier(
        objective="binary",
        boosting_type="gbdt",
        learning_rate=0.002,
        n_estimators=8000,
        num_leaves=255,
        feature_fraction=0.8,
        random_state=seed,
        verbose=-1,
    )

    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        eval_metric="auc",
        callbacks=[early_stopping(200), log_evaluation(200)],
        categorical_feature=cat_cols,
    )

    val_auc = roc_auc_score(y_val, model.predict_proba(X_val)[:,1])
    print(f"[seed {seed}] Val AUC = {val_auc:.4f}")

    test_preds = model.predict_proba(test[features])[:,1]
    test_rank_sum += pd.Series(test_preds).rank(pct=True).values


test_final = test_rank_sum / N_BAGS

pd.DataFrame({"uid": test["uid"], "response": test_final}) \
  .to_csv("submission.csv", index=False)
print("Saved submission.csv")
