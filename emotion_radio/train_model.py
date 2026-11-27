import pandas as pd
import jieba
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
import joblib

# 1. 读取数据
print("正在读取数据...")
df = pd.read_csv("data/train.csv")

# 2. 把“恐惧”映射成“焦虑”，方便后面界面展示
df['label_cn'] = df['label_cn'].replace('恐惧', '焦虑')

# 3. 中文分词（因为机器看不懂一整句话，要切成词）
print("正在进行中文分词，可能需要几十秒，请稍等...")
def cut(text):
    # 简单处理一下，防止空数据报错
    return " ".join(jieba.cut(str(text)))

df["cut_text"] = df["text"].apply(cut)

# 4. 划分训练集（80%）和测试集（20%）
X_train, X_test, y_train, y_test = train_test_split(
    df["cut_text"], df["label_cn"], test_size=0.2, random_state=42, stratify=df["label_cn"]
)

# 5. 提取特征 (TF-IDF)
print("正在提取文本特征...")
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 6. 训练逻辑回归模型
print("正在训练模型...")
model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train_vec, y_train)

# 7. 查看模型效果
print("\n===== 模型训练完成！测试集评估结果 =====")
print(classification_report(y_test, model.predict(X_test_vec)))

# 8. 保存模型（把大脑存到硬盘上）
joblib.dump(vectorizer, "models/tfidf.joblib")
joblib.dump(model, "models/classifier.joblib")
print("模型已成功保存到 models/ 文件夹！")