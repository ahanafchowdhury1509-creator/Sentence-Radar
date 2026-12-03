import numpy as np
import re
DOCS = [
    "How do I reset my password",
    "I forgot my password and cannot log in",
    "Change the email on my account",
    "The app crashes when I open the camera",
    "Camera does not work after the update",
    "How do I delete my account",
    "Refund for a cancelled order",
    "My order arrived late and the box was damaged",
    "Where is my order",
    "Cancel my order and give me a refund",
    "How do I change my phone number",
    "How do I track my parcel",
    "How do I contact support",
]

def tokenize(text):
    return re.findall(r"[a-z]+",text.lower())
def build_vocab(docs):
    words=sorted({w for d in docs for w in tokenize(d)})
    return {w:i for i,w in enumerate(words)}
def count_mat(docs,vocab):
    mat=np.zeros((len(docs),len(vocab)))
    for r,d in enumerate(docs):
        for w in tokenize(d):
             if w in vocab:
                  mat[r,vocab[w]]+=1
    return mat
def IDF(count):
    df=(count>0).sum(axis=0)
    return np.log((1+len(count))/(1+df))+1

def Normalize(m):
    norms=np.linalg.norm(m,axis=1,keepdims=1)
    norms[norms==0]=1
    return m/norms

class Index:
    def __init__(self,docs,use_idf=True):
        self.docs=docs
        self.vocab=build_vocab(docs)
        counts=count_mat(docs,self.vocab)
        self.idf=IDF(counts) if use_idf else np.ones(len(self.vocab))
        self.mat=Normalize(counts*self.idf)
    def search(self,query,k=3):
        q=Normalize((count_mat([query],self.vocab))*(self.idf))[0]
        scores=self.mat @ q
        top=np.argsort(-scores,kind="stable")[:k]
        return [(float(scores[i]),self.docs[i]) for i in top]
