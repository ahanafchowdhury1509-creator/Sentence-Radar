from Sentence import DOCS,Index,build_vocab,tokenize,count_mat,Normalize
tok=tokenize("Hello,Is everything allright?")
print("tokens are: ",tok)
voc=build_vocab(DOCS)
counts=count_mat(DOCS,voc)
print(counts.shape)
for use_idf in (False,True):
    index=Index(DOCS,use_idf=use_idf)
    print(f"\n{"Tf-IDF" if use_idf else 'plain_counts'}")
    for query in ["Are you doing good Nimu","Ok everything is going good","Ok,All done"]:
           print(f"querry: {query!r}")
           for score,doc in index.search(query,k=2):
                 print(f"{score:.3f} {doc}")