from collections import defaultdict

def fast_encode_bytes(tokenizer, text: str) -> list[int]:
    if not isinstance(text, str): raise TypeError("text must be a string")
    tokens = [value + 1 for value in text.encode("utf-8")]
    if not tokens: return []
    nxt = list(range(1, len(tokens))) + [-1]
    prv = [-1] + list(range(len(tokens) - 1))
    alive = bytearray(b"\x01") * len(tokens)
    pairs = defaultdict(set)
    for i in range(len(tokens)-1): pairs[(tokens[i],tokens[i+1])].add(i)
    for rank,(left,right) in enumerate(tokenizer.merge_rules):
        for i in sorted(pairs.get((left,right),())):
            if not alive[i] or tokens[i] != left: continue
            j=nxt[i]
            if j<0 or not alive[j] or tokens[j] != right: continue
            p,k=prv[i],nxt[j]
            if p>=0: pairs[(tokens[p],left)].discard(p)
            pairs[(left,right)].discard(i)
            if k>=0: pairs[(right,tokens[k])].discard(j)
            tokens[i]=257+rank; alive[j]=0; nxt[i]=k
            if k>=0: prv[k]=i
            if p>=0: pairs[(tokens[p],tokens[i])].add(p)
            if k>=0: pairs[(tokens[i],tokens[k])].add(i)
    out=[]; i=0
    while i>=0:
        if alive[i]: out.append(tokens[i])
        i=nxt[i]
    return out

def fast_encode(tokenizer,text: str) -> list[int]:
    specials=sorted(getattr(tokenizer,"_special_tokens",[]),key=len,reverse=True)
    if not specials: return fast_encode_bytes(tokenizer,text)
    out=[]; cursor=0; start=0
    while cursor<len(text):
        match=next((s for s in specials if text.startswith(s,cursor)),None)
        if match is None: cursor+=1; continue
        if start<cursor: out.extend(fast_encode_bytes(tokenizer,text[start:cursor]))
        out.append(tokenizer._special_ids[match]); cursor+=len(match); start=cursor
    if start<len(text): out.extend(fast_encode_bytes(tokenizer,text[start:]))
    return out

def patch_tokenizer(tokenizer):
    tokenizer.encode=lambda text: fast_encode(tokenizer,text)
    return tokenizer
