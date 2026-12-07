#!/usr/bin/env python3
"""Encode the frozen prompt ensemble with SigLIP-B/16 text tower; cache to mva_cache."""
import sys, json, hashlib
sys.path.insert(0, "/home/user/SENTINEL-E/mva2027/common")
import numpy as np
import extract_features as ef

P = "/home/user/SENTINEL-E/mva2027/paperB/code/prompts.json"
CACHE = "/home/user/mva_cache/paperB"
raw = open(P, "rb").read()
cfg = json.loads(raw)
prompts = cfg["positive"] + cfg["negative"]
emb = ef.encode_text(prompts, threads=2)
m = ef.get_models(2)
ls = float(m.siglip.logit_scale.exp().item())
lb = float(m.siglip.logit_bias.item())
np.savez(f"{CACHE}/text_emb.npz", emb=emb, n_pos=len(cfg["positive"]), n_neg=len(cfg["negative"]),
         logit_scale=ls, logit_bias=lb, prompts_sha256=hashlib.sha256(raw).hexdigest())
print("text", emb.shape, "logit_scale", ls, "logit_bias", lb, "sha", hashlib.sha256(raw).hexdigest())
