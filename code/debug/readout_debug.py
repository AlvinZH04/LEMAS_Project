import sys, time, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
import llm, games as G
pol = llm.Policy("/weka/projects/dkhasha1/bzhang90/models/Qwen3-0.6B")
tok, model = pol.tok, pol.model
print("padding_side", tok.padding_side, "pad", tok.pad_token, "dtype", next(model.parameters()).dtype, "attn", model.config._attn_implementation)
A, C = G.test_set()
U1, U2 = G.payoffs(A[:64], C[:64], 0.5)
(o1, x1), _ = llm.views_for(U1, U2)
texts, l0, l1 = llm.build_items(o1, x1, np.random.default_rng(0), (0, 0, 0), "int100")
full = pol.wrap(texts[0])
ids = tok(full, return_tensors="pt").input_ids.to("cuda")
print("last tokens:", [tok.decode([t]) for t in ids[0, -8:].tolist()])
with torch.no_grad():
    out = model(input_ids=ids)
    lp = torch.log_softmax(out.logits[0, -1].float(), -1)
    top = torch.topk(lp, 10)
    print("top next tokens after prefix:", [(tok.decode([i]), round(float(v.exp()), 4)) for v, i in zip(top.values, top.indices)])
    print("letters", l0[0], l1[0], "ids", pol.letter_ids[l0[0]], pol.letter_ids[l1[0]], "p", float(lp[pol.letter_ids[l0[0]]].exp()), float(lp[pol.letter_ids[l1[0]]].exp()))
    g = model.generate(ids, max_new_tokens=12, do_sample=False)
    print("greedy:", repr(tok.decode(g[0, ids.shape[1]:])))
    # batched with padding
    enc = tok([pol.wrap(t) for t in texts[:8]], return_tensors="pt", padding=True).to("cuda")
    print("batch input_ids first row starts with pad?", enc.input_ids[0, :3].tolist(), "mask", enc.attention_mask[:, :3].tolist()[:2])
    o2 = model(**enc, use_cache=False, logits_to_keep=1)
    lp2 = torch.log_softmax(o2.logits[:, -1].float(), -1)
    top2 = torch.topk(lp2[0], 5)
    print("batched top (row0):", [(tok.decode([i]), round(float(v.exp()), 4)) for v, i in zip(top2.values, top2.indices)])
    # timing
    for bs in (64, 256):
        enc = tok([pol.wrap(t) for t in (texts * 4)[:bs]], return_tensors="pt", padding=True).to("cuda")
        torch.cuda.synchronize(); t = time.time()
        for _ in range(3):
            model(**enc, use_cache=False, logits_to_keep=1)
        torch.cuda.synchronize(); print(f"bs={bs} seq={enc.input_ids.shape[1]} fwd {(time.time()-t)/3*1000:.0f} ms")
    t = time.time(); [pol.wrap(x) for x in texts * 4]; print(f"wrap 256: {(time.time()-t)*1000:.0f} ms")
    t = time.time(); tok([pol.wrap(x) for x in texts * 4], return_tensors="pt", padding=True); print(f"wrap+tok 256: {(time.time()-t)*1000:.0f} ms")
