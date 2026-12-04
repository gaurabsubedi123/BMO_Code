"""Two xAI Grok models on the biomarker task, run exactly like the Claude models.

Same 'direct' prompt (selected for Qwen2.5-7B-Instruct, read from notebook 06's source so the
text cannot drift), same first-word parser (a reply that does not open with yes or no is an
error), same records:
  * all 1,900 annotated outcomes once, plus the 341 held-out outcomes a second time (as in
    claude_zeroshot.py / claude_reasoning.py);
  * the 2,754 outcome lines of the 268 newer trials, model_input column (as in claude_new_trials.py).

Models, mirroring the Claude design (one one-step model, one reasoning model):
  grok-4.20-0309-non-reasoning   max_tokens 50       (Claude one-step setting)
  grok-4.7                       max_tokens 16000    (always reasons; Claude reasoning setting)

    python grok_runs.py pilot          # 20 training outcomes per model; prints cost per call
    python grok_runs.py run [WORKERS]  # every request (default 8 in parallel); resumable, skips answered requests
    python grok_runs.py score          # tables from what has been collected

Every reply is appended to OUT/replies.jsonl as it arrives. Spending is summed from the log across
sessions, and no request is sent once the total would pass BMO_BUDGET_USD (default 30).
Key from XAI_API_KEY or ~/.xai_key.
"""
import json, math, os, re, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RUN = Path(os.environ.get("BMO_RERUN_DIR", REPO.parent.parent / "rerun_results"))
DATA = RUN / "outputs" / "dataset"
NEW = Path(os.environ.get("BMO_NEW_TRIALS_DIR", RUN.parent / "Paper/Nov_13_rewrite/new_trials_test"))
OUT = RUN / "outputs" / "prompt_llm" / "grok"; OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / "replies.jsonl"
MODELS = {"grok-4.20-0309-non-reasoning": 50, "grok-4.7": 16000}
NAMES = {"grok-4.20-0309-non-reasoning": "Grok 4.20", "grok-4.7": "Grok 4.7, reasoning"}
BUDGET = float(os.environ.get("BMO_BUDGET_USD", 30))
WORST = 0.12   # worst case for one request (16k reasoning tokens at $6/M plus input)


def load_prompt():
    src = (REPO / "notebooks" / "_src" / "06_prompt_based_llms.py").read_text()
    start = src.index("TASK = ("); end = src.index("\n}\n", src.index("PROMPT_VARIANTS = {")) + 3
    ns = {}; exec(src[start:end], ns)
    return ns["TASK"], ns["PROMPT_VARIANTS"]["direct"]


TASK, TEMPLATE = load_prompt()
prompt = lambda text: TEMPLATE.format(task=TASK, text=str(text))


def parse(text):
    t = re.sub(r"[^a-z]", " ", (text or "").lower()).split()
    return int(t[0] == "yes") if t and t[0] in ("yes", "no") else -1


def load_data():
    df = pd.read_csv(DATA / "labeled_dataset.csv")
    tr, te = np.load(DATA / "train_idx.npy"), np.load(DATA / "test_idx.npy")
    assert len(df) == 1900 and len(te) == 341 and not (set(df.NCTId.values[tr]) & set(df.NCTId.values[te]))
    df["text"] = df["clean_freeform"].fillna("")
    return df, tr, te


def load_new():
    d = pd.read_csv(NEW / "outcomes_all_scored.csv", dtype={"line_no": str})
    assert len(d) == 2754 and d.model_input.notna().all()
    return d


def key():
    k = os.environ.get("XAI_API_KEY") or (Path.home() / ".xai_key").read_text().strip()
    return k


def call(model, text, k):
    body = json.dumps({"model": model, "max_tokens": MODELS[model],
                       "messages": [{"role": "user", "content": prompt(text)}]}).encode()
    for attempt in range(6):
        req = urllib.request.Request("https://api.x.ai/v1/chat/completions", data=body, method="POST",
                                     headers={"Authorization": f"Bearer {k}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                d = json.loads(r.read())
            ch = d["choices"][0]; u = d.get("usage", {})
            txt = (ch["message"].get("content") or "").strip()
            return {"reply": txt, "pred": parse(txt), "stop_reason": ch.get("finish_reason"),
                    "in_tok": u.get("prompt_tokens"), "out_tok": u.get("completion_tokens"),
                    "reasoning_tok": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                    "cost": (u.get("cost_in_usd_ticks") or 0) / 1e10, "model_version": d.get("model")}
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < 5:
                time.sleep(2 ** attempt * 3); continue
            raise RuntimeError(f"HTTP {e.code}: {e.read()[:200]!r}")
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < 5: time.sleep(2 ** attempt * 3); continue
            raise


def read_log():
    recs = {}
    if LOG.exists():
        for line in LOG.read_text().splitlines():
            r = json.loads(line)
            if r["result"] == "succeeded" or r["custom_id"] not in recs:
                recs[r["custom_id"]] = r
    return recs


def spent(recs=None):
    if not LOG.exists(): return 0.0
    return sum(json.loads(l).get("cost", 0) or 0 for l in LOG.read_text().splitlines())


def requests():
    df, tr, te = load_data(); new = load_new(); out = []
    for m in MODELS:
        out += [(f"{m}__run1__{r}", m, df.text[r]) for r in range(len(df))]
        out += [(f"{m}__run2__{r}", m, df.text[r]) for r in te]
        out += [(f"{m}__outcomes__{i}", m, t) for i, t in enumerate(new.model_input)]
    return out


def pilot(n=20):
    df, tr, _ = load_data(); k = key()
    rows = np.random.default_rng(7).choice(tr, n, replace=False)
    out = []
    for m in MODELS:
        with ThreadPoolExecutor(8) as ex:
            futs = {ex.submit(call, m, df.text[r], k): r for r in rows}
            for f in as_completed(futs):
                r = futs[f]; out.append({"model": m, "row": int(r), "y": int(df.has_biomarker[r]), **f.result()})
    p = pd.DataFrame(out); p.to_csv(OUT / "pilot.csv", index=False)
    for m, g in p.groupby("model", sort=False):
        ok = g.pred >= 0
        print(f"{m:30s} parsed {ok.sum()}/{len(g)} correct {(g.pred == g.y).sum()}/{len(g)}  "
              f"in {g.in_tok.mean():.0f} out {g.out_tok.mean():.0f} reasoning {g.reasoning_tok.fillna(0).mean():.0f}  "
              f"${g.cost.mean():.5f}/call  -> full run ~${g.cost.mean() * 4995:.2f}")
        for _, x in g[~ok].iterrows():
            print(f"   unparsed row {x.row}: {x.reply[:80]!r} ({x.stop_reason})")


def run(workers=8):
    k = key(); recs = read_log()
    todo = [q for q in requests() if recs.get(q[0], {}).get("result") != "succeeded"]
    total = spent(); print(f"{len(todo)} requests to send; spent so far ${total:.2f}; budget ${BUDGET:.2f}")
    done = 0
    with open(LOG, "a") as log, ThreadPoolExecutor(workers) as ex:
        it = iter(todo); futs = {}
        def submit():
            nonlocal total
            for cid, m, text in it:
                if total + WORST * (len(futs) + 1) > BUDGET:
                    print("budget reached; stopping"); return False
                futs[ex.submit(call, m, text, k)] = cid; return True
            return False
        for _ in range(workers): submit()
        while futs:
            f = next(as_completed(futs)); cid = futs.pop(f)
            try: rec = {"custom_id": cid, "result": "succeeded", **f.result()}
            except Exception as e: rec = {"custom_id": cid, "result": "errored", "error": f"{type(e).__name__}: {e}", "cost": 0}
            log.write(json.dumps(rec) + "\n"); log.flush()
            total += rec.get("cost", 0) or 0; done += 1
            if done % 250 == 0: print(f"  {done}/{len(todo)} done, ${total:.2f}", flush=True)
            submit()
    print(f"finished: {done} answered this session, total spent ${total:.2f}")


def score():
    df, tr, te = load_data(); y = df.has_biomarker.values.astype(int); recs = read_log(); rows = []
    for m in MODELS:
        p1 = np.array([recs.get(f"{m}__run1__{r}", {}).get("pred", np.nan) for r in range(len(df))], float)
        p2 = np.array([recs.get(f"{m}__run2__{r}", {}).get("pred", np.nan) for r in te], float)
        assert not np.isnan(p1).any() and not np.isnan(p2).any(), f"{m}: incomplete"
        wrong = lambda p, yy: (p < 0) | (p != yy)
        fn = lambda idx: int(((y[idx] == 1) & wrong(p1[idx], y[idx])).sum())
        fp = lambda idx: int(((y[idx] == 0) & wrong(p1[idx], y[idx])).sum())
        allr = np.arange(len(df))
        rows.append({"system": NAMES[m], "model": m,
                     "test_fn": fn(te), "test_fp": fp(te), "test_flagged": int(((p1[te] == 1) | ((p1[te] < 0) & (y[te] == 0))).sum()),
                     "test_unparsed": int((p1[te] < 0).sum()),
                     "all_fn": fn(allr), "all_fp": fp(allr), "all_unparsed": int((p1 < 0).sum()),
                     "run_agreement": float((p1[te] == p2).mean())})
    s = pd.DataFrame(rows); s.to_csv(OUT / "grok_summary.csv", index=False); print(s.to_string(index=False))
    # per-record held-out predictions (unparsed = wrong), for McNemar against the other systems
    tp = pd.DataFrame({"row": te, "y_true": y[te]})
    for m in MODELS:
        p = np.array([recs[f"{m}__run1__{r}"]["pred"] for r in te])
        tp[NAMES[m]] = np.where(p < 0, 1 - y[te], p)
    tp.to_csv(OUT / "test_predictions.csv", index=False)
    # newer-trial replies in the format scripts/new_trials_2026_11_14/add_claude.py reads
    with open(OUT / "new_trials_replies.jsonl", "w") as f:
        for cid, r in recs.items():
            if "__outcomes__" in cid: f.write(json.dumps(r) + "\n")
    print(f"spent ${spent():.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "run" and len(sys.argv) > 2:
        run(int(sys.argv[2]))
    else:
        {"pilot": pilot, "run": run, "score": score}[sys.argv[1]]()
