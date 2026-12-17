"""Stage a local copy of the Delphi training mixture and Paloma validation sets.

Delphi trains on (experiments/references/train_delphi_seeds.py, DATASETS):
  Nemotron-CC (7 quality splits), StarCoderData, ProofPile-2, with sampling weights below,
and evaluates on the 16 Paloma validation sets (plus uncheatable-eval, which is not staged here:
it does not enter eval/paloma/macro_loss, the metric Delphi reports).

We do not need the full corpora: for each training component we take a uniform random sample of
its files (fixed seed) holding at least  weight_share * train_tokens * margin  tokens, so that no
component repeats within a run of up to train_tokens tokens.

Steps (each idempotent):
  plan      choose files, write plan.json and manifest.json under --root
  download  fetch the planned files (8 parallel), skipping complete ones
  cache     build the Levanter caches (train + validation) for the manifest
  report    print staged tokens per component against what a train_tokens run needs

Nemotron-CC comes from data.commoncrawl.org (public). Paloma and StarCoderData are gated on
Hugging Face: accept their terms and `hf auth login` (or set HF_TOKEN / HF_TOKEN_PATH).
"""

import argparse
import gzip
import io
import json
import math
import os
import random
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

# Delphi sampling weights (train_delphi_seeds.DATASETS).
NEMOTRON = {
    "hq_actual": ("quality=high/kind=actual/", 0.91351),
    "hq_synth": ("quality=high/kind=synthetic/", 2.72),
    "medium_high": ("quality=medium-high/", 0.82471),
    "medium": ("quality=medium/", 3.38),
    "medium_low": ("quality=medium-low/", 1.54),
    "low_actual": ("quality=low/kind=actual/", 0.70123),
    "low_synth": ("quality=low/kind=synthetic/", 0.62771),
}
STARCODER_W = 0.25
PROOFPILE_W = 0.055
PALOMA = {  # component name -> HF folder
    "4chan": "4chan_meta_sep",
    "c4_100_domains": "c4_100_domains",
    "c4_en": "c4_en",
    "dolma-v1_5": "dolma-v1_5",
    "dolma_100_programing_languages": "dolma_100_programing_languages",
    "dolma_100_subreddits": "dolma_100_subreddits",
    "falcon-refinedweb": "falcon-refinedweb",
    "gab": "gab",
    "m2d2_s2orc_unsplit": "m2d2_s2orc_unsplit",
    "m2d2_wikipedia_unsplit": "m2d2_wikipedia_unsplit",
    "manosphere_meta_sep": "manosphere_meta_sep",
    "mc4": "mc4",
    "ptb": "ptb",
    "redpajama": "redpajama",
    "twitterAAE_HELM_fixed": "twitterAAE_HELM_fixed",
    "wikitext_103": "wikitext_103",
}
CC = "https://data.commoncrawl.org/"
NEMOTRON_PATHS = CC + "contrib/Nemotron/Nemotron-CC/data-jsonl.paths.gz"
PROOFPILE_REV = "901a927"  # the revision Marin's proofpile_2 source points at

# Rough tokens per compressed byte (Llama-3 tokenizer), used only to size samples; `report` checks.
TOK_PER_BYTE = {"nemotron": 0.56, "starcoder": 1.0, "proofpile": 0.8}


def hf_token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    for p in [os.environ.get("HF_TOKEN_PATH"), os.path.expanduser("~/.cache/huggingface/token")]:
        if p and os.path.exists(p):
            return open(p).read().strip()
    return None


def fetch(url, auth=False):
    headers = {"Authorization": f"Bearer {hf_token()}"} if auth else {}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as r:
        return r.read(), r.headers


def hf_tree(repo, rev):
    items, url = [], f"https://huggingface.co/api/datasets/{repo}/tree/{rev}?recursive=true&limit=1000"
    while url:
        body, headers = fetch(url, auth=True)
        items += [i for i in json.loads(body) if i.get("type") == "file"]
        link = headers.get("Link") or ""
        url = link.split(";")[0].strip("<> ") if 'rel="next"' in link else None
    return items


def sample_until(rng, files, need_bytes, min_files=1):
    """files: list of (url, size_or_None, est_bytes). Uniform order, stop once est_bytes covers need
    and at least min_files are taken (so the sample represents the component's sub-sources)."""
    order = files[:]
    rng.shuffle(order)
    out, tot = [], 0
    for f in order:
        if tot >= need_bytes and len(out) >= min_files:
            break
        out.append(f)
        tot += f[2]
    return out


def plan(args):
    rng = random.Random(args.seed)
    wsum = sum(w for _, w in NEMOTRON.values()) + STARCODER_W + PROOFPILE_W
    need = lambda w: w / wsum * args.train_tokens * args.margin  # tokens
    comps = {}

    paths = gzip.decompress(fetch(NEMOTRON_PATHS)[0]).decode().split()
    for name, (sub, w) in NEMOTRON.items():
        files = [(CC + p, None, 3.6e8) for p in paths if f"/data-jsonl/{sub}" in p]  # ~360 MB files
        pick = sample_until(rng, files, need(w) / TOK_PER_BYTE["nemotron"])
        comps[f"nemotron_cc/{name}"] = dict(weight=w, text_key="text", split="train", files=pick)

    sc = [i for i in hf_tree("bigcode/starcoderdata", "main") if i["path"].endswith(".parquet")]
    files = [(f"https://huggingface.co/datasets/bigcode/starcoderdata/resolve/main/{i['path']}", i["size"], i["size"]) for i in sc]
    comps["starcoderdata"] = dict(
        weight=STARCODER_W, text_key="content", split="train",
        files=sample_until(rng, files, need(STARCODER_W) / TOK_PER_BYTE["starcoder"], min_files=40),
    )

    pp = [i for i in hf_tree("EleutherAI/proof-pile-2", PROOFPILE_REV) if "/train/" in i["path"] and i["path"].endswith(".jsonl.zst")]
    files = [(f"https://huggingface.co/datasets/EleutherAI/proof-pile-2/resolve/{PROOFPILE_REV}/{i['path']}", i["size"], i["size"]) for i in pp]
    comps["proofpile_2"] = dict(
        weight=PROOFPILE_W, text_key="text", split="train",
        files=sample_until(rng, files, need(PROOFPILE_W) / TOK_PER_BYTE["proofpile"], min_files=12),
    )

    pal = hf_tree("allenai/paloma", "main")
    for name, folder in PALOMA.items():
        files = [(f"https://huggingface.co/datasets/allenai/paloma/resolve/main/{i['path']}", i["size"], i["size"])
                 for i in pal if i["path"].startswith(f"{folder}/val/")]
        comps[f"paloma/{name}"] = dict(weight=0.0, text_key="text", split="val", files=sorted(files))

    raw = os.path.join(args.root, "raw")
    manifest, planned = {}, {}
    for name, c in comps.items():
        local = []
        for url, size, _ in c["files"]:
            rel = url.split("/resolve/", 1)[1].split("/", 1)[1] if "huggingface.co" in url else url[len(CC):]
            if "huggingface.co" in url:  # e.g. Paloma's val_09_c#.jsonl.gz: encode for HTTP, no '#' on disk
                base, path = url.split("/resolve/", 1)
                url = base + "/resolve/" + urllib.parse.quote(path, safe="/")
            local.append((url, size, os.path.join(raw, name, rel.replace("#", "_sharp"))))
        planned[name] = dict(weight=c["weight"], files=local)
        manifest[name] = {c["split"]: [p for _, _, p in local], "weight": c["weight"], "text_key": c["text_key"]}
    json.dump(dict(args=vars(args), components=planned), open(os.path.join(args.root, "plan.json"), "w"), indent=1)
    json.dump(manifest, open(os.path.join(args.root, "manifest.json"), "w"), indent=1)
    for name, c in planned.items():
        gb = sum((s or 3.6e8) for _, s, _ in c["files"]) / 1e9
        print(f"{name:40s} {len(c['files']):4d} files  ~{gb:6.1f} GB")


def download(args):
    planned = json.load(open(os.path.join(args.root, "plan.json")))["components"]
    jobs = [(u, s, p) for c in planned.values() for u, s, p in c["files"]]

    def get(job):
        url, size, path = job
        if os.path.exists(path) and (size is None or os.path.getsize(path) == size):
            return path, "skip"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".part"
        headers = {"Authorization": f"Bearer {hf_token()}"} if "huggingface.co" in url else {}
        for attempt in range(5):  # a stalled connection otherwise hangs forever
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                    while chunk := r.read(1 << 22):
                        f.write(chunk)
                if size is not None and os.path.getsize(tmp) != size:
                    raise IOError(f"size mismatch {path}")
                os.replace(tmp, path)
                return path, "ok"
            except (OSError, IOError) as e:
                print(f"retry {attempt + 1} {url}: {e}", flush=True)
        raise IOError(f"failed after 5 attempts: {url}")

    done = 0
    with ThreadPoolExecutor(args.jobs) as ex:
        for fut in as_completed([ex.submit(get, j) for j in jobs]):
            path, status = fut.result()
            done += 1
            if done % 20 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} files", flush=True)


def cache(args):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from delphi_train import data_config

    cfg = data_config(json.load(open(os.path.join(args.root, "manifest.json"))), os.path.join(args.root, "cache"))
    for split in ("validation", "train"):
        cfg.build_caches(split)
        print(f"built {split} caches", flush=True)


def report(args):
    man = json.load(open(os.path.join(args.root, "manifest.json")))
    wsum = sum(c["weight"] for c in man.values())
    print(f"{'component':40s} {'staged':>10s} {'needed':>10s}  (needed = share x {args.train_tokens:.2e})")
    for name, c in man.items():
        split = "train" if c["weight"] > 0 else "validation"
        led = os.path.join(args.root, "cache", name, split, "shard_ledger.json")
        n = json.load(open(led))["field_counts"]["input_ids"] if os.path.exists(led) else float("nan")
        nd = c["weight"] / wsum * args.train_tokens
        flag = "" if (c["weight"] == 0 or n >= nd) else "  SHORT"
        print(f"{name:40s} {n/1e9:9.3f}B {nd/1e9:9.3f}B{flag}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["plan", "download", "cache", "report"])
    p.add_argument("--root", required=True)
    p.add_argument("--train-tokens", type=float, default=25e9)
    p.add_argument("--margin", type=float, default=1.3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()
    os.makedirs(args.root, exist_ok=True)
    dict(plan=plan, download=download, cache=cache, report=report)[args.step](args)


if __name__ == "__main__":
    main()
