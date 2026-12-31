"""Dataset loading, official split guards, and zero-leakage sampling."""
from __future__ import annotations
import hashlib, json, random, re
from pathlib import Path
from typing import Any

REMOTE = {
    "math500_test": "/root/work/tiankuan/shtskysmile/code/TTS_Budget_Research/data/math500_test.jsonl",
    "math500_cal": "/root/work/data/math/level{level}_train.parquet",
    "gsm8k_test": "/root/work/data/gsm8k_test.parquet",
    "gsm8k_cal": "/root/work/data/gsm8k_train.parquet",
    "arc_c_test": "/root/work/tiankuan/shtskysmile/code/TTS_Budget_Research/data/arc_c_test.jsonl",
    "arc_c_cal": "/root/work/tiankuan/shtskysmile/code/TTS_Budget_Research/data/arc_c_train.jsonl",
}
MATH_COUNTS = {1: 43, 2: 90, 3: 105, 4: 128, 5: 134}
POC_COUNTS = {1: 17, 2: 36, 3: 42, 4: 51, 5: 54}


_VERL_PATTERNS = (
    r"let'?s think step by step and output the final answer within\s*\\boxed\{\s*\}\.?",
    r"let'?s think step by step and put your final answer within\s*\\boxed\{\s*\}\.?",
    r"please reason step by step,?\s*and put your final answer within\s*\\boxed\{\s*\}\.?",
    r"please reason step by step\.?",
    r"solve the following math problem(?:\s*step by step)?\s*:?",
    r"solve the following problem(?:\s*step by step)?\s*:?",
    r"output the final answer within\s*\\boxed\{\s*\}\.?",
    r"put your final answer within\s*\\boxed\{\s*\}\.?",
)


def normalize_problem(text: Any) -> str:
    s = str(text if text is not None else "")
    for pat in _VERL_PATTERNS:
        s = re.sub(pat, " ", s, flags=re.I)
    return re.sub(r"\s+", " ", s.lower()).strip()


def normalized_problem_hash(text: Any) -> str:
    return hashlib.sha256(normalize_problem(text).encode("utf-8")).hexdigest()


def problem_text(item: dict) -> str:
    if isinstance(item,str):return item
    for key in ("problem","question","prompt","query"):
        if key in item:
            value=item[key]
            if isinstance(value,str):return value
            return _prompt_text(value)
    return ""

def assert_zero_overlap(cal_items, test_items):
    a = {normalized_problem_hash(problem_text(x)) for x in cal_items}
    b = {normalized_problem_hash(problem_text(x)) for x in test_items}
    overlap = a & b
    if overlap: raise ValueError(f"cal/test problem overlap: {len(overlap)} SHA-256 hashes")
    return 0


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f: return [json.loads(line) for line in f if line.strip()]


def _read_records(path: Path) -> list[dict]:
    if path.suffix.lower() in (".jsonl", ".json"): return _read_jsonl(path) if path.suffix == ".jsonl" else json.loads(path.read_text())
    try:
        import pandas as pd
        return pd.read_parquet(path).to_dict(orient="records")
    except ImportError as e: raise RuntimeError("Parquet loading requires pandas and pyarrow") from e


def _prompt_text(v):
    if isinstance(v,str): return v
    if v is None:return ""
    # numpy arrays and other sequence-like values must not enter boolean context.
    try: seq=list(v)
    except (TypeError,ValueError):return str(v)
    user_msgs=[x for x in seq if isinstance(x,dict) and x.get("role")=="user"]
    if user_msgs:
        return " ".join(str(x.get("content",x.get("text",""))) for x in user_msgs)
    out=[]
    for x in seq:
        if isinstance(x,dict):out.append(str(x.get("content",x.get("text",""))))
        else:out.append(str(x))
    return " ".join(out)

def _norm_record(dataset: str, row: dict, idx: int) -> dict:
    if dataset == "gsm8k":
        prompt=_prompt_text(row.get("question",row.get("prompt", "")))
        rm=row.get("reward_model") or {}; extra=row.get("extra_info") or {}
        answer=rm.get("ground_truth",extra.get("answer",row.get("answer","")))
        pid=str(row.get("problem_id",extra.get("index",f"gsm8k_{idx:04d}")))
        return {"problem_id":pid,"problem":prompt,"answer":str(answer),"gold_answer":str(answer),"solution":str(row.get("answer","")),"difficulty_level":None}
    if dataset == "math500":
        level=row.get("level",row.get("difficulty_level"))
        try:level=int(str(level).replace("L",""))
        except (ValueError,TypeError):level=None
        rm=row.get("reward_model") or {}; extra=row.get("extra_info") or {}
        raw_prob=row.get("problem")
        if raw_prob is None or (isinstance(raw_prob,str) and not raw_prob.strip()):
            raw_prob=row.get("question")
        if raw_prob is None or (isinstance(raw_prob,str) and not raw_prob.strip()):
            raw_prob=row.get("prompt","")
        raw_ans=row.get("answer")
        if raw_ans is None or (isinstance(raw_ans,str) and not raw_ans.strip()):
            raw_ans=rm.get("ground_truth")
        if raw_ans is None or (isinstance(raw_ans,str) and not raw_ans.strip()):
            raw_ans=extra.get("answer","")
        return {"problem_id":str(row.get("problem_id",row.get("unique_id",extra.get("index",f"math500_{idx:04d}")))),"problem":_prompt_text(raw_prob),"solution":str(row.get("solution","")),"answer":str(raw_ans),"gold_answer":str(raw_ans),"difficulty_level":level}
    choice=row.get("choices")
    question=_prompt_text(row.get("question",""))
    answer=row.get("gold_answer",row.get("answerKey",row.get("answer","")))
    if choice:
        if isinstance(choice,dict):
            labels=choice.get("label",list(choice.keys())); texts=choice.get("text",list(choice.values()))
        else:labels=[x.get("label",chr(65+i)) for i,x in enumerate(choice)];texts=[x.get("text","") for x in choice]
        question += "\n" + "\n".join(f"({a}) {b}" for a,b in zip(labels,texts))
    return {"problem_id":str(row.get("problem_id",row.get("id",f"arc_c_{idx:04d}"))),"problem":question,"answer":str(answer),"gold_answer":str(answer),"reasoning_steps":row.get("reasoning_steps",[]),"difficulty_level":row.get("domain")}

def validate_records(items):
    seen=set()
    for x in items:
        if not str(x.get("problem","")).strip():raise ValueError(f"empty question for {x.get('problem_id')}")
        if not str(x.get("gold_answer",x.get("answer",""))).strip():raise ValueError(f"empty gold answer for {x.get('problem_id')}")
        pid=str(x.get("problem_id",""))
        if not pid or pid in seen:raise ValueError(f"duplicate or empty problem_id: {pid}")
        seen.add(pid)
    return items

def _stratified(items: list[dict], n: int, seed: int) -> list[dict]:
    bins: dict[Any, list] = {}
    for it in items: bins.setdefault(it.get("difficulty_level"), []).append(it)
    rng = random.Random(seed); out = []
    keys = sorted(bins, key=lambda x: (x is None, x))
    for j, key in enumerate(keys):
        group = bins[key]; take = n // len(keys) + (j < n % len(keys))
        out.extend(rng.sample(group, min(take, len(group))))
    if len(out) < n:
        remaining = [x for x in items if x not in out]
        out.extend(rng.sample(remaining, n-len(out)))
    return out[:n]


def _load_math_cal(root: Path, n: int, seed: int) -> list[dict]:
    files = sorted(root.glob("level*_train.parquet"))
    groups = {}
    for p in files:
        match = re.search(r"level([1-5])", p.name)
        if match:
            level = int(match.group(1))
            items = []
            level_hashes = set()
            for i, x in enumerate(_read_records(p)):
                rec = dict(_norm_record("math500", x, i), problem_id=f"math_l{match.group(1)}_{i:05d}")
                h = normalized_problem_hash(rec["problem"])
                if h in level_hashes:
                    continue
                level_hashes.add(h)
                items.append(rec)
            groups[level] = items
    if len(groups) != 5: raise FileNotFoundError(f"Expected level1_train.parquet ... level5_train.parquet under {root}")
    counts = POC_COUNTS if n == 200 else {i: int(n * v / 500) for i,v in MATH_COUNTS.items()}
    if n != 200:
        # Largest remainder allocation, preserving official proportions.
        raw = {i:n*v/500 for i,v in MATH_COUNTS.items()}; counts={i:int(raw[i]) for i in raw}
        for i in sorted(raw, key=lambda k: raw[k]-counts[k], reverse=True)[:n-sum(counts.values())]: counts[i]+=1
    rng = random.Random(seed)
    slots: list[tuple[int, int]] = []
    level_items: dict[int, list[tuple[str, dict]]] = {}
    for level in range(1, 6):
        if counts[level] == 0:
            continue
        shuffled = list(groups[level])
        rng.shuffle(shuffled)
        level_items[level] = [(normalized_problem_hash(r["problem"]), r) for r in shuffled]
        for slot_idx in range(counts[level]):
            slots.append((level, slot_idx))

    match_hash_to_slot: dict[str, tuple[int, int]] = {}
    slot_record: dict[tuple[int, int], dict] = {}

    def _augment(slot: tuple[int, int], visited_levels: set[int]) -> bool:
        lvl = slot[0]
        visited_levels.add(lvl)
        items = level_items[lvl]
        for h, rec in items:
            if h not in match_hash_to_slot:
                match_hash_to_slot[h] = slot
                slot_record[slot] = rec
                return True
        for h, rec in items:
            prev = match_hash_to_slot[h]
            if prev[0] in visited_levels:
                continue
            if _augment(prev, visited_levels):
                match_hash_to_slot[h] = slot
                slot_record[slot] = rec
                return True
        return False

    for slot in slots:
        if not _augment(slot, set()):
            raise ValueError(f"Insufficient unique calibration items for MATH level {slot[0]}")

    return [slot_record[slot] for slot in slots]


def load_dataset(dataset: str, split: str = "test", *, data_dir: str|Path|None=None, gsm8k_dir: str|Path|None=None, n_cal: int=250, seed: int=0, limit: int|None=None) -> list[dict]:
    dataset=dataset.lower(); split=split.lower()
    if dataset not in {"gsm8k","math500","arc_c"}: raise ValueError(dataset)
    root=Path(gsm8k_dir if dataset=="gsm8k" and gsm8k_dir else data_dir) if (data_dir or gsm8k_dir) else None
    if split == "poc200":
        if dataset != "math500": raise ValueError("poc200 is only defined for math500")
        path = root if root and root.is_file() else (root / "math500_test.jsonl" if root else Path(REMOTE["math500_test"]))
        rows=[_norm_record(dataset,r,i) for i,r in enumerate(_read_records(path))]
        parent_levels={i:sum(x.get("difficulty_level")==i for x in rows) for i in range(1,6)}
        if len(rows)!=500 or parent_levels!=MATH_COUNTS:raise ValueError(f"MATH-500 parent histogram mismatch: n={len(rows)}, levels={parent_levels}")
        rng=random.Random(seed); chosen=[]
        for lev,count in POC_COUNTS.items():
            pool=[x for x in rows if x["difficulty_level"]==lev]
            chosen.extend(rng.sample(pool,count))
        validate_records(chosen)
        if len(chosen)!=200 or {i:sum(x["difficulty_level"]==i for x in chosen) for i in range(1,6)}!=POC_COUNTS: raise ValueError("poc200 official histogram mismatch")
        if limit is not None: chosen=chosen[:limit]
        return chosen
    if split not in {"test","cal","train"}: raise ValueError(f"unsupported split: {split}")
    if dataset=="math500" and split in {"cal","train"}:
        calroot=root or Path("/root/work/data/math")
        out=_load_math_cal(calroot,n_cal,seed)
    else:
        if root and root.is_dir():
            candidates={"gsm8k": [f"gsm8k_{'test' if split=='test' else 'train'}.parquet"], "math500":["math500_test.jsonl"], "arc_c":[f"arc_c_{'test' if split=='test' else 'train'}.jsonl"]}[dataset]
            path=next((root/x for x in candidates if (root/x).exists()),root/candidates[0])
        elif root and root.is_file(): path=root
        else: path=Path(REMOTE[f"{dataset}_{'test' if split=='test' else 'cal'}"])
        rows=_read_records(path); out=[_norm_record(dataset,r,i) for i,r in enumerate(rows)]
        if split != "test": out=_stratified(out,n_cal,seed) if len(out)>n_cal else out
    validate_records(out)
    if split=="test":
        expected={"gsm8k":1319,"arc_c":1172,"math500":500}[dataset]
        if len(out)!=expected:raise ValueError(f"{dataset} official test denominator must be {expected}, got {len(out)}")
        if dataset=="math500":
            levels={i:sum(x.get("difficulty_level")==i for x in out) for i in range(1,6)}
            if levels!=MATH_COUNTS:raise ValueError(f"MATH-500 level counts mismatch: {levels}")
    if split=="poc200":
        levels={i:sum(x.get("difficulty_level")==i for x in out) for i in range(1,6)}
        if len(out)!=200 or levels!=POC_COUNTS:raise ValueError(f"poc200 histogram mismatch: {levels}")
    if limit is not None: out=out[:limit]
    return out
