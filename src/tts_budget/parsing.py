"""Answer extraction, canonicalization, equivalence, and error labels."""
from __future__ import annotations
import re
ERROR_TYPES={"none","arithmetic","logic_break","format","truncation","overthinking_flip"}

def _clean_math(s:str)->str:
    s=s.strip().replace("\\left","").replace("\\right","").replace("\\!","")
    s=s.replace("\\dfrac","\\frac").replace("\\tfrac","\\frac")
    s=re.sub(r"\\(?:text|mathrm|operatorname)\s*\{([^{}]*)\}",r"\1",s)
    s=s.replace("\\cdot","*").replace("\\times","*").replace("\\pi","pi")
    s=re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}",r"(\1)/(\2)",s)
    s=s.replace("\\{","{").replace("\\}","}").replace("^","**")
    s=re.sub(r"\s+","",s).strip().rstrip(".").rstrip("$")
    return s

def extract_answer(text:str,dataset:str="math")->str:
    text=str(text or "").strip()
    if not text:return ""
    if dataset.lower() in {"arc","arc_c","multiple_choice"}:
        for pat in (r"(?:answer|option|choice)\s*(?:is|:)?\s*\(?\s*([A-E])\s*\)?",r"\(([A-E])\)\s*$",r"\b([A-E])\s*$"):
            m=re.search(pat,text,re.I|re.M)
            if m:return m.group(1).upper()
        return ""
    # Balanced braces preserve nested boxed expressions.
    starts=[m.start() for m in re.finditer(r"\\boxed\s*\{",text)]
    if starts:
        start=starts[-1]; i=text.find("{",start); depth=0
        for j in range(i,len(text)):
            depth += (text[j]=="{")-(text[j]=="}")
            if depth==0:return _clean_math(text[i+1:j])
    m=re.findall(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+)?)",text)
    if m:return _clean_math(m[-1].replace(",",""))
    # Keep decimals and structured expressions through terminal punctuation.
    phrases=re.findall(r"(?:final answer|answer is|therefore(?:,?\s+the answer is)?)\s*(?:is|:|=)?\s*([^\n;]+)",text,re.I)
    candidate=phrases[-1] if phrases else text.splitlines()[-1]
    candidate=re.sub(r"^\s*\\?boxed\s*", "",candidate).strip().strip("$")
    candidate=re.sub(r"(?<=[\d)])\.(?=\s*$)","",candidate)
    candidate=candidate.rstrip(".! ") if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\d+/\d+)",candidate.strip()) else candidate.strip().rstrip(".")
    return _clean_math(candidate.strip())

def extract_explicit_answer(text:str,dataset:str="math")->str:
    """Extract only explicitly marked answers (no last-line reasoning fallback)."""
    text=str(text or "").strip()
    if not text:return ""
    if dataset.lower() in {"arc","arc_c","multiple_choice"}:
        for pat in (r"(?:answer|option|choice)\s*(?:is|:)?\s*\(?\s*([A-E])\s*\)?",r"\(([A-E])\)\s*$"):
            m=re.search(pat,text,re.I|re.M)
            if m:return m.group(1).upper()
        return ""
    starts=[m.start() for m in re.finditer(r"\\boxed\s*\{",text)]
    if starts:
        start=starts[-1]; i=text.find("{",start); depth=0
        for j in range(i,len(text)):
            depth += (text[j]=="{")-(text[j]=="}")
            if depth==0:return _clean_math(text[i+1:j])
        return ""
    m=re.findall(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+)?)",text)
    if m:return _clean_math(m[-1].replace(",",""))
    phrases=re.findall(r"(?:final answer(?:\s+is)?|the answer is|therefore,?\s+the answer is)\s*(?:is|:|=)?\s*([^\n;]+)",text,re.I)
    if not phrases:return ""
    candidate=re.sub(r"^\s*\\?boxed\s*", "",phrases[-1]).strip().strip("$")
    candidate=re.sub(r"(?<=[\d)])\.(?=\s*$)","",candidate)
    candidate=candidate.rstrip(".! ") if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\d+/\d+)",candidate.strip()) else candidate.strip().rstrip(".")
    return _clean_math(candidate.strip())

def extract_boxed_continuation(text:str,dataset:str="math")->str:
    """Parse completion text generated immediately after an open ``\\boxed{``."""
    raw=str(text or "")
    if not raw.strip():return ""
    if re.search(r"\\boxed\s*\{",raw):
        return extract_answer(raw,dataset)
    depth=0
    for i,ch in enumerate(raw):
        if ch=="{":depth+=1
        elif ch=="}":
            if depth==0:
                return _clean_math(raw[:i].strip()) if dataset.lower() not in {"arc","arc_c","multiple_choice"} else extract_answer(raw[:i].strip(),dataset)
            depth-=1
    return extract_answer("\\boxed{"+raw+"}",dataset)

def answers_equivalent(a:str,b:str,dataset:str="math",choices:dict|None=None)->bool:
    if not str(b or "").strip():raise ValueError("gold answer must not be empty")
    x,y=extract_answer(a,dataset),extract_answer(b,dataset)
    if not x:return False
    if dataset.lower() in {"arc","arc_c","multiple_choice"}:
        def resolve(v):return str(choices[v]).strip().lower() if choices and v in choices else v.upper()
        return resolve(x)==resolve(y)
    if x==y:return True
    try:
        import sympy as sp
        symbols={n:sp.Symbol(n) for n in set(re.findall(r"[A-Za-z_]\w*",x+" "+y))}
        return bool(sp.simplify(sp.sympify(x,locals=symbols)-sp.sympify(y,locals=symbols))==0)
    except Exception:
        try:return abs(float(x)-float(y))<=1e-9
        except Exception:return False

def classify_error(pred:str,gold:str,*,dataset="math",truncated=False,overthinking_flip=False,reasoning=""):
    if overthinking_flip:return "overthinking_flip"
    if truncated:return "truncation"
    if not extract_answer(pred,dataset):return "format"
    if answers_equivalent(pred,gold,dataset):return "none"
    try:
        pn=re.findall(r"[-+]?(?:\d+(?:\.\d+)?|\d+/\d+)",str(pred));gn=re.findall(r"[-+]?(?:\d+(?:\.\d+)?|\d+/\d+)",str(gold))
        if pn and gn:return "arithmetic"
    except Exception:pass
    return "logic_break"
