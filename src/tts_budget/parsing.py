"""Answer extraction, canonicalization, equivalence, and error labels."""
from __future__ import annotations
import re
ERROR_TYPES={"none","arithmetic","logic_break","format","truncation","overthinking_flip"}

def _strip_think(text:str)->str:
    s=str(text or "")
    s=re.sub(r"<think>.*?</think>","",s,flags=re.S)
    if "<think>" in s and "</think>" not in s:
        s=s[:s.index("<think>")]
    return s

def _clean_math(s:str)->str:
    s=s.strip().replace("\\left","").replace("\\right","").replace("\\!","")
    s=s.replace("\\dfrac","\\frac").replace("\\tfrac","\\frac")
    s=re.sub(r"\\(?:text|mathrm|operatorname)\s*\{([^{}]*)\}",r"\1",s)
    s=s.replace("\\cdot","*").replace("\\times","*").replace("\\pi","pi")
    s=re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}",r"(\1)/(\2)",s)
    s=s.replace("\\{","{").replace("\\}","}").replace("^","**")
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
        s = s.replace(",", "")
    s=re.sub(r"\s+","",s).strip().rstrip(".").rstrip("$")
    return s

def _arc_boxed_candidates(text:str)->list[tuple[int,str]]:
    found=[]
    for match in re.finditer(r"\\boxed\s*\{",text,re.I):
        i=text.find("{",match.start());depth=0;end=None
        for j in range(i,len(text)):
            depth += (text[j]=="{")-(text[j]=="}")
            if depth==0:
                end=j;break
        if end is None:continue
        tail=text[end+1:end+49]
        if re.match(r"[\s\}\)\*\$]*(?:is\s+)?(?:wrong|incorrect|false|not(?:\s+correct)?)\b",tail,re.I):
            continue
        inner=text[i+1:end].strip()
        inner=re.sub(r"^\\text\s*\{(.*)\}$",r"\1",inner,flags=re.S).strip()
        if inner.startswith("(") and inner.endswith(")"):inner=inner[1:-1].strip()
        inner=re.sub(r"^\\text\s*\{(.*)\}$",r"\1",inner,flags=re.S).strip()
        option=re.fullmatch(r"\(?\s*([A-E])\s*\)?",inner,re.I)
        if option:found.append((end+1,option.group(1).upper()))
    return found

def _last_arc_boxed(text:str)->str:
    cands=_arc_boxed_candidates(text)
    return cands[-1][1] if cands else ""


def _arc_explicit_candidates(text:str)->list[tuple[int,str]]:
    pattern=re.compile(
        r"\b(?:final\s+answer|correct\s+answer|the\s+answer|answer|choice|option)"
        r"\s*(?:(?:is\s*[:=]?\s*(?:(?:definitely|clearly|simply)\s+)?|could\s+be\s+|might\s+be\s+|should\s+be\s*)|[:=]\s*)"
        r"(?:\\text\{)?(?:\*\*|\*|\$)?\s*\(?\s*\$?\b((?-i:[A-E]))\b\$?(?:\)?(?:\*{0,2}|\$))", re.I)
    found=[]
    for match in pattern.finditer(text):
        prefix=text[max(0,match.start()-24):match.start()]
        if re.search(r"\b(?:incorrect|wrong|false)\s+$",prefix,re.I):
            continue
        tail=text[match.end():match.end()+48]
        # Skip an explicitly rejected option; the mention is not an answer.
        if re.match(r"[\s\}\)\*\$]*(?:is\s+)?(?:wrong|incorrect|false|not(?:\s+correct)?)\b",tail,re.I):
            continue
        found.append((match.end(),match.group(1).upper()))
    return found

def _arc_explicit_answers(text:str)->list[str]:
    return [letter for _,letter in _arc_explicit_candidates(text)]

def _arc_last_line_fallback(text:str)->str:
    lines=[line for line in text.splitlines() if line.strip()]
    if not lines:return ""
    matches=list(re.finditer(r"\(([A-E])\)|\b([A-E])\b",lines[-1]))
    if not matches:return ""
    return (matches[-1].group(1) or matches[-1].group(2))

def _arc_has_negated_option(text:str)->bool:
    return bool(re.search(
        r"(?:final\s+answer|correct\s+answer|the\s+answer|answer|choice|option)"
        r"\s*(?:(?:is\s+(?:(?:definitely|clearly|simply)\s+)?|could\s+be\s+|might\s+be\s+|should\s+be\s*)|[:=]\s*)?"
        r"(?:\\text\{)?[\*\$\(\s]*[A-E]\b(?:[\s}\)\*\$])*(?:is\s+)?(?:wrong|incorrect|false|not(?:\s+correct)?)\b",
        text,re.I))

def extract_answer(text:str,dataset:str="math")->str:
    text=str(text or "").strip()
    if not text:return ""
    stripped=_strip_think(text)
    text=stripped if stripped.strip() else text
    if dataset.lower() in {"arc","arc_c","multiple_choice"}:
        candidates=_arc_boxed_candidates(text)+_arc_explicit_candidates(text)
        if candidates:return max(candidates,key=lambda pair:pair[0])[1]
        if _arc_has_negated_option(text):return ""
        return _arc_last_line_fallback(text)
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
    phrases=re.findall(r"(?:(?:the\s+)?final\s+answer|(?:therefore,?\s+)?(?:the\s+)?answer|therefore)\s*(?:is\s*[:=]?|[:=])\s*([^\n;]+)",text,re.I)
    phrases=[p for p in phrases if re.search(r"[\dA-Za-z\\+*/^=<>-]",p) and p.strip().lower() not in {"is","=",":"}]
    candidate=phrases[-1] if phrases else text.splitlines()[-1]
    candidate=re.sub(r"^\s*\\?boxed\s*", "",candidate).strip().strip("$")
    candidate=re.sub(r"(?<=[\d)])\.(?=\s*$)","",candidate)
    candidate=candidate.rstrip(".! ") if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\d+/\d+)",candidate.strip()) else candidate.strip().rstrip(".")
    return _clean_math(candidate.strip())

def extract_explicit_answer(text:str,dataset:str="math")->str:
    """Extract only explicitly marked answers (no last-line reasoning fallback)."""
    text=_strip_think(str(text or "").strip()).strip()
    if not text:return ""
    if dataset.lower() in {"arc","arc_c","multiple_choice"}:
        candidates=_arc_boxed_candidates(text)+_arc_explicit_candidates(text)
        return max(candidates,key=lambda pair:pair[0])[1] if candidates else ""
    starts=[m.start() for m in re.finditer(r"\\boxed\s*\{",text)]
    if starts:
        start=starts[-1]; i=text.find("{",start); depth=0
        for j in range(i,len(text)):
            depth += (text[j]=="{")-(text[j]=="}")
            if depth==0:return _clean_math(text[i+1:j])
        return ""
    m=re.findall(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+)?)",text)
    if m:return _clean_math(m[-1].replace(",",""))
    phrases=re.findall(r"(?:(?:the\s+)?final\s+answer|(?:therefore,?\s+)?(?:the\s+)?answer)\s*(?:is\s*[:=]?|[:=])\s*([^\n;]+)",text,re.I)
    phrases=[p for p in phrases if re.search(r"[\dA-Za-z\\+*/^=<>-]",p) and p.strip().lower() not in {"is","=",":"}]
    if not phrases:return ""
    candidate=re.sub(r"^\s*\\?boxed\s*", "",phrases[-1]).strip().strip("$")
    candidate=re.sub(r"(?<=[\d)])\.(?=\s*$)","",candidate)
    candidate=candidate.rstrip(".! ") if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\d+/\d+)",candidate.strip()) else candidate.strip().rstrip(".")
    return _clean_math(candidate.strip())

def _strict_arc_boxed_inner(inner:str)->str:
    s=inner.strip()
    s=re.sub(r"^choice\s+","",s,flags=re.I).strip()
    s=re.sub(r"^\\text\s*\{(.*)\}$",r"\1",s,flags=re.S).strip()
    if s.startswith("(") and s.endswith(")"):s=s[1:-1].strip()
    s=re.sub(r"^\\text\s*\{(.*)\}$",r"\1",s,flags=re.S).strip()
    option=re.fullmatch(r"\(?\s*([A-E])\s*\)?",s,re.I)
    return option.group(1).upper() if option else ""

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
                inner=raw[:i].strip()
                return _strict_arc_boxed_inner(inner) if dataset.lower() in {"arc","arc_c","multiple_choice"} else _clean_math(inner)
            depth-=1
    return ""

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
