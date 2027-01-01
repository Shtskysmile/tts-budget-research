"""Incremental Hugging Face decoding with exact trace accounting."""
from __future__ import annotations
import copy, math
from dataclasses import dataclass,field
from typing import Any

@dataclass
class TraceRecord:
    token_ids:list[int]=field(default_factory=list); text:str=""; num_generated_tokens:int=0; prefill_tokens:int=0
    per_token_entropy:list[float]=field(default_factory=list); per_token_conf:list[float]=field(default_factory=list)
    per_token_margin:list[float]=field(default_factory=list); per_token_top1_prob:list[float]=field(default_factory=list)
    stopped_early:bool=False; stop_step:int|None=None; stop_reason:str=""; slot_compaction_events:int=0; shared_prefix_kv_hit_rate:float=0.0
    geom_prob:float=1.0; answer:str=""
    @property
    def metrics(self):return {"entropy":self.per_token_entropy,"confidence":self.per_token_conf,"margin":self.per_token_margin,"top1_prob":self.per_token_top1_prob}

@dataclass
class ProblemResult:
    problem_id:str; pred_answer:str; correct:bool=False; total_generated_tokens:int=0; width_used:int=1
    depth_stopped:bool=False; width_early_exited:bool=False; verification_triggered:bool=False
    metrics:dict=field(default_factory=dict); traces:list=field(default_factory=list); prefill_tokens:int=0
    verification_flipped_to_correct:bool=False; aux_records:list=field(default_factory=list)

def _position_ids(mask):return (mask.long().cumsum(-1)-1).clamp_min(0)
def _legacy(cache):return cache.to_legacy_cache() if hasattr(cache,"to_legacy_cache") else cache
def _cache_select(cache,idx):
    if cache is None:return None
    c=_legacy(cache); return tuple(tuple(x.index_select(0,idx) if hasattr(x,"index_select") and x.ndim else x for x in layer) for layer in c)

def kv_slice(cache, row):
    """Return a single-row KV cache slice, preserving the cache's batch dimension."""
    import torch
    if cache is None:return None
    first = next((x for layer in _legacy(cache) for x in layer if hasattr(x, "device")), None)
    device = first.device if first is not None else "cpu"
    return _cache_select(cache, torch.tensor([int(row)], dtype=torch.long, device=device))

def kv_select(cache, rows):
    """Select an ordered batch of KV rows from a cache."""
    import torch
    if cache is None:return None
    first = next((x for layer in _legacy(cache) for x in layer if hasattr(x, "device")), None)
    device = first.device if first is not None else "cpu"
    return _cache_select(cache, torch.tensor(list(rows), dtype=torch.long, device=device))
def _repeat_cache(cache,n):
    if cache is None:return None
    return tuple(tuple(x.repeat_interleave(n,0) if hasattr(x,"repeat_interleave") and x.ndim else x for x in layer) for layer in _legacy(cache))
def _clone_cache(cache):
    c=_legacy(cache); return tuple(tuple(x.clone() if hasattr(x,"clone") else copy.deepcopy(x) for x in layer) for layer in c)
def _model_cache(cache):
    """Convert legacy tuple caches for Transformers releases requiring Cache objects."""
    if cache is None or not isinstance(cache, tuple):return cache
    try:
        from transformers.cache_utils import DynamicCache
        return DynamicCache.from_legacy_cache(cache)
    except (ImportError, AttributeError, TypeError, ValueError):
        return cache
def _metric(logits):
    import torch
    logits=logits.float(); lp=logits.log_softmax(-1); probs=lp.exp(); k=min(20,logits.shape[-1]); top=torch.topk(logits,k=min(2,logits.shape[-1]),dim=-1).values
    return -(probs*lp).sum(-1),-torch.topk(lp,k=k,dim=-1).values.mean(-1),top[:,0]-top[:,1] if top.shape[-1]>1 else top[:,0],probs.max(-1).values,lp

def compute_deepconf_token_conf(logits, topk=20):
    """DeepConf's top-k negative log probability (larger means more confident)."""
    import torch
    probs = torch.softmax(logits, dim=-1)
    top_p, _ = torch.topk(probs, min(int(topk), probs.shape[-1]), dim=-1)
    return -torch.log(top_p.clamp_min(1e-12)).mean(dim=-1)

def prefill_prefix_tokens(model, token_ids_1d, num_branches, attention_mask=None):
    """Prefill an exact prompt-plus-prefix sequence and share its KV across branches."""
    import torch
    with torch.inference_mode():
        ids = token_ids_1d
        if ids.ndim == 1: ids = ids.unsqueeze(0)
        if attention_mask is None: attention_mask = torch.ones_like(ids)
        return prefill_shared_prefix(model, ids, num_branches, attention_mask)

def batch_logits_metrics(model,input_ids,attention_mask,**kwargs):
    import torch
    with torch.inference_mode():out=model(input_ids=input_ids,attention_mask=attention_mask,position_ids=_position_ids(attention_mask),**kwargs)
    logits=out.logits[:,-1,:]; ent,conf,margin,p1,_=_metric(logits)
    return logits,{"entropy":ent,"confidence":conf,"margin":margin,"top1_prob":p1}

def prefill_shared_prefix(model,prompt_ids,num_branches,attention_mask=None):
    import torch
    if num_branches<1:raise ValueError("num_branches must be positive")
    with torch.inference_mode():
        if attention_mask is None:attention_mask=torch.ones_like(prompt_ids)
        out=model(input_ids=prompt_ids,attention_mask=attention_mask,position_ids=_position_ids(attention_mask),use_cache=True)
        return {"logits":out.logits[:,-1,:].repeat_interleave(num_branches,0),"past_key_values":_repeat_cache(out.past_key_values,num_branches),"attention_mask":attention_mask.repeat_interleave(num_branches,0),"position_ids":_position_ids(attention_mask).repeat_interleave(num_branches,0),"prefill_tokens":int(attention_mask.sum(-1).sum().detach().cpu()),"shared_prefix_kv_hit_rate":(num_branches-1)/num_branches}

def _decode(model,input_ids,attention_mask,max_new_tokens,enable_slot_compaction=True,temperature=0.,chunk_size=16,early_stop_fn=None,past_key_values=None,position_ids=None,seed=None,tokenizer=None,shared_prefix_kv_hit_rate=0.,initial_logits=None,online_stop_fn=None,online_stop_reason="online_prune",**kwargs):
    import torch
    with torch.inference_mode():
        all_ids=input_ids.clone(); all_mask=attention_mask.clone(); n=all_ids.shape[0]; dev=all_ids.device
        if getattr(tokenizer,"padding_side","left")!="left":raise ValueError("padding_side must be left")
        records=[TraceRecord(prefill_tokens=int(all_mask[i].sum().detach().cpu()) if (i==0 or shared_prefix_kv_hit_rate<=0) else 0,shared_prefix_kv_hit_rate=shared_prefix_kv_hit_rate) for i in range(n)]
        active=torch.arange(n,device=dev); ids=all_ids; mask=all_mask; pos=_position_ids(mask) if position_ids is None else position_ids.clone();cache=past_key_values
        done=torch.zeros(n,dtype=torch.bool,device=dev);events=0; logits=initial_logits.clone() if initial_logits is not None else None;pending=None
        token_buf=torch.zeros((n,max_new_tokens),dtype=torch.long,device=dev); entropy_buf=torch.zeros((n,max_new_tokens),device=dev);conf_buf=torch.zeros_like(entropy_buf);margin_buf=torch.zeros_like(entropy_buf);p1_buf=torch.zeros_like(entropy_buf);stop_buf=torch.full((n,),-1,dtype=torch.long,device=dev);lengths=torch.zeros((n,),dtype=torch.long,device=dev);reason_buf=[""]*n
        stopids=getattr(model.config,"eos_token_id",None);eos=set(stopids if isinstance(stopids,(tuple,list,set)) else ([] if stopids is None else [stopids]))
        if tokenizer and getattr(tokenizer,"eot_token_id",None) is not None:eos.add(tokenizer.eot_token_id)
        gen=torch.Generator(device=dev)
        if seed is not None:gen.manual_seed(int(seed))
        probe_tokens = 0
        for step in range(max_new_tokens):
            if not active.numel():break
            if logits is None:
                inp=pending if pending is not None else ids
                ipos=pos[:,-1:] if pending is not None else pos
                out=model(input_ids=inp,attention_mask=mask,position_ids=ipos,past_key_values=_model_cache(cache),use_cache=True,**kwargs)
                logits=out.logits[:,-1,:].float(); cache=out.past_key_values
            ent,conf,margin,p1,lp=_metric(logits)
            nxt=torch.multinomial((logits/temperature).softmax(-1),1,generator=gen).squeeze(-1) if temperature>0 else logits.argmax(-1)
            ids=torch.cat((ids,nxt[:,None]),1);mask=torch.cat((mask,torch.ones_like(nxt[:,None])),1);pos=torch.cat((pos,mask[:,-1:]*((mask.sum(-1)-1)[:,None])),1)
            alive=~done[active]
            live_rows=active[alive];live_nxt=nxt[alive]
            token_buf[live_rows,step]=live_nxt;entropy_buf[live_rows,step]=ent[alive];conf_buf[live_rows,step]=conf[alive];margin_buf[live_rows,step]=margin[alive];p1_buf[live_rows,step]=p1[alive];lengths[live_rows]+=1
            eos_hit=torch.isin(nxt,torch.tensor(list(eos),device=dev,dtype=nxt.dtype)) if eos else torch.zeros_like(nxt,dtype=torch.bool)
            eos_hit &= alive
            early_hit=torch.zeros_like(nxt,dtype=torch.bool)
            if early_stop_fn is not None:
                d=early_stop_fn(step,records,active)
                if d is not None:early_hit |= (torch.as_tensor(d,device=dev,dtype=torch.bool).reshape(-1) & alive)
            newly=eos_hit | early_hit
            for row_idx in active[eos_hit].detach().cpu().tolist():
                reason_buf[int(row_idx)]="eos"
            for row_idx in active[early_hit].detach().cpu().tolist():
                reason_buf[int(row_idx)]="early_stop"
            finished=active[newly];stop_buf[finished]=step+1
            if newly.any():
                done[finished]=True
                if enable_slot_compaction:
                    keep=(~newly).nonzero().flatten();active=active.index_select(0,keep);ids=ids.index_select(0,keep);mask=mask.index_select(0,keep);pos=pos.index_select(0,keep);cache=_cache_select(cache,keep);pending=nxt.index_select(0,keep)[:,None];events+=newly.sum()
                else:pending=nxt[:,None]
            else:pending=nxt[:,None]
            logits=None
            # Flush the just sampled token into the cache at policy boundaries. The
            # callback therefore receives a cache that includes all emitted tokens.
            boundary = online_stop_fn is not None and ((step + 1) % max(1, chunk_size) == 0 or step + 1 == max_new_tokens)
            if boundary and active.numel():
                inp = pending
                out = model(input_ids=inp, attention_mask=mask, position_ids=pos[:, -1:], past_key_values=_model_cache(cache), use_cache=True, **kwargs)
                cache = out.past_key_values
                logits = out.logits[:, -1, :].float().clone()
                live_local = (~done.index_select(0, active)).nonzero().flatten()
                callback_active = active.index_select(0, live_local)
                rows = [token_buf[int(i), :int(lengths[int(i)])].detach().cpu().tolist() for i in callback_active]
                conf_hist = [conf_buf[int(i), :int(lengths[int(i)])].detach().cpu().tolist() for i in callback_active]
                entropy_hist = [entropy_buf[int(i), :int(lengths[int(i)])].detach().cpu().tolist() for i in callback_active]
                margin_hist = [margin_buf[int(i), :int(lengths[int(i)])].detach().cpu().tolist() for i in callback_active]
                callback_cache = _cache_select(cache, live_local)
                callback_mask = mask.index_select(0, live_local)
                callback_pos = pos.index_select(0, live_local)
                stopped, extra = online_stop_fn(step + 1, callback_active.detach().cpu().tolist(), rows, conf_hist, entropy_hist, margin_hist, callback_cache, callback_mask, callback_pos)
                probe_tokens += int(extra or 0)
                if stopped:
                    local = torch.tensor([j for j, original in enumerate(callback_active.detach().cpu().tolist()) if original in set(stopped)], device=dev, dtype=torch.long)
                    if local.numel():
                        physical = live_local.index_select(0, local)
                        finished = active.index_select(0, physical); stop_buf[finished] = step + 1; done[finished] = True
                        for row_idx in finished.detach().cpu().tolist():
                            reason_buf[int(row_idx)] = online_stop_reason
                        if enable_slot_compaction:
                            keep = torch.tensor([j for j in range(active.numel()) if j not in set(physical.detach().cpu().tolist())], device=dev, dtype=torch.long)
                            active=active.index_select(0,keep);ids=ids.index_select(0,keep);mask=mask.index_select(0,keep);pos=pos.index_select(0,keep);cache=_cache_select(cache,keep);logits=logits.index_select(0,keep);events += local.numel()
                        else:
                            logits = logits.clone()
                            logits.index_fill_(0, physical, 0.0)
                pending = None
            if not enable_slot_compaction and bool(done.all()):break
        cpu_tokens=token_buf.detach().cpu().tolist();cpu_ent=entropy_buf.detach().cpu().tolist();cpu_conf=conf_buf.detach().cpu().tolist();cpu_margin=margin_buf.detach().cpu().tolist();cpu_p1=p1_buf.detach().cpu().tolist();cpu_len=lengths.detach().cpu().tolist();cpu_stop=stop_buf.detach().cpu().tolist()
        for i,r in enumerate(records):
            count=cpu_len[i];r.token_ids=cpu_tokens[i][:count];r.per_token_entropy=cpu_ent[i][:count];r.per_token_conf=cpu_conf[i][:count];r.per_token_margin=cpu_margin[i][:count];r.per_token_top1_prob=cpu_p1[i][:count];r.num_generated_tokens=count
            if cpu_stop[i]>=0:
                r.stop_step=cpu_stop[i];r.stop_reason=reason_buf[i]
                r.stopped_early=(reason_buf[i] not in ("", "eos"))
            elif count >= max_new_tokens:
                r.stop_reason="max_tokens"
                r.stopped_early=False
        return records,int(events.detach().cpu()) if hasattr(events,"detach") else events,probe_tokens

def batched_decode_with_compaction(model,input_ids,attention_mask,max_new_tokens=128,enable_slot_compaction=True,temperature=0.,chunk_size=16,early_stop_fn=None,online_stop_fn=None,online_stop_reason="online_prune",**kwargs):
    import torch
    with torch.inference_mode():
        records,events,probe_tokens=_decode(model,input_ids,attention_mask,max_new_tokens,enable_slot_compaction,temperature,chunk_size,early_stop_fn,online_stop_fn=online_stop_fn,online_stop_reason=online_stop_reason,**kwargs)
        for r in records:
            tok=getattr(kwargs.get("tokenizer"),"decode",None); r.text=tok(r.token_ids,skip_special_tokens=True) if tok else ""
        return {"traces":records,"token_ids":[r.token_ids for r in records],"metrics":[r.metrics for r in records],"slot_compaction_events":events,"probe_tokens":probe_tokens,"shared_prefix_kv_hit_rate":records[0].shared_prefix_kv_hit_rate if records else 0.}

def run_kv_shared_probe(model,past_key_values,attention_mask,position_ids,probe_ids,max_new_tokens=16,temperature=0.,seed=None,tokenizer=None,**kwargs):
    import torch
    with torch.inference_mode():
        cache=_clone_cache(past_key_values); prefix_mask=attention_mask.clone(); ids=probe_ids.clone()
        # Caller supplies the intact prefix mask (including its left padding); append only real probe positions.
        mask=torch.cat((prefix_mask,torch.ones((prefix_mask.shape[0],ids.shape[1]),dtype=prefix_mask.dtype,device=prefix_mask.device)),dim=-1)
        prefix_positions=position_ids.clone()
        pos=_position_ids(mask)[:,-ids.shape[1]:] if ids.shape[1] else prefix_positions[:,:0]
        out=model(input_ids=ids,attention_mask=mask,position_ids=pos,past_key_values=_model_cache(cache),use_cache=True,**kwargs)
        r=TraceRecord(prefill_tokens=int(ids.shape[1])); gen=torch.Generator(device=ids.device)
        if seed is not None:gen.manual_seed(seed)
        eos=getattr(model.config,"eos_token_id",None); eos=set(eos if isinstance(eos,(list,tuple,set)) else ([] if eos is None else [eos])); scores=[]; brace_depth=1
        for step in range(max_new_tokens):
            logits=out.logits[:,-1,:].float(); ent,conf,mar,p1,lp=_metric(logits)
            tok=torch.multinomial((logits/temperature).softmax(-1),1,generator=gen).squeeze(-1) if temperature>0 else logits.argmax(-1)
            t=int(tok[0].detach().cpu()); r.token_ids.append(t); scores.append(lp[0,t]); r.per_token_entropy.append(float(ent[0].detach().cpu()));r.per_token_conf.append(float(conf[0].detach().cpu()));r.per_token_margin.append(float(mar[0].detach().cpu()));r.per_token_top1_prob.append(float(p1[0].detach().cpu()))
            if t in eos:r.stop_reason="eos";r.stopped_early=False;r.stop_step=step+1;break
            if tokenizer:
                piece=tokenizer.decode([t],skip_special_tokens=False)
                brace_depth+=piece.count("{")-piece.count("}")
                if brace_depth<=0:r.stop_reason="brace_close";r.stopped_early=True;r.stop_step=step+1;break
            mask=torch.cat((mask,torch.ones((mask.shape[0],1),dtype=mask.dtype,device=mask.device)),1);pos=torch.cat((pos,(pos[:,-1:]+1)),1)
            out=model(input_ids=tok[:,None],attention_mask=mask,position_ids=pos[:,-1:],past_key_values=_model_cache(out.past_key_values),use_cache=True,**kwargs)
        r.num_generated_tokens=len(r.token_ids);r.geom_prob=float(torch.stack(scores).mean().exp().detach().cpu()) if scores else 1.;r.text=tokenizer.decode(r.token_ids,skip_special_tokens=True) if tokenizer else ""
        return r

MATH_SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."

class InferenceEngine:
    def __init__(self,model_name,device="auto",dtype="bfloat16",local_files_only=True):
        try:import torch_npu  # noqa
        except ImportError:pass
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer
        self.device=("npu" if hasattr(torch,"npu") and torch.npu.is_available() else "cuda" if torch.cuda.is_available() else "cpu") if device=="auto" else device
        self.dtype={"float16":torch.float16,"bfloat16":torch.bfloat16,"float32":torch.float32}[dtype]
        self.tokenizer=AutoTokenizer.from_pretrained(model_name,local_files_only=local_files_only);self.tokenizer.padding_side="left"
        if self.tokenizer.pad_token_id is None:self.tokenizer.pad_token=self.tokenizer.eos_token
        self.model=AutoModelForCausalLM.from_pretrained(model_name,torch_dtype=self.dtype,local_files_only=local_files_only).to(self.device).eval();self.model_name=model_name
    def _resolve_system_prompt(self,prompt,system_prompt=None,dataset=None,is_mc=None):
        if system_prompt is not None:return system_prompt or None
        if is_mc is True or dataset=="arc_c":return None
        if is_mc is False or dataset is not None:return MATH_SYSTEM_PROMPT
        # Backward compatibility when caller omits both dataset and is_mc.
        if "(A)" in prompt and "(B)" in prompt:return None
        return MATH_SYSTEM_PROMPT
    def format_prompt(self,prompt,system_prompt=None,dataset=None,is_mc=None):
        sys_prompt=self._resolve_system_prompt(prompt,system_prompt=system_prompt,dataset=dataset,is_mc=is_mc)
        if getattr(self.tokenizer,"chat_template",None):
            messages=([{"role":"system","content":sys_prompt}] if sys_prompt else [])+[{"role":"user","content":prompt}]
            return self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        return prompt
    def encode(self,prompt,system_prompt=None,dataset=None,is_mc=None):
        sys_prompt=self._resolve_system_prompt(prompt,system_prompt=system_prompt,dataset=dataset,is_mc=is_mc)
        if getattr(self.tokenizer,"chat_template",None):
            messages=([{"role":"system","content":sys_prompt}] if sys_prompt else [])+[{"role":"user","content":prompt}]
            return self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_tensors="pt").to(self.device)
        return self.tokenizer(prompt,return_tensors="pt").input_ids.to(self.device)
    def generate_records(self,prompt,max_new_tokens=512,temperature=0.,num_return_sequences=1,seed=None,enable_slot_compaction=True,dataset=None,is_mc=None):
        ids=self.encode(prompt,dataset=dataset,is_mc=is_mc); mask=__import__("torch").ones_like(ids); branches=prefill_shared_prefix(self.model,ids,num_return_sequences,mask)
        records,_,_=_decode(self.model,ids.repeat_interleave(num_return_sequences,0),mask.repeat_interleave(num_return_sequences,0),max_new_tokens,enable_slot_compaction,temperature,16,None,branches["past_key_values"],branches["position_ids"],seed,self.tokenizer,branches["shared_prefix_kv_hit_rate"],branches["logits"])
        for i,r in enumerate(records):
            r.text=self.tokenizer.decode(r.token_ids,skip_special_tokens=True)
            # Count model prefill work once; subsequent branches reused the copied prefix KV.
            r.prefill_tokens=int(branches["prefill_tokens"]) if i==0 else 0
        return records
    def prefill_shared_prefix(self,prompt,n,dataset=None,is_mc=None):
        import torch
        ids=self.encode(prompt,dataset=dataset,is_mc=is_mc); return prefill_shared_prefix(self.model,ids,n,torch.ones_like(ids))
    def prefill_prefix_tokens(self,token_ids_1d,num_branches):
        import torch
        ids=token_ids_1d if hasattr(token_ids_1d,"ndim") else torch.tensor(token_ids_1d,device=self.device)
        if ids.ndim==1:ids=ids.unsqueeze(0)
        return prefill_prefix_tokens(self.model,ids,num_branches,torch.ones_like(ids))
    def run_kv_shared_probe(self,past_key_values,attention_mask,position_ids,probe_ids,max_new_tokens=16,**kwargs):
        return run_kv_shared_probe(self.model,past_key_values,attention_mask,position_ids,probe_ids,max_new_tokens=max_new_tokens,tokenizer=self.tokenizer,**kwargs)
    def probe(self,trace,prompt,max_new_tokens=16):
        # A standalone policy cannot safely mutate the trace's source cache; require engines to expose a cached trace.
        cached=getattr(trace,"past_key_values",None);mask=getattr(trace,"attention_mask",None);pos=getattr(trace,"position_ids",None)
        if cached is None: return TraceRecord(text="",geom_prob=0.)
        ids=self.tokenizer(prompt,return_tensors="pt").input_ids.to(self.device)
        return self.run_kv_shared_probe(cached,mask,pos,ids,max_new_tokens=max_new_tokens)
    def generate(self,prompt,max_new_tokens=512,temperature=0.,num_return_sequences=1,dataset=None,is_mc=None):return [r.text for r in self.generate_records(prompt,max_new_tokens,temperature,num_return_sequences,dataset=dataset,is_mc=is_mc)]
    def score_prompt(self,prompt,dataset=None,is_mc=None):
        import torch
        ids=self.encode(prompt,dataset=dataset,is_mc=is_mc); logits,m=batch_logits_metrics(self.model,ids,torch.ones_like(ids))
        return {k:float(v[0].detach().cpu()) for k,v in m.items()}
