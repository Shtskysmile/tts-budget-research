import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import unittest
from tts_budget.methods import run_method,METHODS
from tts_budget.engine import TraceRecord, compute_deepconf_token_conf
class MockEngine:
 def __init__(self):self.calls=[]
 def generate_records(self,prompt,max_new_tokens,temperature,num_return_sequences,seed):
  self.calls.append((prompt,num_return_sequences,temperature,max_new_tokens))
  out=[]
  for i in range(num_return_sequences):
   text='\\boxed{42}' if i%2==0 else '\\boxed{42}'
   ids=list(range(min(4,max_new_tokens)));out.append(TraceRecord(ids,text,len(ids),per_token_entropy=[.2]*len(ids),per_token_conf=[.2]*len(ids),per_token_margin=[.4]*len(ids),per_token_top1_prob=[.8]*len(ids)))
  return out
class MethodTests(unittest.TestCase):
 def test_every_method_exact_accounting(self):
  for method in METHODS:
   e=MockEngine();r=run_method({'problem_id':'p','problem':'solve','gold_answer':'42'},e,method,max_tokens=64,calibration={'tau_width':.5,'tau_depth':.5,'deepconf_s':.1})
   self.assertEqual(r.total_generated_tokens,sum(t.num_generated_tokens for t in r.traces)+sum(t.num_generated_tokens for t in r.aux_records),method)
   self.assertTrue(r.correct,method)
 def test_veri_stop_ablations_and_width_exit(self):
  e=MockEngine();r=run_method({'problem_id':'p','problem':'x','gold_answer':'42'},e,'veri_stop',calibration={'tau_width':.1},max_tokens=64)
  self.assertTrue(r.width_early_exited);self.assertEqual(r.width_used,2)
  for key in ('ablate_no_depth_stop','ablate_no_width_realloc','ablate_no_contrastive_verify','ablate_no_slot_compaction'):
   rr=run_method({'problem_id':'p','problem':'x','gold_answer':'42'},MockEngine(),'veri_stop',max_tokens=64,**{key:True})
   self.assertEqual(rr.total_generated_tokens,sum(t.num_generated_tokens for t in rr.traces))

 def test_veri_stop_depth_expansion_contrastive_and_flipped(self):
  import torch
  import tts_budget.methods as methods
  from unittest.mock import patch
  class Online(MockEngine):
   model=object()
   def encode(self,prompt): return torch.tensor([[1,2]])
   def prefill_shared_prefix(self,prompt,n): return {}
   tokenizer=type('Tok',(),{'decode':lambda self,ids,**kw:'work \\boxed{42}'})()
  calls=[]
  def run_online(engine,prompt,n,budget,temp,seed,compact,cb,chunk_size=16):
   calls.append((n,compact))
   stopped=[]
   if cb:
    for step in (64,80):
     stopped,_=cb(step,list(range(n)),[[1]*step for _ in range(n)],[[.4]*step for _ in range(n)],[[1.]*32+[.1]*(step-32) for _ in range(n)],[[.1]*step for _ in range(n)],None,None,None)
   answers=['43','42'] if n==2 else ['42']*n
   return {'traces':[TraceRecord(list(range(64)),f'\\boxed{{{a}}}',64,per_token_conf=[.5]*64,per_token_top1_prob=[.99 if a=='43' else .1]*64,stopped_early=(i in stopped)) for i,a in enumerate(answers)]}
  def probe(*a,**k):
   return TraceRecord([1],'43}' if a[4]==0 else '42}',1,geom_prob=.99)
  def verify(*a,**k):return TraceRecord([2],'42}',1,geom_prob=.9)
  def shared(engine,prompt_ids,n,budget,temp,seed,compact,cb=None,chunk_size=16,**kwargs):
   return run_online(engine,prompt_ids,n,budget,temp,seed,compact,cb,chunk_size)
  with patch.object(methods,'_shared_decode',shared),patch.object(methods,'_probe',probe),patch.object(methods,'prefill_shared_prefix',lambda *a,**k:{'past_key_values':None,'attention_mask':torch.ones((8,1),dtype=torch.long),'position_ids':torch.zeros((8,1),dtype=torch.long),'logits':torch.zeros((8,2))}),patch.object(methods,'run_kv_shared_probe',verify),patch.object(methods,'_encode',lambda *a,**k:torch.tensor([[3]])):
   r=run_method({'problem':'x','gold_answer':'42'},Online(),'veri_stop',max_tokens=128,calibration={'tau_width':.9,'tau_depth':.5})
  self.assertEqual([n for n,_ in calls],[2,6]);self.assertTrue(all(compact for _,compact in calls))
  self.assertTrue(r.depth_stopped);self.assertTrue(r.verification_triggered);self.assertTrue(r.verification_flipped_to_correct)
  self.assertEqual(len(r.traces),8);self.assertGreater(len(r.aux_records),0)
  self.assertEqual(r.total_generated_tokens,sum(t.num_generated_tokens for t in r.traces)+sum(t.num_generated_tokens for t in r.aux_records))
  with patch.object(methods,'_shared_decode',shared),patch.object(methods,'_probe',probe),patch.object(methods,'prefill_shared_prefix',lambda *a,**k:{'past_key_values':None,'attention_mask':torch.ones((8,1),dtype=torch.long),'position_ids':torch.zeros((8,1),dtype=torch.long),'logits':torch.zeros((8,2))}),patch.object(methods,'run_kv_shared_probe',verify),patch.object(methods,'_encode',lambda *a,**k:torch.tensor([[3]])):
   calls.clear()
   no_depth=run_method({'problem':'x','gold_answer':'42'},Online(),'veri_stop',max_tokens=128,ablate_no_depth_stop=True,calibration={'tau_width':.9})
   self.assertFalse(no_depth.depth_stopped)
   calls.clear()
   no_width=run_method({'problem':'x','gold_answer':'42'},Online(),'veri_stop',max_tokens=128,ablate_no_width_realloc=True,calibration={'tau_width':.9})
   self.assertEqual([n for n,_ in calls],[8])
   calls.clear()
   no_verify=run_method({'problem':'x','gold_answer':'42'},Online(),'veri_stop',max_tokens=128,ablate_no_contrastive_verify=True,calibration={'tau_width':.9})
   self.assertFalse(no_verify.verification_triggered)
   calls.clear()
   no_compact=run_method({'problem':'x','gold_answer':'42'},Online(),'veri_stop',max_tokens=128,ablate_no_slot_compaction=True,calibration={'tau_width':.9})
   self.assertTrue(all(not compact for _,compact in calls))
 def test_esc_stops_only_on_unanimity(self):
  class Alternating(MockEngine):
   def generate_records(self,*args,**kw):
    k=kw['num_return_sequences'];i=len(self.calls);self.calls.append(1);return [TraceRecord(list(range(2)),f'\\boxed{{{"42" if j==0 else "43"}}}',2) for j in range(k)]
  e=Alternating();r=run_method({'problem':'x','gold_answer':'42'},e,'esc',max_tokens=16);self.assertEqual(len(r.traces),8)

 def test_deepconf_uses_high_is_confident_and_online_prunes(self):
  import torch
  logits=torch.tensor([[4.,1.,0.]])
  expected=-torch.log_softmax(logits,-1).topk(3).values.mean(-1)
  self.assertTrue(torch.allclose(compute_deepconf_token_conf(logits,20),expected))
  import tts_budget.methods as methods
  from unittest.mock import patch
  class Online(MockEngine):
   model=object()
   def prefill_shared_prefix(self,prompt,n): return {'past_key_values':None,'attention_mask':None,'position_ids':None,'logits':None,'prefill_tokens':1}
   def encode(self,prompt): return []
   tokenizer=type('Tok',(),{'decode':lambda self,ids,**kw:'reasoning'})()
  calls=[]
  def run_online(engine,prompt,n,budget,temp,seed,compact,cb,chunk_size=16,online_stop_reason="online_prune"):
   if cb:
    stopped,_=cb(64,list(range(n)),[[1]*64 for _ in range(n)],[[.4]*64 for _ in range(n)],[[1.]*64 for _ in range(n)],[[.1]*64 for _ in range(n)],None,None,None)
    calls.extend(stopped)
   return {'traces':[TraceRecord(list(range(64)),'\\boxed{42}',64,per_token_conf=[.4]*64,per_token_top1_prob=[.8]*64,stopped_early=(i in calls),stop_reason=(online_stop_reason if i in calls else "eos")) for i in range(n)]}
  with patch.object(methods,'_can_online',lambda e:False),patch.object(methods,'_run_online',run_online):
   r=run_method({'problem':'x','gold_answer':'42'},Online(),'deepconf',max_tokens=96,calibration={'deepconf_s':.5})
  self.assertEqual(calls,list(range(6)))
  self.assertEqual(r.total_generated_tokens,2*64+6*64)
  eos_trace=TraceRecord([1],'\\boxed{42}',1,per_token_conf=[1.5],stop_reason='eos',stopped_early=False)
  pruned_trace=TraceRecord([2],'\\boxed{99}',1,per_token_conf=[9.9],stop_reason='gconf_threshold',stopped_early=True)
  self.assertEqual(methods._official_deepconf_vote([eos_trace,pruned_trace],'math'),'42')

 def test_deer_accepts_probe_and_counts_probe_tokens(self):
  import tts_budget.methods as methods
  from unittest.mock import patch
  class Online(MockEngine):
   model=object(); tokenizer=type('Tok',(),{'decode':lambda self,ids,**kw:'Wait check' if len(ids)<=16 else 'Wait check Alternatively verify'})()
  outcomes=[]; seen=[]
  def probe(*args,**kwargs):
   score=outcomes.pop(0);p=TraceRecord([9,10],'42}',2,geom_prob=score,per_token_top1_prob=[score,score]);seen.append(p);return p
  def run_online(engine,prompt,n,budget,temp,seed,compact,cb,chunk_size=16):
   stop1,extra1=cb(16,[0],[[1]*16],[[.4]*16],[[1.]*16],[[.1]*16],None,None,None)
   self.assertEqual(extra1,2)
   stopped=stop1
   if not stopped:
    stopped,extra2=cb(32,[0],[[1]*32],[[.4]*32],[[1.]*32],[[.1]*32],None,None,None)
    self.assertEqual(extra2,2)
   rec=TraceRecord(list(range(16 if stop1 else 32)),'Wait check',16 if stop1 else 32,stopped_early=bool(stopped),stop_step=16 if stopped else None)
   return {'traces':[rec]}
  with patch.object(methods,'_run_online',run_online),patch.object(methods,'_probe',probe):
   outcomes[:]=[.99]
   accepted=run_method({'problem':'x','gold_answer':'42'},Online(),'deer',max_tokens=128,calibration={'deer_lambda':.95})
   self.assertEqual(accepted.total_generated_tokens,18)
   self.assertEqual(len(accepted.traces),1);self.assertEqual(len(accepted.aux_records),1)
   self.assertTrue(accepted.traces[0].stopped_early);self.assertEqual(accepted.pred_answer,'42')
   outcomes[:]=[.2,.2]
   rejected=run_method({'problem':'x','gold_answer':'42'},Online(),'deer',max_tokens=128,calibration={'deer_lambda':.95})
  self.assertEqual(len(seen),3)
  self.assertEqual(rejected.total_generated_tokens,36)

 def test_dynasor_and_entropy_fork_record_policy_metadata(self):
  r=run_method({'problem':'x','gold_answer':'42'},MockEngine(),'entropy_fork',max_tokens=128)
  self.assertIn('fdiv_step',r.metrics)

 def test_dynasor_requires_two_certain_equal_probes(self):
  import tts_budget.methods as methods
  from unittest.mock import patch
  class Online(MockEngine):
   model=object(); tokenizer=type('Tok',(),{'decode':lambda self,ids,**kw:'reasoning'})()
  probes=iter([TraceRecord([1],'42}',1),TraceRecord([2],'42}',1)])
  def run_online(engine,prompt,n,budget,temp,seed,compact,cb,chunk_size=16):
   a=cb(64,[0],[[1]*64],[[.4]*64],[[]],[[]],None,None,None)
   b=cb(128,[0],[[1]*128],[[.4]*128],[[]],[[]],None,None,None)
   self.assertFalse(a[0]);self.assertEqual(b[0],[0])
   return {'traces':[TraceRecord(list(range(128)),'reasoning',128,stopped_early=True)]}
  with patch.object(methods,'_run_online',run_online),patch.object(methods,'_probe',lambda *a,**k:next(probes)):
   r=run_method({'problem':'x','gold_answer':'42'},Online(),'dynasor',max_tokens=256)
  self.assertEqual(r.total_generated_tokens,130)

 def test_dynasor_uncertain_probe_veto(self):
  import tts_budget.methods as methods
  from unittest.mock import patch
  class Online(MockEngine): model=object(); tokenizer=type('Tok',(),{'decode':lambda self,ids,**kw:'reasoning'})()
  def run_online(engine,prompt,n,budget,temp,seed,compact,cb,chunk_size=16):
   cb(64,[0],[[1]*64],[[.4]*64],[[]],[[]],None,None,None)
   stopped,_=cb(128,[0],[[1]*128],[[.4]*128],[[]],[[]],None,None,None)
   self.assertEqual(stopped,[])
   return {'traces':[TraceRecord(list(range(128)),'reasoning',128)]}
  with patch.object(methods,'_run_online',run_online),patch.object(methods,'_probe',lambda *a,**k:TraceRecord([1],'Wait 42}',1)):
   run_method({'problem':'x','gold_answer':'42'},Online(),'dynasor',max_tokens=256)

 def test_spec_compress_records_margin_pruning(self):
  r=run_method({'problem':'x','gold_answer':'42'},MockEngine(),'spec_compress',max_tokens=128)
  self.assertGreaterEqual(r.width_used,1)

 def test_spec_compress_online_margin_prunes_branch(self):
  import torch
  import tts_budget.methods as methods
  from unittest.mock import patch
  class Online(MockEngine):
   model=object()
   def encode(self,prompt): return torch.tensor([[1,2]])
   def prefill_shared_prefix(self,prompt,n): return {}
   tokenizer=type('Tok',(),{'decode':lambda self,ids,**kw:'\\boxed{42}'})()
  def prefix(*a,**k):
   return TraceRecord(list(range(32)),'work',32,per_token_entropy=[.5]*32)
  observed=[]
  def shared(engine,ids,n,budget,temp,seed,compact,callback=None,chunk_size=16,**kwargs):
   stopped,spent=callback(16,list(range(n)),[[1]*16 for _ in range(n)],[[.4]*16 for _ in range(n)],[[1.]*16 for _ in range(n)],[[.01]*16 for _ in range(n)],None,None,None)
   observed.append((n,stopped,spent))
   return {'traces':[TraceRecord(list(range(16)),'\\boxed{42}',16,stopped_early=(i in stopped)) for i in range(n)]}
  with patch.object(methods,'_trace',lambda *a,**k:[prefix()]),patch.object(methods,'_shared_decode',shared):
   r=run_method({'problem':'x','gold_answer':'42'},Online(),'spec_compress',max_tokens=100,calibration={'margin_tau':.1})
  self.assertEqual(observed,[(2,[0],0)])
  self.assertEqual(r.total_generated_tokens,32+32)

 def test_veri_stop_consecutive_probes_require_tau_depth(self):
  import torch
  import tts_budget.methods as methods
  from unittest.mock import patch
  class Online(MockEngine):
   model=object()
   def encode(self,prompt): return torch.tensor([[1,2]])
   def prefill_shared_prefix(self,prompt,n): return {}
   tokenizer=type('Tok',(),{'decode':lambda self,ids,**kw:'step 1\n\nstep 2'})()
  stopped_seen=[]
  def run_online(engine,prompt,n,budget,temp,seed,compact,cb,chunk_size=16):
   for step in (64,80):
    stopped,_=cb(step,list(range(n)),[[1]*step for _ in range(n)],[[.4]*step for _ in range(n)],[[1.]*32+[.1]*(step-32) for _ in range(n)],[[.1]*step for _ in range(n)],None,None,None)
    stopped_seen.extend(stopped)
   return {'traces':[TraceRecord(list(range(80)),'\\boxed{42}',80,per_token_conf=[.5]*80,per_token_top1_prob=[.5]*80) for _ in range(n)]}
  def shared(engine,prompt_ids,n,budget,temp,seed,compact,cb=None,chunk_size=16,**kwargs):
   return run_online(engine,prompt_ids,n,budget,temp,seed,compact,cb,chunk_size)
  low_probe=lambda *a,**k:TraceRecord([1],'42}',1,geom_prob=.2)
  with patch.object(methods,'_shared_decode',shared),patch.object(methods,'_probe',low_probe),patch.object(methods,'prefill_shared_prefix',lambda *a,**k:{'past_key_values':None,'attention_mask':torch.ones((8,1),dtype=torch.long),'position_ids':torch.zeros((8,1),dtype=torch.long),'logits':torch.zeros((8,2))}):
   r=run_method({'problem':'x','gold_answer':'42'},Online(),'veri_stop',max_tokens=128,calibration={'tau_width':.9,'tau_depth':.8})
  self.assertEqual(stopped_seen,[])
  self.assertFalse(r.depth_stopped)

 def test_spec_compress_excludes_prefix_and_pruned_branches_from_vote(self):
  import torch
  import tts_budget.methods as methods
  from unittest.mock import patch
  class Online(MockEngine):
   model=object()
   def encode(self,prompt): return torch.tensor([[1,2]])
   def prefill_shared_prefix(self,prompt,n): return {}
   tokenizer=type('Tok',(),{'decode':lambda self,ids,**kw:'\\boxed{42}' if 100 in ids else '\\boxed{7}'})()
  prefix_rec=TraceRecord(list(range(32)),'\\boxed{99}',32,per_token_entropy=[.5]*32)
  def shared(engine,ids,n,budget,temp,seed,compact,callback=None,chunk_size=16,**kwargs):
   self.assertEqual(kwargs.get('online_stop_reason'),'margin_prune')
   t0=TraceRecord([100],'\\boxed{42}',1,stop_reason='eos',per_token_margin=[.9])
   t1=TraceRecord([200],'\\boxed{7}',1,stop_reason='margin_prune',stopped_early=True,per_token_margin=[.01])
   return {'traces':[t0,t1]}
  with patch.object(methods,'_trace',lambda *a,**k:[prefix_rec]),patch.object(methods,'_shared_decode',shared):
   r=run_method({'problem':'x','gold_answer':'42'},Online(),'spec_compress',max_tokens=100,calibration={'margin_tau':.1})
  self.assertEqual(len(r.aux_records),1)
  self.assertEqual(r.aux_records[0].text,'\\boxed{99}')
  self.assertEqual(r.pred_answer,'42')
  self.assertTrue(r.correct)
  self.assertEqual(r.total_generated_tokens,32+2)

 def test_spec_compress_margin_stop_keeps_last_active_and_no_fallback(self):
  import torch
  import tts_budget.methods as methods
  from unittest.mock import patch
  class Online(MockEngine):
   model=object()
   def encode(self,prompt): return torch.tensor([[1,2]])
   def prefill_shared_prefix(self,prompt,n): return {}
   tokenizer=type('Tok',(),{'decode':lambda self,ids,**kw:'\\boxed{7}'})()
  prefix_rec=TraceRecord(list(range(32)),'reason',32,per_token_entropy=[.5]*32)
  captured_stopped=[]
  def shared(engine,ids,n,budget,temp,seed,compact,callback=None,chunk_size=16,**kwargs):
   stopped,_=callback(1,[0,1,2,3],None,None,None,[[.01],[.01],[.01],[.01]],None,None,None)
   captured_stopped.extend(stopped)
   return {'traces':[TraceRecord([200],'\\boxed{7}',1,stop_reason='margin_prune',stopped_early=True,per_token_margin=[.01]) for _ in range(2)]}
  with patch.object(methods,'_trace',lambda *a,**k:[prefix_rec]),patch.object(methods,'_shared_decode',shared):
   r=run_method({'problem':'x','gold_answer':'7'},Online(),'spec_compress',max_tokens=100,calibration={'margin_tau':.5})
  self.assertEqual(captured_stopped,[0,1,2])
  self.assertEqual(r.pred_answer,'')
  self.assertFalse(r.correct)

 def test_entropy_fork_reuses_exact_prefix_and_records_fdiv(self):
  import torch
  import tts_budget.methods as methods
  from unittest.mock import patch
  class Online(MockEngine):
   model=object()
   def encode(self,prompt): return torch.tensor([[10,11]])
   def prefill_shared_prefix(self,prompt,n): return {}
   tokenizer=type('Tok',(),{'decode':lambda self,ids,**kw:'\\boxed{42}'})()
  primary=TraceRecord(list(range(40)),'reason',40,per_token_entropy=[float(i) for i in range(40)])
  seen=[]
  def shared(engine,ids,n,budget,temp,seed,compact,callback=None,chunk_size=16,**kwargs):
   seen.append((ids.tolist(),n,temp))
   return {'traces':[TraceRecord([80,81],'\\boxed{42}',2) for _ in range(n)]}
  with patch.object(methods,'_trace',lambda *a,**k:[primary]),patch.object(methods,'_shared_decode',shared),patch.object(methods,'prefill_prefix_tokens',lambda *a,**k:{}):
   r=run_method({'problem':'x','gold_answer':'42'},Online(),'entropy_fork',max_tokens=100)
  self.assertEqual(seen[0][0][0][:2],[10,11]);self.assertEqual(seen[0][0][0][-1],31)
  self.assertEqual(seen[0][1:],(4,.7));self.assertEqual(r.metrics['fdiv_step'],32)

 def test_fail_closed_none_sentinel_disables_all_guards(self):
  import torch
  import tts_budget.methods as methods
  from unittest.mock import patch
  # Unseen high confidence 0.9 must NOT trigger tau_width early exit when calibrated tau_width is None.
  class HighConfEngine(MockEngine):
   def generate_records(self,prompt,max_new_tokens,temperature,num_return_sequences,seed):
    return [TraceRecord(list(range(4)),'\\boxed{42}',4,per_token_entropy=[.05]*4,per_token_conf=[.9]*4,per_token_margin=[.9]*4,per_token_top1_prob=[.99]*4) for _ in range(num_return_sequences)]
  r_w=run_method({'problem_id':'p','problem':'x','gold_answer':'42'},HighConfEngine(),'veri_stop',calibration={'tau_width':None,'tau_depth':None},max_tokens=64)
  self.assertFalse(r_w.width_early_exited);self.assertEqual(r_w.width_used,8);self.assertFalse(r_w.depth_stopped)
  # Unseen high geom_prob 0.99 must NOT trigger tau_depth stop when tau_depth is None.
  class Online(MockEngine):
   model=object()
   def encode(self,prompt): return torch.tensor([[1,2]])
   def prefill_shared_prefix(self,prompt,n): return {}
   tokenizer=type('Tok',(),{'decode':lambda self,ids,**kw:'Wait check \\boxed{42}'})()
  stopped_depth=[]
  def shared_depth(engine,prompt_ids,n,budget,temp,seed,compact,cb=None,chunk_size=16,**kwargs):
   if cb:
    for step in (64,80):
     st,_=cb(step,list(range(n)),[[1]*step for _ in range(n)],[[.9]*step for _ in range(n)],[[1.]*32+[.1]*(step-32) for _ in range(n)],[[.5]*step for _ in range(n)],None,None,None)
     stopped_depth.extend(st)
   return {'traces':[TraceRecord(list(range(80)),'\\boxed{42}',80,per_token_conf=[.9]*80,per_token_top1_prob=[.99]*80) for _ in range(n)]}
  with patch.object(methods,'_shared_decode',shared_depth),patch.object(methods,'_probe',lambda *a,**k:TraceRecord([1],'42}',1,geom_prob=.99)),patch.object(methods,'prefill_shared_prefix',lambda *a,**k:{'past_key_values':None,'attention_mask':torch.ones((8,1),dtype=torch.long),'position_ids':torch.zeros((8,1),dtype=torch.long),'logits':torch.zeros((8,2))}):
   r_d=run_method({'problem':'x','gold_answer':'42'},Online(),'veri_stop',max_tokens=128,calibration={'tau_width':None,'tau_depth':None})
  self.assertEqual(stopped_depth,[]);self.assertFalse(r_d.depth_stopped);self.assertFalse(r_d.width_early_exited)
  # Unseen high mean_max_prob 0.99 must NOT trigger deer early exit when deer_lambda is None.
  stopped_deer=[]
  def run_deer_online(engine,prompt,n,budget,temp,seed,compact,cb,chunk_size=16):
   st,_=cb(16,[0],[[1]*16],[[.9]*16],[[1.]*16],[[.5]*16],None,None,None)
   stopped_deer.extend(st)
   return {'traces':[TraceRecord(list(range(16)),'Wait check',16,stopped_early=bool(st))]}
  with patch.object(methods,'_run_online',run_deer_online),patch.object(methods,'_probe',lambda *a,**k:TraceRecord([9,10],'42}',2,geom_prob=.99,per_token_top1_prob=[.99,.99])):
   r_deer=run_method({'problem':'x','gold_answer':'42'},Online(),'deer',max_tokens=128,calibration={'deer_lambda':None})
  self.assertEqual(stopped_deer,[]);self.assertFalse(r_deer.depth_stopped)
