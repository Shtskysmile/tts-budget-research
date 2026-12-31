import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import unittest
try:
 import torch,transformers
 from tts_budget.engine import batched_decode_with_compaction,batch_logits_metrics,kv_slice,run_kv_shared_probe
 AVAILABLE=True
except Exception:AVAILABLE=False
@unittest.skipUnless(AVAILABLE,'torch and transformers are optional')
class PaddingTests(unittest.TestCase):
 def test_left_padding_logits_metrics_match_singleton(self):
  config=transformers.GPT2Config(vocab_size=31,n_positions=32,n_embd=16,n_layer=1,n_head=2,pad_token_id=0,bos_token_id=1,eos_token_id=2)
  model=transformers.GPT2LMHeadModel(config).eval();rows=[[1,2,3],[1,4],[5,6,7,8],[9]];ids=torch.zeros((4,4),dtype=torch.long);mask=torch.zeros_like(ids)
  for i,row in enumerate(rows):ids[i,-len(row):]=torch.tensor(row);mask[i,-len(row):]=1
  logits,met=batch_logits_metrics(model,ids,mask)
  for i,row in enumerate(rows):
   a,m=batch_logits_metrics(model,torch.tensor([row]),torch.ones((1,len(row)),dtype=torch.long));torch.testing.assert_close(logits[i],a[0],atol=1e-4,rtol=1e-4)
 def test_forced_eos_evicts_every_row(self):
  class Tiny:
   config=type('C',(),{'eos_token_id':2})()
   def __call__(self, input_ids, attention_mask, position_ids, past_key_values=None, use_cache=True, **kw):
    b,s=input_ids.shape;logits=torch.full((b,s,5),-100.,device=input_ids.device);logits[:,:,-3]=100.
    key=torch.zeros((b,1,s,2),device=input_ids.device);value=key.clone()
    if past_key_values is not None:
     key=torch.cat((past_key_values[0][0],key),-2);value=torch.cat((past_key_values[0][1],value),-2)
    return type('O',(),{'logits':logits,'past_key_values':((key,value),)})()
  result=batched_decode_with_compaction(Tiny(),torch.tensor([[1,3],[0,4]]),torch.tensor([[1,1],[0,1]]),5,True)
  self.assertEqual(result['token_ids'],[[2],[2]]);self.assertEqual(result['slot_compaction_events'],2)
  reference=batched_decode_with_compaction(Tiny(),torch.tensor([[1,3],[0,4]]),torch.tensor([[1,1],[0,1]]),5,False)
  self.assertEqual(reference['token_ids'],result['token_ids']);self.assertEqual(reference['slot_compaction_events'],0)
 def test_compaction_outputs_match(self):
  config=transformers.GPT2Config(vocab_size=23,n_positions=32,n_embd=16,n_layer=1,n_head=2,eos_token_id=2,pad_token_id=0,bos_token_id=1)
  model=transformers.GPT2LMHeadModel(config).eval();ids=torch.tensor([[1,3],[0,4]]);mask=torch.tensor([[1,1],[0,1]])
  a=batched_decode_with_compaction(model,ids,mask,5,True);b=batched_decode_with_compaction(model,ids,mask,5,False);self.assertEqual(a['token_ids'],b['token_ids'])
 def test_online_stop_marks_and_compacts_rows(self):
  class Tiny:
   config=type('C',(),{'eos_token_id':None})()
   def __call__(self,input_ids,attention_mask,position_ids,past_key_values=None,use_cache=True,**kw):
    b,s=input_ids.shape;logits=torch.zeros((b,s,5));logits[:,:,3]=5
    key=torch.zeros((b,1,s,2));value=key.clone()
    if past_key_values is not None:
     key=torch.cat((past_key_values[0][0],key),-2);value=torch.cat((past_key_values[0][1],value),-2)
    return type('O',(),{'logits':logits,'past_key_values':((key,value),)})()
  observed=[]
  def stop(step,active,emitted,conf,ent,margin,cache,mask,pos):
   observed.append((step,list(active),cache[0][0].shape[0]))
   return ([active[0]] if step==2 and active else []),3
  result=batched_decode_with_compaction(Tiny(),torch.tensor([[1],[1]]),torch.ones((2,1),dtype=torch.long),4,True,chunk_size=2,online_stop_fn=stop)
  self.assertTrue(result['traces'][0].stopped_early);self.assertEqual(result['traces'][0].stop_step,2)
  self.assertEqual(result['slot_compaction_events'],1);self.assertEqual(result['probe_tokens'],6)
  self.assertEqual(observed,[(2,[0,1],2),(4,[1],1)])
 def test_kv_slice_is_single_row_probe_safe(self):
  class Tiny:
   config=type('C',(),{'eos_token_id':None})()
   def __call__(self,input_ids,attention_mask,position_ids,past_key_values=None,use_cache=True,**kw):
    b,s=input_ids.shape;logits=torch.zeros((b,s,5));logits[:,:,3]=5
    key=torch.zeros((b,1,s,2));value=key.clone()
    if past_key_values is not None:
     key=torch.cat((past_key_values[0][0],key),-2);value=torch.cat((past_key_values[0][1],value),-2)
    return type('O',(),{'logits':logits,'past_key_values':((key,value),)})()
  model=Tiny();cache=((torch.zeros((2,1,3,2)),torch.zeros((2,1,3,2))),)
  sliced=kv_slice(cache,1);self.assertEqual(sliced[0][0].shape[0],1)
  r=run_kv_shared_probe(model,sliced,torch.ones((1,3),dtype=torch.long),torch.tensor([[0,1,2]]),torch.tensor([[1]]),max_new_tokens=2)
  self.assertEqual(len(r.token_ids),2)
 def test_kv_shared_probe_balanced_braces_fraction(self):
  pieces=['\\frac{','1','}','{','2','}','}','extra']
  tok=type('Tok',(),{'decode':lambda self,ids,**kw:''.join(pieces[i] for i in ids)})()
  class SeqModel:
   config=type('C',(),{'eos_token_id':None})()
   def __init__(self):self.i=0
   def __call__(self,input_ids,attention_mask,position_ids,past_key_values=None,use_cache=True,**kw):
    b,s=input_ids.shape;logits=torch.full((b,s,len(pieces)),-100.);logits[:,:,-len(pieces)+min(self.i,len(pieces)-1)]=100.;self.i+=1
    key=torch.zeros((b,1,s,2));value=key.clone()
    if past_key_values is not None:
     key=torch.cat((past_key_values[0][0],key),-2);value=torch.cat((past_key_values[0][1],value),-2)
    return type('O',(),{'logits':logits,'past_key_values':((key,value),)})()
  cache=((torch.zeros((1,1,2,2)),torch.zeros((1,1,2,2))),)
  r=run_kv_shared_probe(SeqModel(),cache,torch.ones((1,2),dtype=torch.long),torch.tensor([[0,1]]),torch.tensor([[0]]),max_new_tokens=10,tokenizer=tok)
  self.assertEqual(r.stop_reason,'brace_close')
  self.assertEqual(r.stop_step,7)
  self.assertEqual(r.text,'\\frac{1}{2}}')
