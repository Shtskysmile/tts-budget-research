import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import json, tempfile, unittest
from pathlib import Path
from tts_budget.datasets import normalized_problem_hash,assert_zero_overlap,_norm_record,validate_records
from tts_budget.parsing import extract_answer,extract_explicit_answer,extract_boxed_continuation,answers_equivalent,classify_error
from tts_budget.telemetry import DIAGNOSTIC_DEFAULT,mcnemar_p,paired_bootstrap_ci,TelemetryWriter,check_gate
from tts_budget.calibration import calibration_metrics,fit_calibration,_risk_threshold
class ParsingTests(unittest.TestCase):
 def test_parsing_structures_and_empty(self):
  self.assertEqual(extract_answer('The final answer is 3.75.'),'3.75')
  self.assertFalse(answers_equivalent('(1,2)','(9,2)'))
  self.assertFalse(answers_equivalent('','42'))
  with self.assertRaises(ValueError):answers_equivalent('','')
  self.assertEqual(extract_answer('Answer: (C)','arc_c'),'C')
  self.assertEqual(extract_answer('\\boxed{\\frac{1}{2}}'),' (1)/(2)'.strip())
  self.assertEqual(extract_boxed_continuation('42}'),'42')
  self.assertEqual(extract_boxed_continuation('\\frac{1}{2}}'),' (1)/(2)'.strip())
  self.assertEqual(extract_explicit_answer('Let us think carefully.'),'')
  self.assertEqual(extract_explicit_answer('Step 1. The final answer is 7.'),'7')
  self.assertEqual(extract_explicit_answer('Answer: \\boxed{42}'),'42')
 def test_error_classes(self):
  self.assertEqual(classify_error('','42'),'format');self.assertEqual(classify_error('bad','42',truncated=True),'truncation');self.assertEqual(classify_error('answer 3','42'),'arithmetic');self.assertEqual(classify_error('answer yes','42'),'logic_break')
class DatasetTests(unittest.TestCase):
 def test_overlap_and_normalization(self):
  self.assertEqual(normalized_problem_hash(' A  B\n'),normalized_problem_hash('a b'))
  raw='Compute 12 + 30.'
  verl="Solve the following math problem: Compute 12 + 30. Let's think step by step and output the final answer within \\boxed{}."
  self.assertEqual(normalized_problem_hash(raw),normalized_problem_hash(verl))
  with self.assertRaises(ValueError):assert_zero_overlap(['A'],['a'])
  self.assertEqual(_norm_record('gsm8k',{'prompt':[{'content':'Q'}],'reward_model':{'ground_truth':'4'}},0)['answer'],'4')
  class ArrayLike:
   def __bool__(self):raise AssertionError('ambiguous truth check')
   def __iter__(self):return iter([{'content':'Array question'}])
  self.assertEqual(_norm_record('gsm8k',{'prompt':ArrayLike(),'extra_info':{'answer':'7'}},1)['problem'],'Array question')
  self.assertEqual(_norm_record('arc_c',{'question':'Q','choices':[{'label':'A','text':'x'}],'answerKey':'A'},0)['problem'],'Q\n(A) x')
  verl_math=_norm_record('math500',{'prompt':[{'role':'user','content':'Solve 2+2'}],'reward_model':{'ground_truth':'4'},'extra_info':{'index':'m1'},'level':1},0)
  self.assertEqual(verl_math['problem'],'Solve 2+2');self.assertEqual(verl_math['gold_answer'],'4');self.assertEqual(verl_math['difficulty_level'],1)
  with self.assertRaises(ValueError):validate_records([{'problem_id':'x','problem':'Q','gold_answer':'1'},{'problem_id':'x','problem':'R','gold_answer':'2'}])
 def test_prompt_text_ignores_system_message(self):
  from tts_budget.datasets import _prompt_text,problem_text
  with_sys=[{'role':'system','content':'You are a helpful math tutor.'},{'role':'user','content':'What is 6*7?'}]
  without_sys=[{'role':'user','content':'What is 6*7?'}]
  self.assertEqual(_prompt_text(with_sys),'What is 6*7?')
  self.assertEqual(normalized_problem_hash(problem_text({'prompt':with_sys})),normalized_problem_hash(problem_text({'prompt':without_sys})))
  self.assertEqual(normalized_problem_hash(problem_text({'prompt':with_sys})),normalized_problem_hash('What is 6*7?'))
class CalibrationTests(unittest.TestCase):
 def test_metrics_threshold_range_and_overlap(self):
  self.assertEqual(calibration_metrics([.1,.9],[False,True])['auroc_conf_vs_correct'],1)
  items=[{'problem':f'q{i}','gold_answer':'1'} for i in range(250)]
  with tempfile.TemporaryDirectory() as d:
   r=fit_calibration(items,[{'problem':f't{i}','gold_answer':'1'} for i in range(3)],scores={'confidence':[.8]*250,'width_confidence':[4.5]*250,'deepconf':[4.5]*250,'correct':[True]*240+[False]*10,'margin':[3.2]*250},out_path=Path(d)/'c.json')
   # All 250 tied at 0.8 with 10 errors -> (10+1)/(250+1)=0.0438 > 0.04 -> fail-closed None.
   self.assertIsNone(r['tau_depth']);self.assertIsNone(r['tau_width']);self.assertIsNone(r['deer_lambda'])
   self.assertEqual(r['n_cal'],250)
   self.assertGreater(r['deepconf_s'],1.0);self.assertGreater(r['margin_tau'],1.0)
   self.assertIsNone(_risk_threshold([0.5,0.6],[True,True],0.04))
   # With explicit width_errors having 0 errors, tau_width is feasible while tau_depth stays None.
   r2=fit_calibration(items,[{'problem':f't{i}','gold_answer':'1'} for i in range(3)],scores={'confidence':[.8]*250,'width_confidence':[4.5]*250,'deepconf':[4.5]*250,'correct':[True]*240+[False]*10,'width_errors':[False]*250,'margin':[3.2]*250},out_path=Path(d)/'c2.json')
   self.assertIsNone(r2['tau_depth']);self.assertEqual(r2['tau_width'],4.5);self.assertEqual(r2['width_premature_exit_error_rate'],0.0)
 def test_crc_feasibility_and_fail_closed(self):
  # Exact CRC: (bad + 1) / (n + 1) <= delta over ALL n examples.
  scores=[i/250.0 for i in range(250)]
  # 0 errors: threshold goes all the way down to 0.0.
  self.assertEqual(_risk_threshold(scores,[False]*250,0.04),0.0)
  # 5 low-score errors out of 250: (5+1)/(250+1) = 6/251 <= 0.04 -> threshold reaches 0.0.
  errs_low=[True]*5+[False]*245
  self.assertEqual(_risk_threshold(scores,errs_low,0.04),0.0)
  # All 250 examples are errors at 0.8 -> returns None (unconditional fail-closed sentinel).
  self.assertIsNone(_risk_threshold([0.8]*250,[True]*250,0.04))
  # 50 errors distributed uniformly (every 5th index): top 9 errors stay within (9+1)/251 <= 0.04,
  # so exact CRC stops at i=201 (score=201/250=0.804) before i=200 (10th error from top).
  errs_high=[i%5==0 for i in range(250)]
  self.assertAlmostEqual(_risk_threshold(scores,errs_high,0.04),201/250.0)
  # Tie group atomicity: 10 errors tied at 0.8 with 10 non-errors -> (10+1)/251 > 0.04 -> None.
  tie_scores=[0.8]*20+[0.5]*230
  tie_errs_fail=[True]*10+[False]*10+[False]*230
  self.assertIsNone(_risk_threshold(tie_scores,tie_errs_fail,0.04))
  # Tie group boundary: 9 errors tied at 0.8 + 1 error at 0.7 -> commits 0.8, rejects 0.7.
  tie_scores_ok=[0.8]*19+[0.7]+[0.5]*230
  tie_errs_ok=[True]*9+[False]*10+[True]+[False]*230
  self.assertEqual(_risk_threshold(tie_scores_ok,tie_errs_ok,0.04),0.8)
  # Exact minimum sample boundary at delta=0.04: n=23 fails closed (None), n=24 succeeds (0.5).
  self.assertIsNone(_risk_threshold([0.5]*23,[False]*23,0.04))
  self.assertEqual(_risk_threshold([0.5]*24,[False]*24,0.04),0.5)
 def test_risk_threshold_rejects_non_finite_scores(self):
  for bad in (float('nan'),float('inf'),float('-inf')):
   with self.assertRaises(ValueError):
    _risk_threshold([0.9,bad,0.5],[False,False,False],0.04)
class TelemetryTests(unittest.TestCase):
 def test_resume_truncation_and_identity(self):
  with tempfile.TemporaryDirectory() as d:
   w=TelemetryWriter(d,{'method':'x','seed':1});w.write_problem({'problem_id':'a'})
   with (Path(d)/'metrics.jsonl').open('a') as f:f.write('{bad')
   w2=TelemetryWriter(d,{'method':'x','seed':1},resume=True);self.assertEqual(len(w2.rows),1)
   with self.assertRaises(ValueError):TelemetryWriter(d,{'method':'x','seed':2},resume=True)
 def test_resume_rejects_content_fingerprint_mismatch(self):
  base={'method':'veri_stop','model':'m','dataset':'math500','split':'poc200','seed':0,'dtype':'float32','batch_size':1,'max_tokens':512,'prompt_sha256':'a'*64,'calibration_path':'cal.json','calibration_sha256':'b'*64}
  with tempfile.TemporaryDirectory() as d:
   w=TelemetryWriter(d,base);w.write_problem({'problem_id':'p1'})
   TelemetryWriter(d,base,resume=True)
   for field,bad_val in (('calibration_sha256','c'*64),('max_tokens',384),('prompt_sha256','d'*64)):
    with self.assertRaises(ValueError):
     TelemetryWriter(d,{**base,field:bad_val},resume=True)
 def test_stats_cohort_and_gate(self):
  self.assertGreaterEqual(mcnemar_p([1,0],[0,0]),0);self.assertEqual(len(paired_bootstrap_ci([1,0],[0,0],100)),2)
  d={'calibration':{'auroc_conf_vs_correct':.8,'sha256_overlap_count':0},'overthinking_dynamics':{'premature_exit_error_rate':0},'delta_vs_baseline':{'acc_delta_pp':-99,'tok_reduction_pct':30}}
  self.assertFalse(check_gate(d,[{}]*200)['passed'])
  ok={'calibration':{'auroc_conf_vs_correct':.8,'sha256_overlap_count':0},'overthinking_dynamics':{'premature_exit_error_rate':.01},'delta_vs_baseline':{'acc_delta_pp':.5,'tok_reduction_pct':20.}}
  self.assertTrue(check_gate(ok,[{'problem_id':f'p{i}'} for i in range(200)])['passed'])
  self.assertFalse(check_gate(ok,[{'problem_id':'dup'} for _ in range(200)])['passed'])
  no_pe={'calibration':{'auroc_conf_vs_correct':.8,'sha256_overlap_count':0},'overthinking_dynamics':{},'delta_vs_baseline':{'acc_delta_pp':.5,'tok_reduction_pct':20.}}
  self.assertFalse(check_gate(no_pe,[{'problem_id':f'p{i}'} for i in range(200)])['passed'])
  self.assertIsNone(DIAGNOSTIC_DEFAULT['overthinking_dynamics']['premature_exit_error_rate'])
  dup_over=check_gate(ok,[{'problem_id':f'p{i}'} for i in range(200)]+[{'problem_id':'p0'}])
  self.assertFalse(dup_over['passed']);self.assertIn('DUPLICATE_PROBLEM_IDS',dup_over['flags'])
  with tempfile.TemporaryDirectory() as d:
   w=TelemetryWriter(d,{'method':'m','seed':0})
   w.write_problem({'problem_id':'a','depth_stopped':True,'width_early_exited':False,'correct':False})
   w.write_problem({'problem_id':'b','depth_stopped':False,'width_early_exited':True,'correct':True})
   w.finalize()
   diag=json.loads((Path(d)/'layer_diagnostics.json').read_text())
   self.assertAlmostEqual(diag['overthinking_dynamics']['premature_exit_error_rate'],0.5)
 def test_cli_eval_and_compare_end_to_end(self):
  from unittest.mock import patch
  import tts_budget.cli as cli
  from tts_budget.engine import TraceRecord
  class FakeTok:
   def decode(self,ids,**kw):return '\\boxed{42}'
  class FakeModel:
   def parameters(self):return []
  class FakeEngine:
   model=FakeModel();tokenizer=FakeTok()
   def generate_records(self,prompt,max_new_tokens=512,temperature=0.,num_return_sequences=1,seed=None,enable_slot_compaction=True):
    return [TraceRecord([1,2],'\\boxed{42}',2,prefill_tokens=5,per_token_entropy=[.1,.1],per_token_conf=[4.0,4.0],per_token_margin=[2.0,2.0],per_token_top1_prob=[.9,.9]) for _ in range(num_return_sequences)]
  rows=[{'problem_id':'p1','problem':'What is 6*7?','gold_answer':'42','answer':'42','difficulty_level':1}]
  with tempfile.TemporaryDirectory() as d:
   run_dir=Path(d)/'cand';base_dir=Path(d)/'base';cmp_dir=Path(d)/'cmp'
   with patch.object(cli,'load_dataset',lambda *a,**k:rows),patch.object(cli,'_engine',lambda a:FakeEngine()):
    rc=cli.main(['eval','--dataset','math500','--method','greedy','--output',str(run_dir),'--limit','1'])
    self.assertEqual(rc,0)
    rc2=cli.main(['eval','--dataset','math500','--method','greedy','--output',str(base_dir),'--limit','1'])
    self.assertEqual(rc2,0)
   rc3=cli.main(['compare','--run-dir',str(run_dir),'--baseline-dir',str(base_dir),'--output',str(cmp_dir)])
   self.assertEqual(rc3,0)
   diag=json.loads((run_dir/'layer_diagnostics.json').read_text())
   self.assertIn('acc_delta_pp',diag['delta_vs_baseline'])
   summ=json.loads((run_dir/'summary.json').read_text())
   self.assertIn('base',summ['paired_stats_vs_baselines'])
 def test_health_check_float_boundary_49_of_50(self):
  from unittest.mock import patch
  import torch
  import tts_budget.cli as cli
  import tts_budget.engine as engine_mod
  from tts_budget.engine import TraceRecord
  rows=[{'problem_id':f'p{i}','problem':f'q{i}','gold_answer':'42','answer':'42'} for i in range(50)]
  class FakeTok:
   pad_token_id=0
   def decode(self,ids,**kw):return '\\boxed{42}'
  class FakeEngine:
   def __init__(self,dtype):
    self.dtype=dtype;self.model=object();self.tokenizer=FakeTok();self.device=torch.device('cpu');self._idx=0
   def encode(self,prompt):return torch.tensor([[1,2]],dtype=torch.long)
   def generate_records(self,prompt,max_new_tokens=512,temperature=0.,num_return_sequences=1,seed=None,enable_slot_compaction=True):
    ans='43' if (self.dtype=='bfloat16' and self._idx==0) else '42'
    self._idx+=1
    return [TraceRecord([1,2],f'\\boxed{{{ans}}}',2,prefill_tokens=2) for _ in range(num_return_sequences)]
  def fake_batched(model,ids,mask,**kw):
   return {'token_ids':[[1,2] for _ in range(ids.shape[0])],'slot_compaction_events':1}
  with tempfile.TemporaryDirectory() as d:
   out_file=Path(d)/'health_report.json'
   with patch.object(cli,'load_dataset',lambda *a,**k:rows),patch.object(cli,'_engine',lambda a:FakeEngine(a.dtype)),patch.object(engine_mod,'batched_decode_with_compaction',fake_batched):
    rc=cli.main(['health-check','--dtypes','float32,bfloat16','--limit','50','--output',str(out_file)])
   self.assertEqual(rc,0)
   rep=json.loads(out_file.read_text())
   self.assertAlmostEqual(rep['max_drift_vs_float32'],1.0-49/50)
   self.assertFalse(rep['drift_exceeded'])
   self.assertEqual(rep['recommended_dtype'],'bfloat16')
 def test_health_check_bf16_padding_drift_falls_back_to_fp32(self):
  from unittest.mock import patch
  import torch
  import tts_budget.cli as cli
  import tts_budget.engine as engine_mod
  from tts_budget.engine import TraceRecord
  rows=[{'problem_id':f'p{i}','problem':f'q{i}','gold_answer':'42','answer':'42'} for i in range(4)]
  class FakeTok:
   pad_token_id=0
   def decode(self,ids,**kw):return '\\boxed{42}'
  class FakeEngine:
   def __init__(self,dtype):
    self.dtype=dtype;self.model=dtype;self.tokenizer=FakeTok();self.device=torch.device('cpu')
   def encode(self,prompt):return torch.tensor([[1,2]],dtype=torch.long)
   def generate_records(self,prompt,max_new_tokens=512,temperature=0.,num_return_sequences=1,seed=None,enable_slot_compaction=True):
    return [TraceRecord([1,2],'\\boxed{42}',2,prefill_tokens=2) for _ in range(num_return_sequences)]
  def fake_batched(model,ids,mask,**kw):
   # Simulate bfloat16 B=1 vs B=4 left-padding compaction token drift while float32 passes.
   toks=[[1,99] for _ in range(ids.shape[0])] if model=='bfloat16' else [[1,2] for _ in range(ids.shape[0])]
   return {'token_ids':toks,'slot_compaction_events':1}
  with tempfile.TemporaryDirectory() as d:
   out_file=Path(d)/'health_report.json'
   with patch.object(cli,'load_dataset',lambda *a,**k:rows),patch.object(cli,'_engine',lambda a:FakeEngine(a.dtype)),patch.object(engine_mod,'batched_decode_with_compaction',fake_batched):
    rc=cli.main(['health-check','--dtypes','bfloat16,float32','--limit','4','--output',str(out_file)])
   self.assertEqual(rc,0)
   rep=json.loads(out_file.read_text())
   self.assertFalse(rep['bfloat16']['padding_compaction_equivalent'])
   self.assertFalse(rep['bfloat16']['padding_ok'])
   self.assertTrue(rep['float32']['padding_compaction_equivalent'])
   self.assertTrue(rep['float32']['padding_ok'])
   self.assertEqual(rep['recommended_dtype'],'float32')
 def test_sharded_calibration_and_merge_end_to_end(self):
  from unittest.mock import patch
  import tts_budget.cli as cli
  from tts_budget.engine import TraceRecord
  cal_items=[{'problem_id':f'cal_{i}','problem':f'Compute {i} + 1','gold_answer':str(i+1),'answer':str(i+1)} for i in range(250)]
  test_items=[{'problem_id':f'test_{i}','problem':f'Compute {1000+i} + 2','gold_answer':str(1002+i),'answer':str(1002+i)} for i in range(10)]
  class FakeEngine:
   def generate_records(self,prompt,max_new_tokens=384,temperature=0.,num_return_sequences=1,seed=None,enable_slot_compaction=True):
    num=int(prompt.split()[1])
    ans=str(num+1) if num<240 else str(num+99)
    p1=0.92 if num<240 else 0.45
    conf=4.2 if num<240 else 1.1
    mg=2.5 if num<240 else 0.4
    return [TraceRecord([1,2,3],f'\\boxed{{{ans}}}',3,prefill_tokens=4,per_token_entropy=[.1,.1,.1],per_token_conf=[conf,conf,conf],per_token_margin=[mg,mg,mg],per_token_top1_prob=[p1,p1,p1]) for _ in range(num_return_sequences)]
  def fake_load(dataset,split,*a,**kw):
   return cal_items if split=='cal' else test_items
  with tempfile.TemporaryDirectory() as d:
   d=Path(d)
   single_out=d/'single_cal.json'
   merged_out=d/'merged_cal.json'
   with patch.object(cli,'load_dataset',fake_load),patch.object(cli,'_engine',lambda a:FakeEngine()):
    rc=cli.main(['calibrate','--dataset','math500','--model','m','--n-cal','250','--max-tokens','384','--output',str(single_out)])
    self.assertEqual(rc,0)
    shard_paths=[]
    for i in range(8):
     sp=d/f'shard_{i}.json'
     shard_paths.append(str(sp))
     rc=cli.main(['calibrate','--dataset','math500','--model','m','--n-cal','250','--max-tokens','384','--num-shards','8','--shard-idx',str(i),'--output',str(sp)])
     self.assertEqual(rc,0)
     prog=Path(f'{sp}.shard{i}.jsonl')
     self.assertTrue(prog.exists())
     # Re-running the same shard should resume cleanly without touching the engine.
     with patch.object(cli,'_engine',side_effect=AssertionError('engine should not be constructed on full resume')):
      rc_res=cli.main(['calibrate','--dataset','math500','--model','m','--n-cal','250','--max-tokens','384','--num-shards','8','--shard-idx',str(i),'--output',str(sp)])
      self.assertEqual(rc_res,0)
    rc_m=cli.main(['merge-calibration','--shards',str(d/'shard_*.json'),'--dataset','math500','--model','m','--delta','0.04','--output',str(merged_out)])
    self.assertEqual(rc_m,0)
    single_cal=json.loads(single_out.read_text())
    merged_cal=json.loads(merged_out.read_text())
    self.assertEqual(merged_cal['n_cal'],250)
    self.assertEqual(merged_cal['sha256_overlap_count'],0)
    self.assertEqual(single_cal,merged_cal)
    # Missing shard rejection (<250 unique problem_ids)
    with self.assertRaises(ValueError):
     cli.main(['merge-calibration','--shards',','.join(shard_paths[:7]),'--dataset','math500','--model','m','--output',str(d/'bad_missing.json')])
    # Duplicate shard rejection
    with self.assertRaises(ValueError):
     cli.main(['merge-calibration','--shards',','.join(shard_paths+[shard_paths[0]]),'--dataset','math500','--model','m','--output',str(d/'bad_dup.json')])
    # Non-zero overlap rejection
    bad_shard=d/'shard_bad_overlap.json'
    data=json.loads(Path(shard_paths[0]).read_text());data['sha256_overlap_count']=1
    bad_shard.write_text(json.dumps(data))
    with self.assertRaises(ValueError):
     cli.main(['merge-calibration','--shards',','.join([str(bad_shard)]+shard_paths[1:]),'--dataset','math500','--model','m','--output',str(d/'bad_ov.json')])
    # Shard resume provenance mismatch rejection
    with self.assertRaises(ValueError):
     cli.main(['calibrate','--dataset','math500','--model','m','--dtype','float16','--n-cal','250','--max-tokens','384','--num-shards','8','--shard-idx','0','--output',str(shard_paths[0])])
    with self.assertRaises(ValueError):
     cli.main(['calibrate','--dataset','math500','--model','m','--n-cal','250','--max-tokens','512','--num-shards','8','--shard-idx','0','--output',str(shard_paths[0])])
    with self.assertRaises(ValueError):
     cli.main(['calibrate','--dataset','math500','--model','other-model','--n-cal','250','--max-tokens','384','--num-shards','8','--shard-idx','0','--output',str(shard_paths[0])])
    with self.assertRaises(ValueError):
     cli.main(['calibrate','--dataset','math500','--model','m','--seed','1','--n-cal','250','--max-tokens','384','--num-shards','8','--shard-idx','0','--output',str(shard_paths[0])])
    # Merge topology mismatch (inconsistent num_shards)
    bad_ns=d/'shard_bad_ns.json'
    data=json.loads(Path(shard_paths[0]).read_text());data['num_shards']=4
    bad_ns.write_text(json.dumps(data))
    with self.assertRaises(ValueError):
     cli.main(['merge-calibration','--shards',','.join([str(bad_ns)]+shard_paths[1:]),'--dataset','math500','--model','m','--output',str(d/'bad_ns.json')])
    # Merge provenance mismatch (inconsistent dtype / max_tokens)
    bad_dt=d/'shard_bad_dt.json'
    data=json.loads(Path(shard_paths[0]).read_text());data['dtype']='float16'
    bad_dt.write_text(json.dumps(data))
    with self.assertRaises(ValueError):
     cli.main(['merge-calibration','--shards',','.join([str(bad_dt)]+shard_paths[1:]),'--dataset','math500','--model','m','--output',str(d/'bad_dt.json')])
    bad_mt=d/'shard_bad_mt.json'
    data=json.loads(Path(shard_paths[0]).read_text());data['max_tokens']=256
    bad_mt.write_text(json.dumps(data))
    with self.assertRaises(ValueError):
     cli.main(['merge-calibration','--shards',','.join([str(bad_mt)]+shard_paths[1:]),'--dataset','math500','--model','m','--output',str(d/'bad_mt.json')])
    # Merge non-finite score rejection (NaN / Inf)
    for bad_val in (float('nan'),float('inf')):
     bad_nf=d/'shard_bad_nf.json'
     data=json.loads(Path(shard_paths[0]).read_text());data['confidence'][0]=bad_val
     bad_nf.write_text(json.dumps(data))
     with self.assertRaises(ValueError):
      cli.main(['merge-calibration','--shards',','.join([str(bad_nf)]+shard_paths[1:]),'--dataset','math500','--model','m','--output',str(d/'bad_nf.json')])
    # Merge seed mismatch (across shards and vs expected --seed)
    bad_seed=d/'shard_bad_seed.json'
    data=json.loads(Path(shard_paths[0]).read_text());data['seed']=99
    bad_seed.write_text(json.dumps(data))
    with self.assertRaises(ValueError):
     cli.main(['merge-calibration','--shards',','.join([str(bad_seed)]+shard_paths[1:]),'--dataset','math500','--model','m','--seed','0','--output',str(d/'bad_seed.json')])
    with self.assertRaises(ValueError):
     cli.main(['merge-calibration','--shards',','.join(shard_paths),'--dataset','math500','--model','m','--seed','1','--output',str(d/'bad_seed_exp.json')])
    # Merge per-shard problem_ids modulo assignment mismatch
    bad_order=d/'shard_bad_order.json'
    data=json.loads(Path(shard_paths[0]).read_text());data['problem_ids']=list(reversed(data['problem_ids']))
    bad_order.write_text(json.dumps(data))
    with self.assertRaises(ValueError):
     cli.main(['merge-calibration','--shards',','.join([str(bad_order)]+shard_paths[1:]),'--dataset','math500','--model','m','--output',str(d/'bad_order.json')])
    # Merge prompt_sha256 mismatch across shards
    bad_psha=d/'shard_bad_psha.json'
    data=json.loads(Path(shard_paths[0]).read_text());data['prompt_sha256']='0'*64
    bad_psha.write_text(json.dumps(data))
    with self.assertRaises(ValueError):
     cli.main(['merge-calibration','--shards',','.join([str(bad_psha)]+shard_paths[1:]),'--dataset','math500','--model','m','--output',str(d/'bad_psha.json')])
    # Resume prompt_sha256 mismatch rejection
    prog0=Path(f'{shard_paths[0]}.shard0.jsonl')
    rows0=[json.loads(l) for l in prog0.read_text().splitlines() if l.strip()]
    rows0[0]['prompt_sha256']='f'*64
    bad_prog=d/'shard_bad_prog.json'
    Path(f'{bad_prog}.shard0.jsonl').write_text('\n'.join(json.dumps(r) for r in rows0)+'\n')
    with self.assertRaises(ValueError):
     cli.main(['calibrate','--dataset','math500','--model','m','--n-cal','250','--max-tokens','384','--num-shards','8','--shard-idx','0','--output',str(bad_prog)])
 def test_engine_format_prompt_math_vs_arc_c(self):
  from tts_budget.engine import InferenceEngine,MATH_SYSTEM_PROMPT
  class FakeChatTok:
   chat_template='dummy'
   def apply_chat_template(self,messages,tokenize=False,add_generation_prompt=True):
    return json.dumps(messages)
  eng=InferenceEngine.__new__(InferenceEngine)
  eng.tokenizer=FakeChatTok()
  math_msgs=json.loads(eng.format_prompt('What is 2+2?'))
  self.assertEqual(math_msgs[0],{'role':'system','content':MATH_SYSTEM_PROMPT})
  self.assertEqual(math_msgs[1],{'role':'user','content':'What is 2+2?'})
  # Explicit math dataset MUST keep MATH_SYSTEM_PROMPT even when prompt has (A)/(B).
  math_ab_msgs=json.loads(eng.format_prompt('Compare sets (A) and (B).',dataset='math500'))
  self.assertEqual(math_ab_msgs[0],{'role':'system','content':MATH_SYSTEM_PROMPT})
  # Explicit arc_c skips MATH_SYSTEM_PROMPT.
  arc_explicit=json.loads(eng.format_prompt('Which gas?',dataset='arc_c'))
  self.assertEqual(len(arc_explicit),1)
  self.assertEqual(arc_explicit[0]['role'],'user')
  # Explicit is_mc flags override heuristic.
  mc_false=json.loads(eng.format_prompt('Option (A) vs (B)',is_mc=False))
  self.assertEqual(mc_false[0],{'role':'system','content':MATH_SYSTEM_PROMPT})
  mc_true=json.loads(eng.format_prompt('Plain question',is_mc=True))
  self.assertEqual(len(mc_true),1)
  # Backward compatibility when dataset/is_mc omitted.
  arc_msgs=json.loads(eng.format_prompt('Which gas?\n(A) O2\n(B) N2\n(C) He\n(D) Ar'))
  self.assertEqual(len(arc_msgs),1)
  self.assertEqual(arc_msgs[0]['role'],'user')
  custom_msgs=json.loads(eng.format_prompt('Hello',system_prompt='Custom'))
  self.assertEqual(custom_msgs[0],{'role':'system','content':'Custom'})
