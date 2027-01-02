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
  class FakeParam:
   def numel(self):return 1
  class FakeModel:
   def parameters(self):return [FakeParam()]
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
    for k in ('auroc_conf_vs_correct','auroc_margin_vs_correct','ece','brier_score'):
     self.assertIn(k,merged_cal)
     self.assertAlmostEqual(merged_cal[k],single_cal[k])
    self.assertGreater(merged_cal['auroc_conf_vs_correct'],0.5)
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
 def test_compare_paired_and_unpaired_premature_exit_error_rate(self):
  import tts_budget.cli as cli
  with tempfile.TemporaryDirectory() as d:
   d=Path(d);run_dir=d/'cand';base_dir=d/'base'
   wc=TelemetryWriter(run_dir,{'method':'veri_stop','seed':0})
   wb=TelemetryWriter(base_dir,{'method':'sc8','seed':0})
   # p0: stopped & wrong, base wrong -> unpaired only
   # p1: stopped & wrong, base correct -> both paired and unpaired
   # p2: not stopped & correct, base correct -> neither
   # p3: stopped & correct, base wrong -> neither
   wc.write_problem({'problem_id':'p0','depth_stopped':True,'width_early_exited':False,'correct':False,'total_generated_tokens':10})
   wb.write_problem({'problem_id':'p0','correct':False,'total_generated_tokens':20})
   wc.write_problem({'problem_id':'p1','depth_stopped':False,'width_early_exited':True,'correct':False,'total_generated_tokens':10})
   wb.write_problem({'problem_id':'p1','correct':True,'total_generated_tokens':20})
   wc.write_problem({'problem_id':'p2','depth_stopped':False,'width_early_exited':False,'correct':True,'total_generated_tokens':10})
   wb.write_problem({'problem_id':'p2','correct':True,'total_generated_tokens':20})
   wc.write_problem({'problem_id':'p3','depth_stopped':True,'width_early_exited':False,'correct':True,'total_generated_tokens':10})
   wb.write_problem({'problem_id':'p3','correct':False,'total_generated_tokens':20})
   wc.finalize();wb.finalize()
   rc=cli.main(['compare','--run-dir',str(run_dir),'--baseline-dir',str(base_dir)])
   self.assertEqual(rc,0)
   summ=json.loads((run_dir/'summary.json').read_text())
   cmp_res=summ['paired_stats_vs_baselines']['base']
   self.assertAlmostEqual(cmp_res['paired_premature_exit_error_rate'],0.25)
   self.assertAlmostEqual(cmp_res['unpaired_premature_exit_error_rate'],0.50)
   self.assertAlmostEqual(cmp_res['premature_exit_error_rate'],0.25)
   diag=json.loads((run_dir/'layer_diagnostics.json').read_text())
   self.assertAlmostEqual(diag['overthinking_dynamics']['premature_exit_error_rate'],0.25)
 def test_sharded_eval_and_merge_eval_end_to_end(self):
  from unittest.mock import patch
  import tts_budget.cli as cli
  from tts_budget.engine import TraceRecord
  rows=[{'problem_id':f'm_{i}','problem':f'Compute {i}+1','gold_answer':str(i+1),'answer':str(i+1),'difficulty_level':1} for i in range(12)]
  class FakeTok:
   def decode(self,ids,**kw):return '\\boxed{1}'
  class FakeParam:
   def numel(self):return 1
  class FakeModel:
   def parameters(self):return [FakeParam()]
  class FakeEngine:
   model=FakeModel();tokenizer=FakeTok()
   def generate_records(self,prompt,max_new_tokens=512,temperature=0.,num_return_sequences=1,seed=None,enable_slot_compaction=True):
    num=int(prompt.split()[1].split('+')[0])
    return [TraceRecord([1,2],f'\\boxed{{{num+1}}}',2,prefill_tokens=5,per_token_entropy=[.1,.1],per_token_conf=[4.,4.],per_token_margin=[2.,2.],per_token_top1_prob=[.9,.9]) for _ in range(num_return_sequences)]
  with tempfile.TemporaryDirectory() as d:
   d=Path(d)
   shard_dirs=[d/f'shard_{i}' for i in range(4)]
   merged_dir=d/'merged'
   with patch.object(cli,'load_dataset',lambda *a,**k:rows),patch.object(cli,'_engine',lambda a:FakeEngine()):
    for i,sd in enumerate(shard_dirs):
     rc=cli.main(['eval','--dataset','math500','--split','test','--method','greedy','--num-shards','4','--shard-idx',str(i),'--output',str(sd)])
     self.assertEqual(rc,0)
    rc_m=cli.main(['merge-eval','--shards',str(d/'shard_*'),'--dataset','math500','--split','test','--output',str(merged_dir)])
    self.assertEqual(rc_m,0)
    merged_rows=[json.loads(l) for l in (merged_dir/'metrics.jsonl').read_text().splitlines() if l.strip()]
    self.assertEqual([r['problem_id'] for r in merged_rows],[r['problem_id'] for r in rows])
    summ=json.loads((merged_dir/'summary.json').read_text())
    self.assertEqual(summ['meta']['n_total'],12)
    self.assertEqual(summ['overall']['accuracy'],1.0)
    self.assertNotIn('num_shards',json.loads((merged_dir/'run_meta.json').read_text()))
    # Missing shard fails closed
    with self.assertRaises(ValueError):
     cli.main(['merge-eval','--shards',','.join(str(s) for s in shard_dirs[:3]),'--dataset','math500','--split','test','--output',str(d/'bad_missing')])
    # Provenance mismatch fails closed
    bad_prov=d/'bad_prov_shard'
    import shutil
    shutil.copytree(shard_dirs[0],bad_prov)
    meta=json.loads((bad_prov/'run_meta.json').read_text());meta['seed']=99
    (bad_prov/'run_meta.json').write_text(json.dumps(meta))
    with self.assertRaises(ValueError):
     cli.main(['merge-eval','--shards',','.join([str(bad_prov)]+[str(s) for s in shard_dirs[1:]]),'--dataset','math500','--split','test','--output',str(d/'bad_prov_out')])
    # Duplicate problem_id fails closed
    bad_dup=d/'bad_dup_shard'
    shutil.copytree(shard_dirs[1],bad_dup)
    dup_line=(shard_dirs[0]/'metrics.jsonl').read_text().splitlines()[0]
    with (bad_dup/'metrics.jsonl').open('a') as f:f.write(dup_line+'\n')
    with self.assertRaises(ValueError):
     cli.main(['merge-eval','--shards',','.join([str(shard_dirs[0]),str(bad_dup),str(shard_dirs[2]),str(shard_dirs[3])]),'--dataset','math500','--split','test','--output',str(d/'bad_dup_out')])
 def test_telemetry_resume_fail_closed_ordering_and_integrity(self):
  with tempfile.TemporaryDirectory() as d:
   d=Path(d)
   base_meta={'method':'greedy','model':'m','dataset':'math500','split':'test','seed':0,'dtype':'float16','batch_size':1,'max_tokens':512,'prompt_sha256':'a'*64,'ablations':{},'calibration_path':'','calibration_sha256':None}
   w=TelemetryWriter(d,base_meta,resume=False)
   w.write_problem({'problem_id':'p0','correct':True,'total_generated_tokens':10})
   mp=d/'metrics.jsonl'
   raw_with_bad_tail=mp.read_text()+'{"problem_id":"p1", truncated\n'
   mp.write_text(raw_with_bad_tail)
   # Identity mismatch MUST fail BEFORE rewriting metrics.jsonl.
   bad_meta=dict(base_meta,seed=99)
   with self.assertRaises(ValueError):
    TelemetryWriter(d,bad_meta,resume=True)
   self.assertEqual(mp.read_text(),raw_with_bad_tail)
   # Missing run_meta.json MUST fail BEFORE rewriting metrics.jsonl.
   saved_rm=(d/'run_meta.json').read_text()
   (d/'run_meta.json').unlink()
   with self.assertRaises(ValueError):
    TelemetryWriter(d,base_meta,resume=True)
   self.assertEqual(mp.read_text(),raw_with_bad_tail)
   (d/'run_meta.json').write_text(saved_rm)
   # Final malformed line IS dropped when identity matches.
   w2=TelemetryWriter(d,base_meta,resume=True)
   self.assertEqual([r['problem_id'] for r in w2.rows],['p0'])
   # Interior malformed JSON line raises ValueError.
   mp.write_text(json.dumps({'problem_id':'p0'})+'\n{bad interior\n'+json.dumps({'problem_id':'p2'})+'\n')
   with self.assertRaises(ValueError):
    TelemetryWriter(d,base_meta,resume=True)
   # Duplicate problem_id raises ValueError.
   mp.write_text(json.dumps({'problem_id':'p0'})+'\n'+json.dumps({'problem_id':'p0'})+'\n')
   with self.assertRaises(ValueError):
    TelemetryWriter(d,base_meta,resume=True)
 def test_merge_eval_strict_provenance_and_diagnostics(self):
  import shutil
  from unittest.mock import patch
  import tts_budget.cli as cli
  from tts_budget.engine import TraceRecord
  rows=[{'problem_id':f'm_{i}','problem':f'Compute {i}+1','gold_answer':str(i+1),'answer':str(i+1),'difficulty_level':1} for i in range(4)]
  class FakeTok:
   def decode(self,ids,**kw):return '\\boxed{1}'
  class FakeParam:
   def numel(self):return 1
  class FakeModel:
   def parameters(self):return [FakeParam()]
  class FakeEngine:
   model=FakeModel();tokenizer=FakeTok()
   def generate_records(self,prompt,max_new_tokens=512,temperature=0.,num_return_sequences=1,seed=None,enable_slot_compaction=True):
    num=int(prompt.split()[1].split('+')[0])
    return [TraceRecord([1,2],f'\\boxed{{{num+1}}}',2,prefill_tokens=5,per_token_entropy=[.1,.1],per_token_conf=[4.,4.],per_token_margin=[2.,2.],per_token_top1_prob=[.9,.9]) for _ in range(num_return_sequences)]
  with tempfile.TemporaryDirectory() as d:
   d=Path(d)
   shard_dirs=[d/f'shard_{i}' for i in range(2)]
   with patch.object(cli,'load_dataset',lambda *a,**k:rows),patch.object(cli,'_engine',lambda a:FakeEngine()):
    for i,sd in enumerate(shard_dirs):
     rc=cli.main(['eval','--dataset','math500','--split','test','--method','greedy','--num-shards','2','--shard-idx',str(i),'--output',str(sd)])
     self.assertEqual(rc,0)
    def copy_shards(tag):
     out=[d/f'{tag}_0',d/f'{tag}_1']
     for src,dst in zip(shard_dirs,out):shutil.copytree(src,dst)
     return out
    # Missing required provenance key in run_meta.json
    s_miss=copy_shards('miss_key')
    rm=json.loads((s_miss[0]/'run_meta.json').read_text());del rm['prompt_sha256']
    (s_miss[0]/'run_meta.json').write_text(json.dumps(rm))
    with self.assertRaises(ValueError):
     cli.main(['merge-eval','--shards',','.join(map(str,s_miss)),'--dataset','math500','--split','test','--output',str(d/'o1')])
    # Non-nullable provenance key empty/None
    s_empty=copy_shards('empty_key')
    rm=json.loads((s_empty[1]/'run_meta.json').read_text());rm['dtype']=''
    (s_empty[1]/'run_meta.json').write_text(json.dumps(rm))
    with self.assertRaises(ValueError):
     cli.main(['merge-eval','--shards',','.join(map(str,s_empty)),'--dataset','math500','--split','test','--output',str(d/'o2')])
    # Missing shard summary.json
    s_nosum=copy_shards('nosum')
    (s_nosum[1]/'summary.json').unlink()
    with self.assertRaises(ValueError):
     cli.main(['merge-eval','--shards',','.join(map(str,s_nosum)),'--dataset','math500','--split','test','--output',str(d/'o3')])
    # Missing shard-0 layer_diagnostics.json
    s_nodiag=copy_shards('nodiag')
    (s_nodiag[0]/'layer_diagnostics.json').unlink()
    with self.assertRaises(ValueError):
     cli.main(['merge-eval','--shards',','.join(map(str,s_nodiag)),'--dataset','math500','--split','test','--output',str(d/'o4')])
    # Inconsistent meta.n_params across shards
    s_np=copy_shards('np')
    sm=json.loads((s_np[1]/'summary.json').read_text());sm['meta']['n_params']=123
    (s_np[1]/'summary.json').write_text(json.dumps(sm))
    with self.assertRaises(ValueError):
     cli.main(['merge-eval','--shards',','.join(map(str,s_np)),'--dataset','math500','--split','test','--output',str(d/'o5')])
   # Calibrated method missing calibration dict in shard-0 layer_diagnostics.json
    s_cal=copy_shards('cal_empty')
    for sd in s_cal:
     rm=json.loads((sd/'run_meta.json').read_text());rm['method']='veri_stop';rm['calibration_sha256']='a'*64
     (sd/'run_meta.json').write_text(json.dumps(rm))
    ld=json.loads((s_cal[0]/'layer_diagnostics.json').read_text());ld['calibration']={}
    (s_cal[0]/'layer_diagnostics.json').write_text(json.dumps(ld))
    with self.assertRaises(ValueError):
     cli.main(['merge-eval','--shards',','.join(map(str,s_cal)),'--dataset','math500','--split','test','--output',str(d/'o6')])
    # Strict non-null/type validation on seed, max_tokens, ablations, calibration_sha256, and n_params <= 0
    for field,bad_val in (('seed',None),('seed',True),('max_tokens',None),('max_tokens',0),('max_tokens',False),('ablations',None),('ablations',[]),('ablations',{}),('ablations',{'depth':'false','width':False,'contrastive':False,'truncation_rescue':False,'slot_compaction':False}),('prompt_sha256','bogus'),('calibration_sha256','bogus')):
     s_bad=copy_shards(f'bad_{field}_{type(bad_val).__name__}_{abs(hash(str(bad_val)))}')
     rm=json.loads((s_bad[0]/'run_meta.json').read_text());rm[field]=bad_val
     (s_bad[0]/'run_meta.json').write_text(json.dumps(rm))
     with self.assertRaises(ValueError):
      cli.main(['merge-eval','--shards',','.join(map(str,s_bad)),'--dataset','math500','--split','test','--output',str(d/f'o_bad_{field}_{abs(hash(str(bad_val)))}')])
    for bad_cal in (None,'','   ','bogus'):
     s_bad_cal=copy_shards(f'bad_cal_{repr(bad_cal).replace(" ","s")}')
     for sd in s_bad_cal:
      rm=json.loads((sd/'run_meta.json').read_text());rm['method']='veri_stop';rm['calibration_sha256']=bad_cal
      (sd/'run_meta.json').write_text(json.dumps(rm))
     with self.assertRaises(ValueError):
      cli.main(['merge-eval','--shards',','.join(map(str,s_bad_cal)),'--dataset','math500','--split','test','--output',str(d/'o_bad_cal')])
    s_np0=copy_shards('np_zero')
    for sd in s_np0:
     sm=json.loads((sd/'summary.json').read_text());sm['meta']['n_params']=0
     (sd/'summary.json').write_text(json.dumps(sm))
    with self.assertRaises(ValueError):
     cli.main(['merge-eval','--shards',','.join(map(str,s_np0)),'--dataset','math500','--split','test','--output',str(d/'o_np0')])
 def test_telemetry_resume_missing_trailing_newline(self):
  with tempfile.TemporaryDirectory() as d:
   d=Path(d)
   base_meta={'method':'greedy','model':'m','dataset':'math500','split':'test','seed':0,'dtype':'float16','batch_size':1,'max_tokens':512,'prompt_sha256':'a'*64,'ablations':{},'calibration_path':'','calibration_sha256':None}
   w=TelemetryWriter(d,base_meta,resume=False)
   w.write_problem({'problem_id':'p0','correct':True,'total_generated_tokens':10})
   mp=d/'metrics.jsonl'
   mp.write_text(mp.read_text(encoding='utf-8').rstrip('\n'),encoding='utf-8')
   self.assertFalse(mp.read_text(encoding='utf-8').endswith('\n'))
   w2=TelemetryWriter(d,base_meta,resume=True)
   self.assertTrue(mp.read_text(encoding='utf-8').endswith('\n'))
   w2.write_problem({'problem_id':'p1','correct':False,'total_generated_tokens':5})
   lines=[l for l in mp.read_text(encoding='utf-8').splitlines() if l.strip()]
   self.assertEqual(len(lines),2)
   self.assertEqual([json.loads(l)['problem_id'] for l in lines],['p0','p1'])
 def test_launcher_is_merged_complete_checks(self):
  import hashlib, re, subprocess
  repo=Path(__file__).resolve().parents[1]
  for script_name in ('run_910b_8npu_full_llama8b.sh','run_910b_8npu_full_qwen7b.sh'):
   text=(repo/'scripts'/script_name).read_text(encoding='utf-8')
   m=re.search(r'is_merged_complete\(\) \{.*?\nEOF\n\}',text,re.S)
   self.assertIsNotNone(m,script_name)
   fn_body=m.group(0)
   with tempfile.TemporaryDirectory() as d:
    d=Path(d)
    cal=d/'cal.json';cal.write_text('{"tau":0.5}\n',encoding='utf-8')
    cal_sha=hashlib.sha256(cal.read_bytes()).hexdigest()
    out_dir=d/'run';out_dir.mkdir()
    def make_meta(abl=None,csha=cal_sha):
     if abl is None:
      abl={'depth':False,'width':False,'contrastive':False,'truncation_rescue':False,'slot_compaction':False}
     return {'meta':{'model':'M','dtype':'float16','dataset':'math500','split':'test','method':'veri_stop','seed':0,'max_tokens':512,'n_total':500,'ablations':abl,'calibration_sha256':csha}}
    def run_check(extra_flag='',cal_arg=None):
     cmd=['bash','-c',f'PY={sys.executable!r}\nMODEL=M\nDTYPE=float16\n{fn_body}\nis_merged_complete "$@"','_',str(out_dir),'math500','veri_stop','0','512',str(cal_arg if cal_arg is not None else cal),extra_flag]
     return subprocess.run(cmd,capture_output=True,text=True).returncode
    rows=[{'problem_id':f'm_{i}'} for i in range(500)]
    (out_dir/'metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in rows)+'\n',encoding='utf-8')
    (out_dir/'summary.json').write_text(json.dumps(make_meta()),encoding='utf-8')
    self.assertEqual(run_check(),0,script_name)
    # Duplicate problem_id rejected
    dup_rows=rows[:-1]+[{'problem_id':'m_0'}]
    (out_dir/'metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in dup_rows)+'\n',encoding='utf-8')
    self.assertNotEqual(run_check(),0,script_name)
    # Empty problem_id rejected
    empty_rows=rows[:-1]+[{'problem_id':''}]
    (out_dir/'metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in empty_rows)+'\n',encoding='utf-8')
    self.assertNotEqual(run_check(),0,script_name)
    # Restore valid metrics
    (out_dir/'metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in rows)+'\n',encoding='utf-8')
    # Ablations mismatch rejected; matching ablation accepted
    self.assertNotEqual(run_check(extra_flag='--ablate-no-depth-stop'),0,script_name)
    (out_dir/'summary.json').write_text(json.dumps(make_meta(abl={'depth':True,'width':False,'contrastive':False,'truncation_rescue':False,'slot_compaction':False})),encoding='utf-8')
    self.assertEqual(run_check(extra_flag='--ablate-no-depth-stop'),0,script_name)
    # Calibration sha256 mismatch rejected
    (out_dir/'summary.json').write_text(json.dumps(make_meta(csha='0'*64)),encoding='utf-8')
    self.assertNotEqual(run_check(),0,script_name)
 def test_calibration_provenance_persistence_and_eval_check(self):
  from unittest.mock import patch
  import tts_budget.cli as cli
  from tts_budget.calibration import fit_calibration
  from tts_budget.engine import MATH_SYSTEM_PROMPT
  import hashlib
  cal_items=[{'problem_id':f'c{i}','problem':f'cal question {i}','gold_answer':'1'} for i in range(250)]
  test_items=[{'problem_id':f't{i}','problem':f'test question {i}','gold_answer':'2'} for i in range(5)]
  scores={'confidence':[0.9]*250,'correct':[True]*250,'margin':[1.0]*250}
  good_psha=hashlib.sha256(f'math500\n{MATH_SYSTEM_PROMPT}'.encode('utf-8')).hexdigest()
  with tempfile.TemporaryDirectory() as d:
   d=Path(d)
   cal_path=d/'cal_prov.json'
   res=fit_calibration(cal_items,test_items,scores=scores,out_path=cal_path,model='m',dataset='math500',dtype='float16',max_tokens=512,seed=42,prompt_sha256=good_psha)
   self.assertEqual(res['dtype'],'float16')
   self.assertEqual(res['max_tokens'],512)
   self.assertEqual(res['seed'],42)
   self.assertEqual(res['prompt_sha256'],good_psha)
   # Mismatched dtype/max_tokens/prompt_sha256 rejected by eval
   with patch.object(cli,'load_dataset',lambda *a,**k:test_items):
    with self.assertRaises(ValueError):
     cli.main(['eval','--model','m','--dtype','float32','--dataset','math500','--method','veri_stop','--max-tokens','512','--calibration',str(cal_path),'--output',str(d/'e1')])
    with self.assertRaises(ValueError):
     cli.main(['eval','--model','m','--dtype','float16','--dataset','math500','--method','veri_stop','--max-tokens','256','--calibration',str(cal_path),'--output',str(d/'e2')])
    bad_psha_cal=d/'cal_bad_psha.json'
    bad_data=json.loads(cal_path.read_text());bad_data['prompt_sha256']='0'*64
    bad_psha_cal.write_text(json.dumps(bad_data))
    with self.assertRaises(ValueError):
     cli.main(['eval','--model','m','--dtype','float16','--dataset','math500','--method','veri_stop','--max-tokens','512','--calibration',str(bad_psha_cal),'--output',str(d/'e3')])
    # Legacy calibration file without optional keys remains compatible
    legacy_cal=d/'cal_legacy.json'
    legacy_data={'model':'m','dataset':'math500','tau_depth':0.9,'tau_width':0.9}
    legacy_cal.write_text(json.dumps(legacy_data))
    with patch.object(cli,'_engine',side_effect=RuntimeError('reached_engine')):
     with self.assertRaisesRegex(RuntimeError,'reached_engine'):
      cli.main(['eval','--model','m','--dtype','float16','--dataset','math500','--method','veri_stop','--max-tokens','512','--calibration',str(legacy_cal),'--output',str(d/'e4')])
 def test_merge_eval_baseline_rescue_ablations_schema(self):
  import shutil
  from unittest.mock import patch
  import tts_budget.cli as cli
  from tts_budget.engine import TraceRecord
  rows=[{'problem_id':f'm_{i}','problem':f'Compute {i}+1','gold_answer':str(i+1),'answer':str(i+1),'difficulty_level':1} for i in range(4)]
  class FakeParam:
   def numel(self):return 1
  class FakeModel:
   def parameters(self):return [FakeParam()]
  class FakeTok:
   def decode(self,ids,**kw):return '\\boxed{1}'
  class FakeEngine:
   model=FakeModel();tokenizer=FakeTok()
   def generate_records(self,prompt,max_new_tokens=512,temperature=0.,num_return_sequences=1,seed=None,enable_slot_compaction=True):
    num=int(prompt.split()[1].split('+')[0])
    return [TraceRecord([1,2],f'\\boxed{{{num+1}}}',2,prefill_tokens=5,per_token_entropy=[.1,.1],per_token_conf=[4.,4.],per_token_margin=[2.,2.],per_token_top1_prob=[.9,.9]) for _ in range(num_return_sequences)]
  with tempfile.TemporaryDirectory() as d:
   d=Path(d)
   shards_5=[d/f's5_{i}' for i in range(2)]
   shards_6=[d/f's6_{i}' for i in range(2)]
   with patch.object(cli,'load_dataset',lambda *a,**k:rows),patch.object(cli,'_engine',lambda a:FakeEngine()):
    for i,sd in enumerate(shards_5):
     self.assertEqual(cli.main(['eval','--dataset','math500','--split','test','--method','sc8','--num-shards','2','--shard-idx',str(i),'--output',str(sd)]),0)
    for i,sd in enumerate(shards_6):
     self.assertEqual(cli.main(['eval','--dataset','math500','--split','test','--method','sc8','--enable-truncation-rescue','--num-shards','2','--shard-idx',str(i),'--output',str(sd)]),0)
    rm5=json.loads((shards_5[0]/'run_meta.json').read_text())
    rm6=json.loads((shards_6[0]/'run_meta.json').read_text())
    self.assertNotIn('baseline_rescue',rm5['ablations'])
    self.assertTrue(rm6['ablations']['baseline_rescue'])
    # Both 5-key and 6-key ablations merge cleanly
    self.assertEqual(cli.main(['merge-eval','--shards',','.join(map(str,shards_5)),'--dataset','math500','--split','test','--output',str(d/'m5')]),0)
    self.assertEqual(cli.main(['merge-eval','--shards',','.join(map(str,shards_6)),'--dataset','math500','--split','test','--output',str(d/'m6')]),0)
    # Invalid extra key rejected
    bad_extra=[d/f'bex_{i}' for i in range(2)]
    for src,dst in zip(shards_6,bad_extra):
     shutil.copytree(src,dst)
     rm=json.loads((dst/'run_meta.json').read_text());rm['ablations']['bogus']=True
     (dst/'run_meta.json').write_text(json.dumps(rm))
    with self.assertRaises(ValueError):
     cli.main(['merge-eval','--shards',','.join(map(str,bad_extra)),'--dataset','math500','--split','test','--output',str(d/'out_bex')])
    # Non-bool baseline_rescue rejected
    bad_type=[d/f'bty_{i}' for i in range(2)]
    for src,dst in zip(shards_6,bad_type):
     shutil.copytree(src,dst)
     rm=json.loads((dst/'run_meta.json').read_text());rm['ablations']['baseline_rescue']='true'
     (dst/'run_meta.json').write_text(json.dumps(rm))
    with self.assertRaises(ValueError):
     cli.main(['merge-eval','--shards',','.join(map(str,bad_type)),'--dataset','math500','--split','test','--output',str(d/'out_bty')])
