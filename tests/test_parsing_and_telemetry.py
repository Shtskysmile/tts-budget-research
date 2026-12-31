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
   self.assertTrue(0<=r['tau_depth']<=1.01);self.assertEqual(r['n_cal'],250)
   self.assertGreater(r['deepconf_s'],1.0);self.assertGreater(r['margin_tau'],1.0)
   self.assertGreater(_risk_threshold([0.5,0.6],[True,True],0.04),0.6)
class TelemetryTests(unittest.TestCase):
 def test_resume_truncation_and_identity(self):
  with tempfile.TemporaryDirectory() as d:
   w=TelemetryWriter(d,{'method':'x','seed':1});w.write_problem({'problem_id':'a'})
   with (Path(d)/'metrics.jsonl').open('a') as f:f.write('{bad')
   w2=TelemetryWriter(d,{'method':'x','seed':1},resume=True);self.assertEqual(len(w2.rows),1)
   with self.assertRaises(ValueError):TelemetryWriter(d,{'method':'x','seed':2},resume=True)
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
