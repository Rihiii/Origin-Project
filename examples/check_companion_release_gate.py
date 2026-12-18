from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument("--checkpoint",required=True);p.add_argument("--sft-report",required=True)
 p.add_argument("--benchmark",required=True);p.add_argument("--output",required=True);a=p.parse_args()
 ck=Path(a.checkpoint);r=json.loads(Path(a.sft_report).read_text());b=json.loads(Path(a.benchmark).read_text());bad=[]
 if r.get("model_config",{}).get("num_layers")!=12:bad.append("model is not 12 layers")
 if r.get("sample_counts",{}).get("train",0)<800000:bad.append("less than 800,000 train assistant tokens")
 if r.get("final_validation",{}).get("loss",float("inf"))>=r.get("baseline_validation",{}).get("loss",-1):bad.append("validation loss did not improve")
 if r.get("test",{}).get("samples",0)<1000:bad.append("held-out test sample count below 1,000")
 s=b.get("summary",{})
 if s.get("empty_outputs",999)>0:bad.append("empty benchmark output")
 if s.get("max_repeat_run",999)>8:bad.append("severe repeated-character output")
 if s.get("role_marker_outputs",999)>0:bad.append("role marker leakage")
 if not ck.is_file():bad.append("checkpoint missing")
 out={"candidate":"ORIGIN Companion 12L","eligible_for_manual_review":not bad,
 "production_promotion":"blocked_until_run19_comparison_and_human_review","failures":bad,
 "checkpoint":str(ck),"checkpoint_bytes":ck.stat().st_size if ck.exists() else None,
 "checkpoint_sha256":sha(ck) if ck.exists() else None,
 "warning":"Automatic metrics are not a substitute for reviewing Japanese fluency, context retention, instruction following and repetition."}
 dest=Path(a.output);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 print(json.dumps(out,ensure_ascii=False,indent=2))
 if bad: raise SystemExit(2)
if __name__=="__main__":main()
