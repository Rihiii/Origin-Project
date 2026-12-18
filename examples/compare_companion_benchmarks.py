from __future__ import annotations
import argparse,json
from pathlib import Path
def main():
 p=argparse.ArgumentParser();p.add_argument("--baseline",required=True);p.add_argument("--candidate",required=True);p.add_argument("--output",required=True);a=p.parse_args()
 b=json.loads(Path(a.baseline).read_text());c=json.loads(Path(a.candidate).read_text())
 br,cr=b.get("cases",[]),c.get("cases",[])
 if len(br)!=len(cr) or any(x.get("prompt")!=y.get("prompt") for x,y in zip(br,cr)):
  raise SystemExit("baseline and candidate prompts do not match")
 rows=[]
 for x,y in zip(br,cr):
  rows.append({"prompt":x["prompt"],"baseline_response":x["response"],"candidate_response":y["response"],
   "baseline_metrics":x["metrics"],"candidate_metrics":y["metrics"]})
 out={"baseline_checkpoint":b.get("checkpoint"),"candidate_checkpoint":c.get("checkpoint"),
  "baseline_summary":b.get("summary"),"candidate_summary":c.get("summary"),
  "same_prompts":True,"cases":rows,
  "review_required":"Baseline is the checkpoint supplied via --baseline; it is not assumed to be run #19. Compare fluency, relevance, conversational tone, instruction following and repetition. String metrics alone cannot rank Japanese conversation quality."}
 dest=Path(a.output);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 print(json.dumps({"same_prompts":True,"cases":len(rows),"baseline":out["baseline_summary"],"candidate":out["candidate_summary"]},ensure_ascii=False))
if __name__=="__main__":main()
