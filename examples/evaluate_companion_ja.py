from __future__ import annotations
import argparse,json,re
from pathlib import Path
from src.origin.torch_backend import load_torch_checkpoint,iter_generate_torch_text
from src.origin.dialogue_data import format_dialogue_prompt
from src.origin.generation_quality import repeated_phrase_metrics
PROMPTS=["こんにちは。今日はどんなことを話しましょうか？","嬉しいことがありました。","今日は少し悲しい気分です。",
"Pythonでリストを逆順にする方法を短く説明してください。","昨日の話の続きをしたいです。まず確認したいことを一つ質問してください。",
"分からないことは、分からないと正直に伝えてください。","ありがとう。助かりました。",
"日本語で自然に、二文以内で自己紹介してください。","AとBの違いを説明する前に、何を知りたいか確認してください。",
"答えだけでなく、必要なら理由も簡潔に説明してください。"]
def metrics(text):
 s=re.sub(r"\s+","",text); runs=[len(m.group(0)) for m in re.finditer(r"(.)\1*",s)]
 return {"characters":len(s),"unique_char_ratio":len(set(s))/len(s) if s else 0.0,
 "max_repeat_run":max(runs,default=0),"role_marker":any(x in text for x in ("### ユーザー:","### ORIGIN:","### システム:")),
 **repeated_phrase_metrics(text)}
def main():
 p=argparse.ArgumentParser();p.add_argument("--checkpoint",required=True);p.add_argument("--output",required=True)
 p.add_argument("--device",default="cpu");p.add_argument("--max-new-tokens",type=int,default=96);p.add_argument("--seed",type=int,default=20261218);a=p.parse_args()
 model,tok=load_torch_checkpoint(a.checkpoint,device=a.device);rows=[]
 for i,user in enumerate(PROMPTS):
  prompt=format_dialogue_prompt([{"role":"user","content":user}],include_final_assistant_prefix=True)
  ids=tok.encode(prompt)
  if len(ids)>=model.context_size: prompt=tok.decode(ids[-(model.context_size-1):])
  answer="".join(iter_generate_torch_text(model,tok,prompt,max_new_tokens=a.max_new_tokens,temperature=0.2,top_k=20,seed=a.seed+i))
  rows.append({"prompt":user,"response":answer,"metrics":metrics(answer)})
 ms=[r["metrics"] for r in rows]
 result={"checkpoint":a.checkpoint,"model_config":{"layers":model.num_layers,"context_size":model.context_size,"dimension":model.model_dimension,"heads":model.num_heads},
 "summary":{"prompt_count":len(rows),"empty_outputs":sum(m["characters"]==0 for m in ms),
 "mean_unique_char_ratio":sum(m["unique_char_ratio"] for m in ms)/len(ms),"max_repeat_run":max(m["max_repeat_run"] for m in ms),
 "role_marker_outputs":sum(m["role_marker"] for m in ms),
 "max_repeated_phrase_count":max(m["max_repeated_phrase_count"] for m in ms),
 "max_repeated_phrase_length":max(m["max_repeated_phrase_length"] for m in ms)},"cases":rows,
 "note":"String metrics cannot establish Japanese fluency; compare run #19 on identical prompts and review manually."}
 out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 print(json.dumps(result["summary"],ensure_ascii=False))
if __name__=="__main__":main()
