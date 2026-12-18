"""Packed assistant-only SFT for ORIGIN cached-v1 12-layer checkpoints."""
from __future__ import annotations
import argparse,json,random,re
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,TensorDataset
from src.origin.byte_bpe_tokenizer import ByteBPETokenizer
from src.origin.dialogue_data import EOS_TOKEN,ROLE_PREFIX,iter_dialogue_dataset
from src.origin.torch_backend import _build_cached_model_class
from tools.fast_bpe import patch_tokenizer
from src.origin.training_stage import same_training_stage

def build_packed_samples(
    path, tokenizer, context_size, target_block, *,
    response_start_tokens=16, response_start_weight=1.5,
    bold_continuation_weight=2.5,
):
    """Pack assistant targets and emphasize response starts / bold-label continuations.

    The extra weights are applied only to existing assistant tokens. No synthetic
    examples are added, and validation/test metrics remain ordinary unweighted CE.
    """
    if not 1 <= target_block < context_size:
        raise ValueError("invalid target_block")
    if response_start_tokens < 0:
        raise ValueError("response_start_tokens must be non-negative")
    if response_start_weight < 1.0 or bold_continuation_weight < 1.0:
        raise ValueError("SFT emphasis weights must be at least 1.0")

    context_window = context_size - target_block
    inputs, targets, masks, token_weights = [], [], [], []
    assistant_tokens = source_tokens = 0
    bold_weighted_tokens = response_start_weighted_tokens = 0
    eos = tokenizer.eos_token_id
    if eos is None:
        tokenizer.add_special_tokens([EOS_TOKEN])
        eos = tokenizer.eos_token_id
    byte_pieces = getattr(tokenizer, "generation_byte_pieces", None)

    for dialogue in iter_dialogue_dataset(path):
        ids, flags, weights = [0], [False], [0.0]
        for msg in dialogue["messages"]:
            prefix = tokenizer.encode(ROLE_PREFIX[msg["role"]])
            ids.extend(prefix)
            flags.extend([False] * len(prefix))
            weights.extend([0.0] * len(prefix))

            content = msg["content"]
            body_text = content + ("\n" if msg["role"] != "assistant" else "")
            body = tokenizer.encode(body_text)
            assistant = msg["role"] == "assistant"
            ids.extend(body)
            flags.extend([assistant] * len(body))

            if assistant:
                body_weights = [1.0] * len(body)
                for index in range(min(response_start_tokens, len(body_weights))):
                    body_weights[index] = max(body_weights[index], response_start_weight)
                response_start_weighted_tokens += min(response_start_tokens, len(body_weights))

                # BPE pieces preserve the original UTF-8 bytes. Use their byte spans
                # so tokens containing the first characters inside **bold labels**
                # receive extra training weight even when a BPE merge crosses the
                # opening-marker boundary.
                if byte_pieces is not None and "**" in content:
                    spans = []
                    byte_offset = 0
                    for token_id in body:
                        piece = byte_pieces[token_id] if token_id < len(byte_pieces) else None
                        piece_length = len(piece) if piece is not None else 0
                        spans.append((byte_offset, byte_offset + piece_length))
                        byte_offset += piece_length
                    content_bytes = content.encode("utf-8")
                    for match in re.finditer(rb"\*\*([^*\n]{1,120})\*\*", content_bytes):
                        label_start, label_end = match.span(1)
                        weighted_end = min(label_end, label_start + 96)
                        for token_index, (token_start, token_end) in enumerate(spans):
                            if token_end > label_start and token_start < weighted_end:
                                if body_weights[token_index] < bold_continuation_weight:
                                    body_weights[token_index] = bold_continuation_weight
                                    bold_weighted_tokens += 1
                weights.extend(body_weights)
                ids.append(eos)
                flags.append(True)
                weights.append(1.0)
            else:
                weights.extend([0.0] * len(body))

        source_tokens += len(ids)
        for start in range(0, len(ids) - 1, target_block):
            y = ids[start + 1:start + target_block + 1]
            mask = flags[start + 1:start + target_block + 1]
            weight = weights[start + 1:start + target_block + 1]
            if not any(mask):
                continue
            ctx = ids[max(0, start - context_window + 1):start + 1]
            ctx = [0] * (context_window - len(ctx)) + ctx
            if len(y) < target_block:
                pad = target_block - len(y)
                y += [0] * pad
                mask += [False] * pad
                weight += [0.0] * pad
            inputs.append(ctx + y[:-1])
            targets.append(y)
            masks.append(mask)
            token_weights.append(weight)
            assistant_tokens += sum(mask)

    if not inputs:
        raise ValueError(f"no assistant targets in {path}")
    return (
        torch.tensor(inputs, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
        torch.tensor(masks, dtype=torch.bool),
        torch.tensor(token_weights, dtype=torch.float32),
        {
            "assistant_tokens": assistant_tokens,
            "packed_sequences": len(inputs),
            "source_tokens": source_tokens,
            "response_start_weighted_tokens": response_start_weighted_tokens,
            "bold_continuation_weighted_tokens": bold_weighted_tokens,
        },
    )

def evaluate(model,loader,device):
    model.eval(); loss_sum=correct=count=0
    with torch.no_grad():
        for x,y,mask,_token_weights in loader:
            x,y,mask=x.to(device),y.to(device),mask.to(device)
            logits,_=model.forward_with_cache(x); logits=logits[:,-y.shape[1]:,:]
            pred,labels=logits[mask],y[mask]
            if labels.numel():
                loss_sum+=float(F.cross_entropy(pred,labels,reduction="sum").item())
                correct+=int((pred.argmax(-1)==labels).sum().item()); count+=labels.numel()
    if not count: raise ValueError("empty assistant evaluation split")
    return {"loss":loss_sum/count,"accuracy":correct/count,"samples":count}

def save_checkpoint(path,model,optimizer,config,tokenizer,epoch,history,val_loss,best_loss,best_epoch,initial_loss,training_stage="assistant_only_sft_packed",generation_config=None):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    payload={"format":"origin-torch-sft-checkpoint","version":1,"training_stage":training_stage,
      "model_config":config,"tokenizer":tokenizer.to_dict(),
      "generation_config":generation_config or {"context_tokens": int(config["context_size"]) - 64, "target_block": 64},
      "model_state":{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
      "optimizer_state":optimizer.state_dict(),"epoch":epoch,"history":history,
      "validation_loss":val_loss,"best_validation_loss":best_loss,"best_epoch":best_epoch,
      "initial_validation_loss":initial_loss,"torch_rng_state":torch.get_rng_state(),
      "cuda_rng_states":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
    tmp=path.with_name(path.name+".tmp"); torch.save(payload,tmp); tmp.replace(path)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--split-dir",required=True); p.add_argument("--resume-from",required=True)
    p.add_argument("--checkpoint",required=True); p.add_argument("--latest-checkpoint",required=True)
    p.add_argument("--report",required=True); p.add_argument("--training-stage",choices=["assistant_only_sft_packed","japanese_document_pretraining_packed"],default="assistant_only_sft_packed"); p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--batch-size",type=int,default=16); p.add_argument("--target-block",type=int,default=64)
    p.add_argument("--learning-rate",type=float,default=0.00003); p.add_argument("--weight-decay",type=float,default=0.01)
    p.add_argument("--response-start-tokens",type=int,default=16)
    p.add_argument("--response-start-weight",type=float,default=1.5)
    p.add_argument("--bold-continuation-weight",type=float,default=2.5)
    p.add_argument("--reset-optimizer",action="store_true",
                   help="keep checkpoint weights but reset optimizer, epoch and best-loss selection")
    p.add_argument("--device",default="cpu"); p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if a.response_start_tokens < 0 or a.response_start_weight < 1.0 or a.bold_continuation_weight < 1.0:
        raise ValueError("invalid SFT token emphasis settings")
    random.seed(a.seed); torch.manual_seed(a.seed)
    device="cuda" if a.device=="auto" and torch.cuda.is_available() else ("cpu" if a.device=="auto" else a.device)
    base=torch.load(a.resume_from,map_location="cpu",weights_only=False)
    if base.get("format")!="origin-torch-sft-checkpoint": raise ValueError("invalid ORIGIN checkpoint")
    config=dict(base["model_config"])
    if config.get("architecture")!="cached-v1" or config.get("num_layers")!=12:
        raise ValueError("requires a cached-v1 12-layer checkpoint")
    tokenizer=patch_tokenizer(ByteBPETokenizer.from_dict(base["tokenizer"]))
    context_size=int(config["context_size"]); block=a.target_block; splits={}
    generation_config={"context_tokens": context_size-block, "target_block": block}
    for name in ("train","validation","test"):
        x,y,m,w,c=build_packed_samples(
            Path(a.split_dir)/(name+".jsonl"), tokenizer, context_size, block,
            response_start_tokens=a.response_start_tokens,
            response_start_weight=a.response_start_weight,
            bold_continuation_weight=a.bold_continuation_weight,
        )
        splits[name]=(TensorDataset(x,y,m,w),c); print(json.dumps({"split":name,**c}),flush=True)
    loaders={n:DataLoader(ds,batch_size=a.batch_size,shuffle=(n=="train"),num_workers=0) for n,(ds,_) in splits.items()}
    Model=_build_cached_model_class(); model=Model(**{k:v for k,v in config.items() if k!="architecture"}).to(device)
    model.load_state_dict(base["model_state"])
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.learning_rate,weight_decay=a.weight_decay)
    start,history,best_loss,best_epoch,initial_loss=0,[],float("inf"),0,None
    best_path=Path(a.checkpoint)
    # V2 may intentionally change the loss objective. Keep the incoming model
    # weights, but reset optimizer/history/best-loss selection when requested.
    resume_same_stage = (
        same_training_stage(base.get("training_stage"), a.training_stage)
        and not a.reset_optimizer
    )
    if resume_same_stage:
        if best_path.is_file() and Path(a.resume_from).resolve()!=best_path.resolve():
            bp=torch.load(best_path,map_location="cpu",weights_only=False)
            if same_training_stage(bp.get("training_stage"), a.training_stage):
                best_loss=float(bp.get("best_validation_loss",bp.get("validation_loss",float("inf"))))
                best_epoch=int(bp.get("best_epoch",bp.get("epoch",0)))
        if base.get("optimizer_state"): optimizer.load_state_dict(base["optimizer_state"])
        for group in optimizer.param_groups:
            group["lr"] = a.learning_rate
            group["weight_decay"] = a.weight_decay
        start=int(base.get("epoch",0)); history=list(base.get("history",[]))
        best_loss=float(base.get("best_validation_loss",best_loss)); best_epoch=int(base.get("best_epoch",best_epoch))
        initial_loss=base.get("initial_validation_loss")
    else:
        # Stageが変わった場合、別データセットのvalidation lossやoptimizerを継承しない。
        # 新stageのvalidation splitで初期値を測り直し、best checkpointを作り直す。
        start,history,best_loss,best_epoch,initial_loss=0,[],float("inf"),0,None
    current=evaluate(model,loaders["validation"],device)
    if initial_loss is None: initial_loss=current["loss"]
    if best_loss==float("inf"):
        best_loss=current["loss"]
        save_checkpoint(best_path,model,optimizer,config,tokenizer,start,history,current["loss"],best_loss,best_epoch,initial_loss,a.training_stage,generation_config)
    elif resume_same_stage and not best_path.is_file():
        # A resumed Kaggle session starts with an empty /kaggle/working directory.
        # Recreate the local best-checkpoint path from the resumed checkpoint so
        # the final best-checkpoint load succeeds even when no new epoch improves.
        resumed_validation_loss = float(base.get("validation_loss", current["loss"]))
        save_checkpoint(best_path,model,optimizer,config,tokenizer,start,history,
                        resumed_validation_loss,best_loss,best_epoch,initial_loss,a.training_stage,generation_config)
    for local in range(a.epochs):
        model.train(); loss_sum=0.0; token_sum=0
        for x,y,mask,weights in loaders["train"]:
            x,y,mask,weights=x.to(device),y.to(device),mask.to(device),weights.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits,_=model.forward_with_cache(x); logits=logits[:,-y.shape[1]:,:]
            pred,labels=logits[mask],y[mask]
            selected_weights=weights[mask].float()
            per_token_loss=F.cross_entropy(pred,labels,reduction="none")
            loss=(per_token_loss*selected_weights).sum()/selected_weights.sum().clamp_min(1.0)
            if not torch.isfinite(loss): raise FloatingPointError("non-finite loss")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
            n=labels.numel(); loss_sum+=float(per_token_loss.detach().sum().item())/n*n; token_sum+=n
        epoch=start+local+1; val=evaluate(model,loaders["validation"],device)
        row={"epoch":epoch,"train_loss":loss_sum/max(token_sum,1),"validation_loss":val["loss"],
             "validation_accuracy":val["accuracy"],"assistant_tokens_seen":token_sum}; history.append(row)
        if val["loss"]<best_loss:
            best_loss=val["loss"]; best_epoch=epoch
            save_checkpoint(best_path,model,optimizer,config,tokenizer,epoch,history,val["loss"],best_loss,best_epoch,initial_loss,a.training_stage,generation_config)
        save_checkpoint(a.latest_checkpoint,model,optimizer,config,tokenizer,epoch,history,val["loss"],best_loss,best_epoch,initial_loss,a.training_stage,generation_config)
        print(json.dumps({"epoch":epoch,**row,"best_validation_loss":best_loss}),flush=True)
    best=torch.load(best_path,map_location=device,weights_only=False); model.load_state_dict(best["model_state"])
    report={"backend":"pytorch-packed-sft","model_architecture":"cached-v1","device":device,"model_config":config,
      "sample_counts":{n:c["assistant_tokens"] for n,(_,c) in splits.items()},
      "packed_sequence_counts":{n:c["packed_sequences"] for n,(_,c) in splits.items()},
      "target_block":block,"context_tokens":context_size-block,"training_stage":a.training_stage,
      "loss_weighting":{"response_start_tokens":a.response_start_tokens,"response_start_weight":a.response_start_weight,
        "bold_continuation_weight":a.bold_continuation_weight},
      "optimizer_reset_for_new_objective":a.reset_optimizer,
      "baseline_validation":{"loss":initial_loss},"final_validation":evaluate(model,loaders["validation"],device),
      "test":evaluate(model,loaders["test"],device),"history":history,"best_epoch":best_epoch,
      "accepted":best_loss<initial_loss,"checkpoint_path":str(best_path),"latest_checkpoint_path":a.latest_checkpoint,
      "resume_from":a.resume_from,"note":"Weighted SFT continuation emphasizes response starts and bold-label payloads; review generated Japanese before production promotion."}
    rp=Path(a.report); rp.parent.mkdir(parents=True,exist_ok=True)
    rp.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"report":str(rp),"accepted":report["accepted"],"best_epoch":best_epoch,"test":report["test"]}),flush=True)
if __name__=="__main__": main()
