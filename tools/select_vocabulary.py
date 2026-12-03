"""Use a training-frequency list plus intrinsic tokenizer character coverage."""
import argparse
import json
from pathlib import Path
import unicodedata

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tokenizer',required=True)
    p.add_argument('--frequency-ids',type=Path,required=True,help='Training-derived JSON with ids; not test answers')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True)
    count=len(tok);keep=set(json.loads(a.frequency_ids.read_text())['ids'])|set(range(min(256,count)))
    for i in range(count):
        text=tok.decode([i],skip_special_tokens=False,clean_up_tokenization_spaces=False).strip()
        if len(text)!=1:continue
        name=unicodedata.name(text,'');cp=ord(text)
        if name.startswith(('CJK UNIFIED IDEOGRAPH-','CJK COMPATIBILITY IDEOGRAPH-')) or 0x3040<=cp<=0x30ff or cp<128:keep.add(i)
    if tok.eos_token_id is not None: keep.add(tok.eos_token_id)
    # Supported model's end-of-turn and end-of-sequence IDs.
    keep.update(i for i in (248044,248046) if i<count)
    for i in range(count):
        if len(keep)%32==0:break
        keep.add(i)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps({'ids':sorted(keep),'size':len(keep),
        'selection':'Training frequency plus tokenizer characters; no evaluation-answer additions'},indent=2),encoding='utf-8')

if __name__=='__main__': main()
