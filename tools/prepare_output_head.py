"""Extract compact W4 output rows and append device-side TopK(k=1)."""
import argparse
import copy
import json
from pathlib import Path
import struct
import numpy as np
from model_io import convert_compact

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--graph',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--vocabulary',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--remote-dir',required=True,help='Android output directory for externalPath')
    p.add_argument('--mnn-convert',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    graph=json.loads(a.graph.read_text(encoding='utf-8'))
    ids=json.loads(a.vocabulary.read_text())['ids']
    assert ids==sorted(set(ids)) and len(ids)%32==0
    head=next(o for o in graph['oplists'] if o['name']=='/lm/lm_head/Linear')
    off,w,alpha,*_=head['main']['external']
    assert w==26+248320*1024 and alpha==128+248320*64
    with a.weights.open('rb') as src,(a.output/'target-head.weight').open('wb') as dst:
        src.seek(off);header=bytearray(src.read(26))
        assert struct.unpack_from('<II',header,1)==(248320,2048)
        struct.pack_into('<I',header,1,len(ids));dst.write(header)
        for token in ids:src.seek(off+26+token*1024);dst.write(src.read(1024))
        src.seek(off+w);meta=src.read(alpha)
        codes=np.frombuffer(meta[128:],dtype=np.uint8).reshape(248320//32,32,32,2)
        selected=np.stack([codes[t//32,:,t%32,:] for t in ids])
        packed=np.ascontiguousarray(selected.reshape(len(ids)//32,32,32,2).transpose(0,2,1,3))
        dst.write(meta[:128]);dst.write(packed.tobytes())
    short=copy.deepcopy(graph)
    h=next(o for o in short['oplists'] if o['name']=='/lm/lm_head/Linear')
    h['main']['common']['outputCount']=len(ids);h['main']['quanParameter']['readType']=len(ids)*32
    h['main']['external']=[0,26+len(ids)*1024,128+len(ids)*64,0,0]
    h['externalPath']=a.remote_dir.rstrip('/')+'/target-head.weight'
    reshape=next(o for o in short['oplists'] if o['name']=='/lm/lm_head/Linear/post_reshape')
    reshape['main']['dims']=[1,-1,len(ids)]
    convert_compact(short,a.output/'target-shortlist.mnn',a.mnn_convert)
    top=copy.deepcopy(short);logit=top['tensorName'].index('logits')
    top['tensorName'][logit]='vocabulary_scores';k=len(top['tensorName'])
    top['tensorName']+=['selection_k','selection_value','logits']
    top['oplists'] += [dict(type='Const',main_type='Blob',main=dict(dims=[1],dataFormat='NCHW',dataType='DT_INT32',int32s=[1]),name='selection_k',outputIndexes=[k],defaultDimentionFormat='NCHW'),
        dict(type='TopKV2',main_type='TopKV2',main=dict(T='DT_FLOAT',sorted=True,largest=True),name='dsp_greedy_top1',inputIndexes=[logit,k],outputIndexes=[k+1,k+2],defaultDimentionFormat='NCHW')]
    top['outputName']=['logits']
    convert_compact(top,a.output/'target-top1.mnn',a.mnn_convert)
    (a.output/'target-vocab.json').write_text(json.dumps({'ids':ids}),encoding='utf-8')

if __name__=='__main__':main()
