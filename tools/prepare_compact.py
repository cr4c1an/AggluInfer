"""Repack the supported 2B W4 export's FP16 group parameters; keep W4 codes."""
import argparse
import json
from pathlib import Path
import struct
import numpy as np
from model_io import convert_compact

def encode_half(values,mantissa,magnitude_bits,signed):
    half=values.astype('<f2').view('<u2')
    magnitude=(half & 0x7fff).astype('i4')
    sign=((half >> 8) & 0x80).astype('u1') if signed else 0
    shift=10-mantissa; limit=(1<<magnitude_bits)-1; step=1<<shift
    rounded=(magnitude+step//2)>>shift
    base=max(0,int(rounded.max()-limit+(1<<mantissa)-1)>>mantissa)<<10
    codes=rounded-(base>>shift)
    minimum=np.uint16(base+step).view('<f2').astype('f4')
    codes=np.where(np.abs(values)<minimum*0.5,0,np.clip(codes,1,limit)).astype('u1')
    recovered=np.where(codes,base+(codes.astype('u2')<<shift),0).astype('u2')
    assert not np.any(recovered>=0x7c00)
    if signed:
        sign=np.where(codes!=0,sign,0).astype('u1');recovered|=sign.astype('u2')<<8
    return codes|sign,base,recovered.view('<f2').astype('f4')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--graph',type=Path,required=True,help='Supported packed-C4 W4 graph JSON')
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--llm-config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mnn-convert',type=Path,required=True)
    a=p.parse_args()
    if (a.output/'llm.mnn.weight').resolve()==a.weights.resolve():
        p.error('Use a separate output directory; source weights must remain intact')
    a.output.mkdir(parents=True,exist_ok=True)
    graph=json.loads(a.graph.read_text(encoding='utf-8'))
    config=json.loads(a.llm_config.read_text(encoding='utf-8'));rows=[]
    with a.weights.open('rb') as src,(a.output/'llm.mnn.weight').open('wb') as dst:
        def copy(n):
            while n:
                block=src.read(min(n,8*1024*1024));assert block
                dst.write(block);n-=len(block)
        operations=sorted((o for o in graph['oplists'] if o.get('main',{}).get('external')),key=lambda o:o['main']['external'][0])
        for op in operations:
            main=op['main'];old,*sizes=main['external']
            assert old>=src.tell();copy(old-src.tell());main['external'][0]=dst.tell()
            if op['type']!='Convolution': copy(sum(sizes));continue
            w,alpha,*tail=sizes;copy(w)
            params=np.frombuffer(src.read(alpha),dtype='<f2').astype('f4').reshape(-1,2)
            offsets,scales=params.T
            sc,bs,ds=encode_half(scales,4,8,False);oc,bo,do=encode_half(offsets,3,7,True)
            channels=main['common']['outputCount'];groups=main['common']['inputCount']//64
            assert len(params)==channels*groups
            codes=np.stack((sc,oc),axis=1).reshape(channels,groups,2);tiles=(channels+31)//32
            codes=np.pad(codes,((0,tiles*32-channels),(0,0),(0,0)))
            packed=np.ascontiguousarray(codes.reshape(tiles,32,groups,2).transpose(0,2,1,3))
            alphaoff=dst.tell();dst.write(struct.pack('<HH',bs,bo)+bytes(124));dst.write(packed.tobytes())
            main['external'][2]=128+packed.nbytes;copy(sum(tail))
            rows.append({'op':op['name'],'scale_base':bs,'offset_base':bo,
                'max_scale_error':float(np.max(abs(ds-scales))),'max_offset_error':float(np.max(abs(do-offsets)))})
            if op['name']=='/lm/lm_head/Linear':
                config['tie_embeddings']['weight_offset']=main['external'][0]+w-channels*groups*32
                config['tie_embeddings']['alpha_offset']=alphaoff
                assert bs==bo==0 and alphaoff==984446230,'Unsupported tied-embedding layout'
        copy(a.weights.stat().st_size-src.tell())
    assert len(rows)==187 and (a.output/'llm.mnn.weight').stat().st_size==1000338838,'Unsupported model export'
    (a.output/'llm_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    convert_compact(graph,a.output/'llm.mnn',a.mnn_convert)
    (a.output/'compact-metadata.json').write_text(json.dumps({'projection_count':len(rows),'rows':rows},indent=2),encoding='utf-8')

if __name__=='__main__': main()
