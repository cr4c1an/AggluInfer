"""MNN 3.6.2 JSON conversion and the prototype's compact-storage tag."""
import json
from pathlib import Path
import struct
import subprocess

def convert_compact(graph, output, converter):
    output=Path(output)
    path=output.with_suffix('.json')
    path.write_text(json.dumps(graph,ensure_ascii=False),encoding='utf-8')
    subprocess.run([str(converter),'-f','JSON','--modelFile',str(path),
        '--MNNModel',str(output),'--transformerFuseC4=0'],check=True)
    data=bytearray(output.read_bytes())
    def pointer(p): return p+struct.unpack_from('<I',data,p)[0]
    def field(table,slot):
        vt=table-struct.unpack_from('<i',data,table)[0]
        off=struct.unpack_from('<H',data,vt+slot)[0]
        assert off
        return table+off
    vector=pointer(field(pointer(0),10))
    assert struct.unpack_from('<I',data,vector)[0]==len(graph['oplists'])
    for i,op in enumerate(graph['oplists']):
        if op['type']!='Convolution' or not op.get('main',{}).get('quanParameter'): continue
        table=pointer(vector+4+i*4)
        quant=pointer(field(pointer(field(table,8)),10))
        storage=field(quant,34)
        assert data[storage]==1
        data[storage]=4
    output.write_bytes(data)
