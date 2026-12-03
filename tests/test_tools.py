import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]

def module(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'tools'/(name+'.py'))
    out=importlib.util.module_from_spec(spec);spec.loader.exec_module(out);return out

class ToolsTest(unittest.TestCase):
    def test_visual_assets_are_listed_for_manual_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'preview.png').write_bytes(b'\x89PNG\r\n\x1a\n')
            report=module('check_release').scan(root)
            self.assertEqual(report['visual_assets_require_manual_review'],['preview.png'])
            self.assertEqual(report['findings'],[])

    def test_scanner_flags_and_does_not_echo_secrets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'sample.txt').write_text('Owner: example-private-owner\n')
            report=module('check_release').scan(root,['example-private-owner'])
            self.assertEqual(report['findings'][0]['kind'],'private_term')
            self.assertNotIn('example-private-owner',json.dumps(report))

    def test_summary_preserves_measurement_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'events.jsonl'
            data=[{'generated':True,'total_ms':13,'inference':{'output_tokens':3,
                'prefill_ms':4,'decode_ms':8,'finish_reason':'replay_sequence_end'}},
                {'generated':False,'total_ms':1,'inference':None}]
            p.write_text('\n'.join('@@EVENT@@'+json.dumps(x) for x in data),encoding='utf-8')
            result=module('summarize_events').summarize(p)
            self.assertEqual((result['translations'],result['output_tokens'],result['engine_work_ms']),(1,3,14))
            self.assertEqual(result['measurement_mode'],'fixed_sequence_replay')
            self.assertFalse(result['quality_assessed'])

    def test_overlay_manifest_is_complete(self):
        manifest=json.loads((ROOT/'runtime/overlay-manifest.json').read_text())
        listed={x['path'] for x in manifest['files']}
        actual={p.relative_to(ROOT/'runtime/overlay').as_posix() for p in (ROOT/'runtime/overlay').rglob('*') if p.is_file()}
        self.assertEqual(listed,actual)
        for path in listed:
            self.assertFalse(Path(path).is_absolute())
            self.assertNotIn('..',Path(path).parts)

if __name__=='__main__': unittest.main()
