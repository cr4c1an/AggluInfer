"""Exercise the compiled gate's stream state and source-only decisions."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

EXE=sys.argv.pop(1)
ROOT=Path(__file__).resolve().parents[1]

def run(requests):
    common={'stream_id':'test','mode':'linguistic','source_lang':'ja'}
    rows=[{**common,'id':str(i),**q} for i,q in enumerate(requests)]
    result=subprocess.run([EXE,str(ROOT/'configs/policies.json')],
        input=''.join(json.dumps(q,ensure_ascii=False)+'\n' for q in rows),
        text=True,encoding='utf-8',capture_output=True,check=True)
    return [json.loads(x) for x in result.stdout.splitlines()]

class GateTest(unittest.TestCase):
    def test_example(self):
        qs=[json.loads(x) for x in (ROOT/'examples/source_updates.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual([x['generate'] for x in run(qs)],[True,False,False,True])

    def test_held_text_is_not_committed(self):
        es=run([{'arrival_ms':0,'source':'予定です。'},
            {'arrival_ms':400,'source':'予定です。はい'},
            {'arrival_ms':800,'source':'予定です。はい\n公園に行くとか'}])
        self.assertEqual([e['reason'] for e in es],['first','ling_backchannel','ling_open_clause'])

    def test_number_forces_update(self):
        es=run([{'arrival_ms':0,'source':'予定です。'},
                {'arrival_ms':500,'source':'予定です。3時から'}])
        self.assertEqual(es[-1]['reason'],'ling_number')

    def test_negation_split_across_updates(self):
        es=run([{'arrival_ms':0,'source':'行かな'}, {'arrival_ms':500,'source':'行かない'}])
        self.assertEqual(es[-1]['reason'],'ling_revision_cue')

    def test_revision_and_final(self):
        es=run([{'arrival_ms':0,'source':'予定です。'},
            {'arrival_ms':500,'source':'変更します。'},
            {'arrival_ms':1000,'source':'変更します。はい','is_final':True}])
        self.assertEqual([e['reason'] for e in es],['first','source_revision','final'])

    def test_maximum_wait(self):
        es=run([{'arrival_ms':0,'source':'予定です。'},
            {'arrival_ms':1000,'source':'予定です。はい'},
            {'arrival_ms':3000,'source':'予定です。はい\nはい'}])
        self.assertEqual(es[-1]['reason'],'maximum_wait')

    def test_language_bypass(self):
        es=run([{'arrival_ms':0,'source':'Hello','source_lang':'en'},
            {'arrival_ms':200,'source':'Hello there','source_lang':'en'}])
        self.assertEqual(es[-1]['reason'],'language_bypass')

    def test_reset(self):
        es=run([{'arrival_ms':500,'source':'予定です。'},
            {'arrival_ms':0,'source':'はい','reset_draft':True}])
        self.assertEqual(es[-1]['reason'],'first')

if __name__=='__main__': unittest.main()
