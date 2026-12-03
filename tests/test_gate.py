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

    def test_korean_connective_then_completed_sentence(self):
        es=run([{'source_lang':'ko','arrival_ms':0,'source':'안녕하세요'},
            {'source_lang':'ko','arrival_ms':700,'source':'안녕하세요 자료를 준비하고'},
            {'source_lang':'ko','arrival_ms':1400,'source':'안녕하세요 자료를 준비하고 회의를 시작합니다'}])
        self.assertEqual([e['reason'] for e in es],['first','ko_open_clause','ko_sentence_end'])

    def test_korean_held_text_survives_backchannel(self):
        es=run([{'source_lang':'ko','arrival_ms':0,'source':'안녕하세요'},
            {'source_lang':'ko','arrival_ms':500,'source':'안녕하세요 자료를 준비하고'},
            {'source_lang':'ko','arrival_ms':1000,'source':'안녕하세요 자료를 준비하고 네'}])
        self.assertEqual(es[-1]['reason'],'ko_open_clause')

    def test_korean_negative_and_number_override_wait(self):
        for tail in ['자료가 없어서','자료를 준비하지 않으면','3시부터']:
            es=run([{'source_lang':'ko','arrival_ms':0,'source':'안녕하세요'},
                {'source_lang':'ko','arrival_ms':500,'source':'안녕하세요 '+tail}])
            self.assertTrue(es[-1]['generate'])
        es=run([{'source_lang':'ko','arrival_ms':0,'source':'오늘은 가지 않'},
            {'source_lang':'ko','arrival_ms':500,'source':'오늘은 가지 않습니다'}])
        self.assertEqual(es[-1]['reason'],'ko_sentence_end')

    def test_korean_ambiguous_nouns_and_polite_question(self):
        for tail in ['라면','사고','가는데요','준비합니까','뭡니까','삽니까']:
            es=run([{'source_lang':'ko','arrival_ms':0,'source':'안녕하세요'},
                {'source_lang':'ko','arrival_ms':500,'source':'안녕하세요 '+tail}])
            self.assertTrue(es[-1]['generate'])

    def test_korean_spacing_and_pending_predicate(self):
        es=run([{'source_lang':'ko','arrival_ms':0,'source':'안녕하세요'},
            {'source_lang':'ko','arrival_ms':500,'source':'안녕하세요 서울에서'},
            {'source_lang':'ko','arrival_ms':1000,'source':'안녕하세요 서울에서 안내를 시작합니다'}])
        self.assertEqual([e['reason'] for e in es],['first','ko_pending_predicate','ko_sentence_end'])

    def test_korean_backchannel_revision_final_and_timeout(self):
        es=run([{'source_lang':'ko','arrival_ms':0,'source':'회의를 시작합니다'},
            {'source_lang':'ko','arrival_ms':500,'source':'회의를 시작합니다 네'},
            {'source_lang':'ko','arrival_ms':3000,'source':'회의를 시작합니다 네 네'},
            {'source_lang':'ko','arrival_ms':3500,'source':'회의를 시작하지 않습니다'},
            {'source_lang':'ko','arrival_ms':4000,'source':'회의를 시작하지 않습니다 네','is_final':True}])
        self.assertEqual([e['reason'] for e in es],['first','ko_backchannel','maximum_wait','source_revision','final'])

if __name__=='__main__': unittest.main()
