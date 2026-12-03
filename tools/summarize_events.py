"""Summarize worker events; loading and source-arrival waiting are not engine work."""
import argparse
import json
from pathlib import Path

def summarize(path):
    events = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if line.startswith('@@EVENT@@'): line = line[len('@@EVENT@@'):]
        elif not line.startswith('{'): continue
        event = json.loads(line)
        if 'generated' in event and 'total_ms' in event: events.append(event)
    done = [e['inference'] for e in events if e['generated']]
    replay = any(x.get('finish_reason') in {'replay_sequence_end','frozen_sequence_end'} for x in done)
    return {'events':len(events), 'translations':len(done),
        'output_tokens':sum(x['output_tokens'] for x in done),
        'prefill_ms':sum(x['prefill_ms'] for x in done),
        'decode_ms':sum(x['decode_ms'] for x in done),
        'engine_work_ms':sum(e['total_ms'] for e in events),
        'measurement_mode':'fixed_sequence_replay' if replay else 'natural_generation',
        'quality_assessed':False}

def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('events',type=Path)
    a=p.parse_args(); print(json.dumps(summarize(a.events),indent=2))

if __name__ == '__main__': main()
