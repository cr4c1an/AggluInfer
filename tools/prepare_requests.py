"""Format caller-owned source updates with a local Hugging Face tokenizer."""
import argparse
import json
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tokenizer', required=True)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--instruction', default='Translate the current source text into Chinese. Output only its translation.')
    p.add_argument('--background-source', type=Path)
    p.add_argument('--background-translation', type=Path)
    p.add_argument('--steps', type=int, default=512)
    p.add_argument('--prefix-cache', action='store_true')
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    system = a.instruction
    history = ''
    if a.background_source:
        system += '\nKnown background source:\n' + a.background_source.read_text(encoding='utf-8')
    if a.background_translation:
        history = a.background_translation.read_text(encoding='utf-8')
        system += '\nPreviously completed translation:\n' + history
    system += '\nTranslate only the current source supplied in the user message.'
    previous_ids = []
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('w', encoding='utf-8') as out:
        for line in a.input.read_text(encoding='utf-8').splitlines():
            if not line.strip(): continue
            request = json.loads(line)
            if request.get('reset_draft'): previous_ids = []
            messages = [{'role':'system','content':system}, {'role':'user','content':request['source']}]
            prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            ids = tok.encode(prompt, add_special_tokens=False)
            common = 0
            for old, new in zip(previous_ids, ids):
                if old != new: break
                common += 1
            request.update(system=system, prompt=prompt, expected_input_ids=ids,
                history_translation=history, steps=a.steps, stop_at_eos=True,
                use_prefix_cache=a.prefix_cache, cache_prefix_tokens=common)
            previous_ids = ids
            out.write(json.dumps(request, ensure_ascii=False) + '\n')

if __name__ == '__main__':
    main()
