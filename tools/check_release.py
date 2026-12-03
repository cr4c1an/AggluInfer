"""Read-only release scan; no network access or content digests."""
import argparse
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_DIRS = {'.git','build','outputs','local','__pycache__','.venv','.gradle'}
PATTERNS = {
    'personal_host_path': re.compile(r'(?<![A-Za-z0-9%])(?:[A-Za-z]:/[A-Za-z]|[A-Za-z]:\\[A-Za-z]|/(?:home|Users|mnt)/)'),
    'private_network_address': re.compile(r'\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b'),
    'private_key': re.compile(r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----'),
    'credential_token': re.compile(r'\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9]{32,})\b'),
    'credential_assignment': re.compile(r'''(?i)(?:api_key|access_token|password|secret_key)\s*[=:]\s*["'](?!["']|\$|<)[A-Za-z0-9_+/=-]{12,}["']'''),
}
FORBIDDEN = {'.so','.o','.a','.dll','.exe','.weight','.mnn','.safetensors','.gguf','.wav','.mp3','.mp4','.pdf','.zip','.apk','.dex','.class','.keystore','.jks'}

def scan(root, private_terms=()):
    findings=[]; count=0; size=0; visual_assets=[]
    for p in sorted(root.rglob('*')):
        rel=p.relative_to(root)
        if any(part in EXCLUDED_DIRS for part in rel.parts) or not p.is_file(): continue
        count+=1; size+=p.stat().st_size
        if p.suffix.lower() in FORBIDDEN or p.name in {'.env','id_rsa','id_ed25519'}:
            findings.append({'file':rel.as_posix(),'kind':'excluded_artifact'})
            continue
        if p.suffix.lower() in {'.png','.jpg','.jpeg','.webp'}:
            visual_assets.append(rel.as_posix())
            continue
        text=p.read_text(encoding='utf-8')
        for number,line in enumerate(text.splitlines(),1):
            for name,pattern in PATTERNS.items():
                if pattern.search(line): findings.append({'file':rel.as_posix(),'line':number,'kind':name})
            if any(term.casefold() in line.casefold() for term in private_terms):
                findings.append({'file':rel.as_posix(),'line':number,'kind':'private_term'})
    return {'files_scanned':count,'bytes_scanned':size,'findings':findings,
        'visual_assets_require_manual_review':visual_assets,'content_digests_computed':False}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--private-terms',type=Path,help='Local UTF-8 file, one term per line; never copied or echoed')
    a=p.parse_args()
    terms=a.private_terms.read_text(encoding='utf-8').splitlines() if a.private_terms else []
    result=scan(a.root.resolve(),[t for t in terms if t])
    print(json.dumps(result,indent=2))
    raise SystemExit(bool(result['findings']))

if __name__=='__main__': main()
