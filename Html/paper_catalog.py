"""从既有索引和 Markdown 提取阅读信息，不回写笔记。"""
import re
from pathlib import PurePosixPath
from urllib.parse import unquote

WIKI = re.compile(r'(?<!!)\[\[([^\]\n]+)\]\]')
ARXIV = re.compile(r'(?:arxiv[:.\s]*|arxiv\.org/(?:abs|pdf)/)(\d{4}\.\d{4,5})', re.I)


def is_private(text):
    header = re.match(r'\A\ufeff?---[ \t]*\r?\n(.*?)(?:\n---[ \t]*(?:\r?\n|$)|\Z)', text, re.S)
    return bool(header and re.search(r"""^\s*["']?publish["']?\s*:\s*["']?(?:false|no|off|0)\b""",
                                     header[1], re.I | re.M))


def target_name(target):
    raw = unquote(target.split('|')[0].rstrip('\\').split('#')[0].strip())
    return re.sub(r'\.md$', '', raw.rsplit('/', 1)[-1], flags=re.I).casefold()


def index_rows(text):
    for number, line in enumerate(text.splitlines(), 1):
        match = re.match(r'^\s*\|\s*(\d{4}-\d\d-\d\d)\s*\|', line)
        if match:
            links = WIKI.findall(line)
            stars = re.search('★{1,5}', line)
            yield number, line, target_name(links[-1]) if links else '', {
                'date': match[1], 'stars': len(stars[0]) if stars else 0,
                'pending': '待完成' in line,
            }


def note_path(path):
    return bool(re.search(r'(?:^|/)10-Papers/(?!Inbox/)[^/]+/[^/]+\.md$', path))


def enrich(files, docs, parse):
    by_name = {f['name'].casefold(): f for f in files if not f['isAssetDoc']}
    index = next((v for k, v in docs.items() if k in ('Paper-Index.md', 'AIReadPaper/Paper-Index.md')), '')
    records = {key: row for _, _, key, row in index_rows(index)}
    index_file = by_name.get('paper-index')
    if index_file:
        queue = []
        for _, line, key, row in index_rows(index):
            if row['pending'] and key not in by_name:
                queue.append({'name': line.split('|')[2].strip(), 'date': row['date']})
        index_file['queue'] = queue
    surveys = set()
    for f in files:
        p = f['path']
        if f['isAssetDoc'] or not (note_path(p) or '20-Surveys/' in p):
            continue
        links = {target_name(s) for s in WIKI.findall(docs[p])}
        f['links'] = sorted(by_name[k]['path'] for k in links if k in by_name and by_name[k] != f)
        if '20-Surveys/' in p:
            surveys.update(f['links'])
            continue
        info = parse(docs[p])
        row = records.get(f['name'].casefold(), {})
        status = f['status'].lower()
        phase = '精读中'
        if status in ('reviewed', 'verified', '已复核'):
            phase = '已复核'
        elif status in ('complete', 'completed', 'done', 'final', 'detailed-read', '精读完成', '已总结') or (not status and row.get('stars')):
            phase = '已总结'
        elif status in ('unread', 'todo', 'pending', '待读'):
            phase = '待读'
        rating = re.fullmatch(r'[1-5]', info.get('rating', ''))
        org = re.search(r'^[-* ]*\**(?:机构|作者单位|团队)\**[：:]\**\s*([^\n]+)', docs[p], re.M)
        f['paper'] = {
            'area': PurePosixPath(p).parent.name, 'phase': phase,
            'date': info.get('created') or row.get('date', ''),
            'stars': int(rating[0]) if rating else row.get('stars', 0),
            'pending': row.get('pending', False),
            'org': info.get('organization') or (org[1][:100] if org else ''),
            'source': info.get('source', ''), 'code': info.get('code', ''),
        }
    for f in files:
        if 'paper' in f and f['path'] in surveys:
            f['paper']['survey'] = True
