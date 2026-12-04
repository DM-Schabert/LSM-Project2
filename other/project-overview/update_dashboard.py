#!/usr/bin/env python3
"""Embed project_data.json in index.html for reliable offline file:// opening.

Usage from repository root: python project_overview/update_dashboard.py
"""
from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parent
raw = (ROOT / 'project_data.json').read_text(encoding='utf-8')
data = json.loads(raw)
assert isinstance(data.get('investigations'), list), 'Missing investigations list'
assert isinstance(data.get('implementations'), list), 'Missing implementations list'
serialized = json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
html_path = ROOT / 'index.html'
html = html_path.read_text(encoding='utf-8')
pattern = r'(?<=<!-- DATA_START -->)\s*<script type="application/json" id="project-data">.*?</script>\s*(?=<!-- DATA_END -->)'
replacement = '\n  <script type="application/json" id="project-data">' + serialized + '</script>\n  '
updated, count = re.subn(pattern, lambda _:replacement, html, flags=re.S)
assert count == 1, 'Expected exactly one embedded JSON element'
html_path.write_text(updated, encoding='utf-8')
print(f'Updated {html_path.name} from {ROOT.joinpath("project_data.json").name}: '
      f'{len(data["investigations"])} investigations, {len(data["implementations"])} implementations.')
