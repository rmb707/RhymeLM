"""Extract notes from macOS Apple Notes into gitignored data/private/.

Uses JXA (osascript -l JavaScript) to read note metadata and plaintext from the
local Notes app without requiring Full Disk Access on the SQLite store.
Output goes strictly under a gitignored directory; nothing prints note text.

Usage:
    python -m rhymelm.ingest.apple_notes --out data/private/apple_notes.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import unicodedata
from dataclasses import asdict
from pathlib import Path

from rhymelm.ingest.obsidian import NoteRecord, SMART, score_text

JXA_SCRIPT = r"""
ObjC.import('stdlib');
const app = Application('Notes');
const out = [];
for (const acc of app.accounts()) {
  const accName = acc.name();
  for (const folder of acc.folders()) {
    const folderName = folder.name();
    if (folderName === 'Recently Deleted') continue;
    const notes = folder.notes;
    if (notes.length === 0) continue;
    const ids = notes.id();
    const names = notes.name();
    const bodies = notes.plaintext();
    const modDates = notes.modificationDate();
    for (let i = 0; i < ids.length; i++) {
      out.push({
        apple_id: String(ids[i] || ''),
        account: String(accName || ''),
        folder: String(folderName || ''),
        title: String(names[i] || ''),
        text: String(bodies[i] || ''),
        modified: modDates[i] ? modDates[i].toISOString() : '',
      });
    }
  }
}
JSON.stringify(out);
"""


def clean_apple_plaintext(raw: str, title: str) -> str:
    text = unicodedata.normalize("NFKC", raw).translate(SMART)
    lines = [ln.rstrip() for ln in text.splitlines()]
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and title and lines[0].strip().lower() == title.strip().lower():
        lines.pop(0)
    out = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


def fetch_apple_notes(use_cmu: bool = True) -> list[dict]:
    proc = subprocess.run(
        ["osascript", "-l", "JavaScript", "-e", JXA_SCRIPT],
        capture_output=True,
        text=True,
        check=True,
    )
    raw_notes = json.loads(proc.stdout)
    cmu = None
    if use_cmu:
        from rhymelm.data.phonemes import get_cmu_dict
        cmu = get_cmu_dict()

    records: list[dict] = []
    for item in raw_notes:
        title = item["title"].strip() or "Untitled"
        text = clean_apple_plaintext(item["text"], title)
        score, rhyme, n, words = score_text(text, cmu)
        rel_s = f"apple_notes/{item['account']}/{item['folder']}/{title}#{item['apple_id']}"
        rec = NoteRecord(
            id="an-" + hashlib.sha1(item["apple_id"].encode()).hexdigest()[:12],
            rel_path=rel_s,
            title=title,
            apple_folder=item["folder"],
            text=text,
            audio=[],
            n_lines=n,
            n_words=words,
            lyric_score=score,
            end_rhyme_rate=rhyme,
            text_sha=hashlib.sha1(re.sub(r"\W+", "", text.lower()).encode()).hexdigest(),
        )
        d = asdict(rec)
        d["modified"] = item["modified"]
        d["account"] = item["account"]
        records.append(d)
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="data/private/apple_notes.jsonl")
    ap.add_argument("--no-cmu", action="store_true")
    args = ap.parse_args()

    recs = fetch_apple_notes(use_cmu=not args.no_cmu)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_folder: dict[str, int] = {}
    for r in recs:
        by_folder[r["apple_folder"]] = by_folder.get(r["apple_folder"], 0) + 1
    print(f"apple_notes={len(recs)} words={sum(r['n_words'] for r in recs):,} folders={by_folder} -> {out}")


if __name__ == "__main__":
    main()
