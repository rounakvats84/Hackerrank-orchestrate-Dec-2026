"""Spot-check code/cache/media_index.json against gold sample visual & video timestamp claims."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = CODE_DIR.parent / "dataset"
CACHE_PATH = CODE_DIR / "cache" / "media_index.json"


def main() -> int:
    if not CACHE_PATH.exists():
        print(f"Cache not found: {CACHE_PATH}")
        return 1
    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    items = cache.get("items", {})
    print(f"Total indexed media files: {len(items)}")

    # Check key sample ads:
    # - ad_13 (Starbucks video: case_01 cites 00:03-00:04 phone shot "Order ahead in the app", case_34 cites 00:04-00:07.8 pickup-time selector)
    # - ad_101 / ad_102 (CHAGEE stills: case_32 cites 1-cup oolong vs 2-cup matcha)
    # - ad_85 / peer Meesho ad (case_33 cites Meesho free delivery + first-order discount)
    conn = sqlite3.connect(str(DATASET_DIR / "ads.sqlite"))
    conn.row_factory = sqlite3.Row
    ads = {r["ad_id"]: dict(r) for r in conn.execute("SELECT * FROM ads").fetchall()}
    conn.close()

    check_ads = ["ad_13", "ad_101", "ad_102", "ad_139", "ad_142"]
    # Also find Meesho peer ad
    for aid, a in ads.items():
        if "meesho" in (a.get("brand") or "").lower():
            check_ads.append(aid)

    for aid in check_ads:
        a = ads.get(aid)
        if not a:
            continue
        print(f"\n=== {aid} ({a['brand']}, {a['ad_source']}) ===")
        print(f"  copy: {(a['ad_copy'] or '')[:140]}")
        for mp in (a["media_path"] or "").splitlines():
            mp = mp.strip()
            if not mp:
                continue
            entry = items.get(mp)
            if not entry:
                print(f"  [MISSING] {mp}")
                continue
            if entry["media_type"] == "image":
                print(f"  [IMG] {mp}: {json.dumps(entry.get('analysis'), ensure_ascii=False)[:450]}")
            else:
                print(f"  [VID] {mp} (dur={entry.get('duration_sec')}s, audio_lang={entry.get('audio_language')})")
                print(f"    transcript: {(entry.get('full_transcript') or '')[:220]}")
                for w in entry.get("measured_segment_windows", [])[:4]:
                    print(f"    window {w['window_label']}: frames={[(f['timestamp'], f.get('scene','')[:80], f.get('on_screen_text','')[:50]) for f in w.get('visual_frames', [])]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
