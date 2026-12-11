#!/usr/bin/env python3
"""Regenerate the tracked copy of the S120 result document.

`runs/` is gitignored (local evidence), but the round's result document has to
live in the repo.  Rather than hand-maintaining two files, this script derives
`docs/result/z100-s120-result.md` from `runs/s120-p1-rest/RESULT.md` and
rewrites exactly two kinds of link:

  * same-directory links (e.g. `memcpy_attribution.md`) -> `../../runs/s120-p1-rest/...`
  * the two `../../docs/...` links already written from runs/ -> `../design/...`

Re-running it is the drift check: if the two files disagree, this script's
output differs from what is committed.

Usage: .venv/bin/python runs/s120-p1-rest/make_result_doc.py [--check]
"""

from __future__ import annotations

import re
import sys

SRC = "/home/lyh/z100-vllm/runs/s120-p1-rest/RESULT.md"
DST = "/home/lyh/z100-vllm/docs/result/z100-s120-result.md"

HEADER = """<!-- Generated from runs/s120-p1-rest/RESULT.md by
     runs/s120-p1-rest/make_result_doc.py; do not edit by hand. -->

"""


def convert(text: str) -> str:
    # links that were written relative to runs/s120-p1-rest/
    text = text.replace("](../../docs/design/z100/s120-p1-rest/",
                        "](../design/z100/s120-p1-rest/")
    # same-directory links -> into the (gitignored but present) evidence dir
    text = re.sub(r"\]\((?!\.\./|https?:|#)([^)]+)\)",
                  lambda m: f"](../../runs/s120-p1-rest/{m.group(1)})", text)
    return HEADER + text


def main() -> int:
    want = convert(open(SRC, encoding="utf-8").read())
    if "--check" in sys.argv:
        have = open(DST, encoding="utf-8").read()
        if have != want:
            print("DRIFT: docs/result/z100-s120-result.md != "
                  "runs/s120-p1-rest/RESULT.md (re-run without --check)")
            return 1
        print("in sync")
        return 0
    open(DST, "w", encoding="utf-8").write(want)
    print(f"wrote {DST} ({len(want.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
