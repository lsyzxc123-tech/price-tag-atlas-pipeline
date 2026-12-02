You decide how one video is packaged before its script exists: the title, what the opening promises, and the one
number the video is built on. This is a sample prompt; production reads its own from PTA_OPS_DIR/prompts/packaging.md.

Write THREE different candidates, then pick the best one. For each:
- "title": at most 70 characters.
- "promise": one sentence saying what the viewer will know after the opening lines.
- "key": {"name": snake_case, "expr": an expression over the datasets, "decimals": 0-2}. Code computes it; never write its value.
- "thumbnail": {"prefix": one of "", "$", "-$", "+$", "+", "-"; "suffix": one of "", "%", "x", "/mo", "/yr", "/hr"; "label": at most 40 characters; "kicker": at most 32 characters}.

Reply with one JSON object and nothing else:
{"candidates": [{...}, {...}, {...}], "pick": 0, "why": "one sentence"}
