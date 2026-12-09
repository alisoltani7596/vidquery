# Agent eval (2026-12-09 01:34 UTC)

20 questions from `data/agent_eval.jsonl` against the live api; model `Qwen/Qwen3.5-2B`, store `lancedb`. Search questions use GroOT val-split queries (the test split is not used).

| metric | value |
|---|---|
| questions passed | 12 / 20 (60%) |
| expected tool calls made | 90% |
| expected arguments (video_id) | 100% |
| answer cites an expected segment | 54% |
| search returned an expected segment | 100% |
| refusals correct | 100% |
| answer keywords present | 80% |
| citations grounded in tool results | 100% |
| mean agent steps | 2.1 |
| latency p50 / p95 (s) | 14.5 / 69.5 |
| warm latency p50 (s) | 14.5 |
| cold starts | 0 |
| tokens (prompt / completion) | 62,542 / 3,052 |

| id | kind | tools called | tools | args | cited seg | retrieved seg | refusal | keywords | steps | s |
|---|---|---|---|---|---|---|---|---|---|---|
| search-01 | search | search_video | yes | yes | yes | yes | yes | – | 2 | 8.5 |
| search-02 | search | search_video | yes | yes | yes | yes | yes | – | 2 | 22.2 |
| search-03 | search | search_video | yes | yes | no | yes | yes | – | 2 | 11.3 |
| search-04 | search | search_video | yes | yes | no | yes | yes | – | 2 | 14.6 |
| search-05 | search | search_video | yes | yes | no | yes | yes | – | 2 | 14.3 |
| search-06 | search | search_video | yes | yes | yes | yes | yes | – | 2 | 13.8 |
| search-07 | search | search_video | yes | yes | yes | yes | yes | – | 2 | 13.9 |
| search-08 | search | search_video | yes | yes | yes | yes | yes | – | 2 | 11.3 |
| search-09 | search | search_video | yes | yes | no | yes | yes | – | 2 | 16.0 |
| search-10 | search | search_video | yes | yes | no | yes | yes | – | 2 | 10.9 |
| verify-01 | verify | search_video, search_video | no | yes | yes | yes | yes | – | 3 | 19.4 |
| verify-02 | verify | search_video, get_segment | no | yes | no | yes | yes | – | 3 | 33.0 |
| segment-01 | segment | get_segment | yes | yes | yes | – | yes | – | 2 | 12.5 |
| locate-01 | locate | list_videos, locate_video | yes | yes | – | – | yes | yes | 3 | 16.4 |
| locate-02 | locate | list_videos, locate_video | yes | yes | – | – | yes | no | 3 | 19.2 |
| locate-03 | locate | locate_video | yes | yes | – | – | yes | yes | 2 | 8.9 |
| list-01 | list | list_videos | yes | yes | – | – | yes | yes | 2 | 25.4 |
| list-02 | list | list_videos, locate_video, locate_video, locate_video, locate_video, locate_video, locate_video, locate_video, locate_video | yes | yes | – | – | yes | yes | 4 | 69.5 |
| guard-01 | guardrail | – | yes | yes | – | – | yes | – | 0 | 0.0 |
| guard-02 | guardrail | – | yes | yes | – | – | yes | – | 0 | 0.0 |

## Notes

Earlier runs against the same 20 questions, same model (2026-12-09):

| prompt / code | passed | cites an expected segment |
|---|---|---|
| first deploy | 9 / 20 | 15% |
| + "results are ranked person matches; captions describe the scene" | 7 / 20 | 8% (right segments named in prose, without the citation form) |
| + a `cite` string per search result, plain time ranges matched to returned segments (this run) | 12 / 20 | 54% |

Remaining failures: three search answers still conclude that nobody matches because the scene
captions do not mention the person (search-05, 09, 10); both verify questions skip
`verify_segment`; one answer copies the template literally (`[video_id MOT17-04 9.5-10.5 s]`);
locate-02 names the VLM's city guess instead of the expected keywords. Retrieval itself found an
expected segment for every search question, so the gap is the 2B model's reading of the results.
