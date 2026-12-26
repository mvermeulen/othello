# Timeout replay

After the full round robin (11,988 games), every game lost on a **timeout** infraction (144 games) was played once more, under the same settings and on the same pinned cores. A repeat timeout stands as a real infraction; otherwise the replayed result replaces the original. No other infraction type occurred. The results in this folder are the ones after the replay.

| player | replayed | timed out again | cured |
|---|---|---|---|
| gemma4-31b/gen-1 | 80 | 77 | 3 |
| devstral-small-2-24b/gen-2 | 27 | 25 | 2 |
| ornith-15-35b/gen-3 | 19 | 18 | 1 |
| qwen36-35b/gen-1 | 13 | 13 | 0 |
| qwen36-35b/gen-2 | 2 | 2 | 0 |
| ornith-15-35b/gen-1 | 2 | 0 | 2 |
| **total** | **144** | **136** | **8** |

Most of the timeouts are deterministic bugs in the players, not machine noise:

- **gemma4-31b/gen-1** normally moves in well under a second. Its alpha-beta search handles a pass *before* checking `depth == 0` and recurses with `depth - 1`. A pass at a leaf therefore drives the depth negative, and the search runs without a depth limit until the referee's 5 s limit.
- **ornith-15-35b/gen-3** sets itself a 3.8 s deadline but reads the clock only every 262,144 nodes. At its speed of about 10,000–13,000 nodes a second, that is a check every 20 s or more, so the deadline rarely takes effect. Most moves are quick only because the search stops early once the score looks decided.
- **devstral-small-2-24b/gen-2** is a genuinely slow player (about 3 s for a typical worst move per game) that sometimes runs over the limit.

The conformance gate ran only once, at the start. When the tournament was resumed for the replay, each player kept its stored verdict (same code, same sha256), so the field stayed the same 37 players.
