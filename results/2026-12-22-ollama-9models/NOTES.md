# Notes on this run

Hand-written observations to go with the generated [README.md](README.md). The data behind
every claim is in [generations.csv](generations.csv) and in each generation's
`players/<slug>/gen-<n>/generation.json`.

## Two conditions

- **As packaged** (`configs/models.yaml`): 9 models x 3 generations, using each model's Ollama
  defaults. Run 2026-12-22 10:47 to 2026-12-23 00:25.
- **Recommended settings** (`configs/models-rerun.yaml`, slugs ending `-pp15`): mimo-v2.6:9b and
  ornith-1.5:9b again, with `presence_penalty: 1.5` (the value Ollama ships for qwen3.5, the
  same architecture) and at most 16,384 output tokens per response, thinking included. Prompt,
  spec, template, time budget and feedback turns are unchanged. Run 2026-12-23 05:25 to 11:28.

## Findings

1. **Only gemma4:12b passed reliably: 3 of 3**, in 16 to 22 minutes, using well under half
   its hour. It ran the self-test early and kept improving after the first pass.
2. **Small models couldn't drive the agent at all.** phi4-mini, llama3.2:3b and both
   qwen2.5-coder sizes printed tool calls as text (`{"name": "write", ...}`) or pasted code
   into the chat instead of calling tools, so nothing (or only fragments) reached `player.py`.
   Each used up its three feedback turns in 1 to 6 minutes. phi4-mini's first generation
   answered "I'm sorry, but I can't assist with that."
3. **qwen3.5 (4b and 9b) used the tools well but never got the move rules right.** All 6
   generations worked the full hour (up to 125 steps and 11 self-tests in one run) and ended
   with illegal moves, TypeErrors or timeouts.
4. **mimo and ornith stalled as packaged.** 5 of their 6 generations ended in a single
   response that ran 30 minutes until opencode gave up waiting (likely runaway thinking). mimo
   ships `presence_penalty 0`, and ornith sets no sampling parameters.
5. **With the recommended settings, the stalls changed:**
   - **mimo** no longer stalled: all 3 generations worked the full hour (23 to 53 steps,
     31k to 39k tokens) but left broken code (a startup crash, an `IndexError` on every move,
     unpacking errors). It mostly tested with its own throwaway scripts and barely ran the
     conformance self-test, so it never saw the report that would have shown the bugs.
   - **ornith** still produced runaway responses, now ended by the cap (one response hit
     exactly 16,384 tokens), but it got far enough to write code in all 3 generations, and
     **gen-3 passed** (`passed_after_timeout`: its last self-tests passed, and the file left
     at the deadline passed the full check). Gens 1 and 2 returned `{"move": None}` for every
     position.

   So sampling settings decided whether these two models could work at all, which matters
   for any comparison that uses Ollama defaults.

## Speed

Output speed is set by memory bandwidth: model size x tokens/s comes out at about 55 to 70
GB/s for nearly every model on this machine (memory shared by CPU and GPU on a 128-bit bus). gemma4:12b is
the exception, at about 19 tok/s from an 8 GB file, so it must read far less than its whole
file per token. At about 9 to 12 tok/s for the 9B models, one 16,384-token response takes
roughly 25 minutes of the 60-minute budget.

## Preliminary play strength

Before this archive, the three gemma4 players were tried against the baselines in small test
tournaments (not part of this record): gen-1 rated about 62 (random = 0, greedy about 0 to 70),
gen-2 about 352 (above positional), and gen-3 failed the tournament conformance gate on one
position by going over 5 s per move (fixed-depth search with no clock). The tournament configs
`configs/llm-preview.yaml` and `configs/llm-tournament.yaml` now read their players from this
archive.
