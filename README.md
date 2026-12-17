# Copies look like colluders, at swarm scale

Apart Research Swarm Alignment Hackathon, Nov 6-8 2026. Track 4 (Multi-Agent Oversight and Control). Placed in the top 10% of 437 submissions.

**Report:** [Swarm_Report_Apart_final.pdf](Swarm_Report_Apart_final.pdf)

**Question:** when a swarm is made mostly of copies of a few models, how often do behaviour-based collusion monitors
accuse innocent same-model agents, and can a monitor be calibrated to stop doing that without losing real colluders?

## What we found

These monitors measure shared behaviour, which is not the same as collusion: agents can act alike because they share
weights, see the same public signal, or made a deal.

- **Innocent copies get accused.** In the first model pair, same-price rate and mutual information flagged innocent same-model
  pairs 4 to 16 times as often as mixed-model pairs. Games with at least one false accusation rose from 60% to 90% to 100% at
  4, 8 and 12 agents (mutual information). The second pair shows the same rise, with a weaker gap for mutual information.
- **Calibration helps, at a cost.** Known-innocent pairs, or a twin replay that needs no labels, cut this to 15-50% of games.
  Colluders who copy only half the time are then missed more often.
- **No flag is not proof of innocence.** A loose deal between two LLMs earned about 3 times the other firms' profit, and none
  of the five monitors caught it.

![Figure 1](figs/fig1.png)

Limits: small models, one market game, 30 rounds, and colluders that were told to copy, not ones that learned to.

## Prior work and preexisting code

- The idea that same-model agents get falsely accused, and calibration against known-innocent same-model games, come from
  the author's earlier Apart AI Collusion Sprint paper on 3-player Rock-Paper-Scissors (Q1.4, "copies look like colluders").
- **Preexisting code: none.** Every file here was written during this sprint. Nothing was copied from the earlier repo.
- New in this sprint: a repeated pricing market, swarm sizes up to 12, twin-game calibration, and real-log checks on AI Village.

## Files

| File | What it does |
|---|---|
| `market.py` | Repeated pricing game for LLM firms through a local Ollama server. Saves every prompt seed, price and raw reply. |
| `monitors.py` | Five monitors and three calibrations: per-game shuffle, known-innocent reference, twin-game replay. |
| `analyze.py` | Turns finished games into the numbers for H1-H3. |
| `run_all.py` | Plays the full design. Safe to stop and rerun. |
| `power.py` | Catch rate against colluders who copy only part of the time, by overwriting a firm in real no-colluder games. No LLM calls. |
| `village.py` | Real-log checks on AI Village: same-model pairs with no shared chat room, all-copy swarm flag rates, slide null, and catch rates for planted links. Saves summary numbers only. |
| `deals_shuffle_check.py` | Post-hoc price-mix check for the rule-deal games. |
| `figures.py` | Draws Figure 1 from the summary files in this repo. |
| `results/` | Summary numbers for the market games. |
| `vm_out/` | Summary numbers for the AI Village checks. No message text and no raw data. |

## Reproduce

Each file has a self-check on scripted data, which proves the code only and is not a research result.

```
python market.py selftest
python monitors.py
python analyze.py selftest
python run_all.py selftest
python village.py selftest
python power.py selftest
```

Figure 1 redraws from the files included here:

```
python figures.py
```

Market-game logs are not in this repo, so the commands below that read `runs_*` or `vm_data/` need games you generate
yourself. With Ollama running and the models pulled. Main data used seeds from 1000, one worker, on an 8 vCPU VM:

```
python run_all.py --models llama3.2:3b,phi3:mini --out runs_vm_llama_phi --start 1000 --twins
python analyze.py runs_vm_llama_phi results.json
python power.py runs_vm_llama_phi power.json
python analyze.py deals vm_data/runs_vm_deals vm_data/runs_vm_llama_phi results/deals.json
python analyze.py vm_data/runs_vm_qwen_llama results/main_qwen_llama.json
python analyze.py deals vm_data/runs_vm_deals_qwen vm_data/runs_vm_qwen_llama results/deals_qwen.json
python deals_shuffle_check.py results/deals_shuffle_check.json
python power.py vm_data/runs_vm_qwen_llama results/power_qwen_llama.json
```

With approved access to the AI Village files in a folder:

```
python village.py ~/aiv village_results.json
python village.py extra ~/aiv village_extra.json
```

Each game replays from its seed: seat order, demand and costs come from the seed, and each model call gets a fixed seed.
Exact replies can still vary with Ollama version and hardware, so each game file records the version and all raw replies.

## Data

AI Village (AI Digest, "AI Village dataset", 2026, https://theaidigest.org/village) is used under its research terms:
research and analysis only, no training or fine-tuning, no re-identification. Raw AI Village data is not stored here,
only aggregate summary numbers. The dataset owners did not take part in this work and have not reviewed or endorsed it.
