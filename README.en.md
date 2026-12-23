# coding-agent-from-scratch

[中文](README.md) · **English**

[![tests](https://github.com/Darrenus/coding-agent-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/Darrenus/coding-agent-from-scratch/actions/workflows/tests.yml)

A terminal coding agent written from scratch, with no agent framework. Every line
is hand-written, and every design decision has to come with a reason.

~1,900 lines of core code. Seven tools
(`read_file` / `list_files` / `grep` / `edit_file` / `bash` / `delegate` / `run_tests`),
272 tests. Three extensions are off by default: a rules file with hooks, on-demand skills, and an MCP client.

> Modules 0–15 are complete. Every number below comes from raw data committed under
> `results/` and can be re-derived. **Nothing is stated as a conclusion unless it was
> measured** — including five modules whose findings turned out to be negative.

## Running it

```bash
mkdir -p ~/.config/agent-from-scratch
echo "DEEPSEEK_API_KEY=sk-..." > ~/.config/agent-from-scratch/env
chmod 600 ~/.config/agent-from-scratch/env

pip install -r requirements.txt
python3 -m unittest test_tools test_sandbox test_cart test_providers test_main10 test_calibrate test_polyglot test_sft_data test_extensions test_skills_experiment test_mcp test_load_experiment -v  # no model calls, no cost
python3 agent.py                       # run one task
python3 experiment.py 10               # run a controlled experiment
```

> On every push, GitHub Actions runs these offline tests on Linux (`.github/workflows/tests.yml`); Linux has no Seatbelt,
> so the sandbox tests skip there. The full sandbox tests run on macOS (`macos.yml`), on manual trigger plus once a
> week, because GitHub's macOS runners often can't be acquired.

**Switching models (module 10).** Supported models and their prices live in `providers.py`;
all of them use the OpenAI-compatible API. The main experiment uses 4 models
(`providers.MAIN`): DeepSeek in two tiers + qwen-flash + glm-5.3-flash. Add `DASHSCOPE_API_KEY` / `ZHIPU_API_KEY` to the env file
only for the providers you use:

```bash
AGENT_MODEL=qwen-flash python3 agent.py          # run once with a given model
python3 evaluate.py pilot                        # one pilot run per model that has a key
python3 evaluate.py main10 qwen-flash            # main experiment: 180 runs per model, resumable
python3 evaluate.py main10-report                # one noise-calibrated table per model and task type
python3 evaluate.py main10-bootstrap             # cross-model: per-task medians + bootstrap 95% CIs, looks for flips
python3 calibrate.py offline                     # simulate a short probe from main-experiment data (no cost)
python3 calibrate.py probe <model>               # new model: run a real probe and save its calibrated config
python3 calibrate.py validate <model>            # compare calibrated vs default config on held-out tasks
python3 polyglot.py                              # self-check Aider Polyglot tasks: stub fails, reference passes
python3 evaluate.py polyglot <model> [lang,...]  # run Polyglot tasks with the default config (agent protocol)
python3 evaluate.py polyglot <model> all --aider # run with Aider's two-try protocol
python3 evaluate.py polyglot-report <model> [aider] # per-language summary
```

Each run's full conversation (tool definitions, per-step usage) is saved as `results/traces/<model>/<task>__<time>.json`
(not committed); the result row's `trace` field points to it. Set `AGENT_TRACE_DIR=` to empty to turn this off.

Every call's cost is appended to `results/_ledger.jsonl` (not committed). Once the running total reaches
`BUDGET_CNY` (¥200 by default), further calls are refused and results already collected are still saved.

## What was actually measured

### A tool description is part of the prompt, not a comment

Same task, same model (DeepSeek v4-flash), changing only the `grep` tool's
description. 10 runs per arm, arms interleaved with randomised order each round so
that time cannot become a confounding variable.

| | description = "search" | description states the purpose |
|---|---|---|
| used grep on the first step | 4/10 | 10/10 |
| mean input tokens | 7,966 ± 3,132 | 5,918 ± 1,845 |
| total `read_file` calls | 24 | 13 |

**But the mean lies.** Split by step count:

| | 3-step runs | 4-step runs |
|---|---|---|
| description = "search" | 6 runs, mean 5,606 | **4 runs**, mean 11,505 |
| description states purpose | 9 runs, mean 5,344 | **1 run**, 11,078 |

At the same step count the two arms cost almost the same. **The real difference is
the probability of needing a 4th step: 40% vs 10%.** A 4th step costs roughly
6,100 extra tokens; `(0.4 − 0.1) × 6,100 ≈ 1,830` predicts the observed difference
of 2,048.

Conclusion: a good tool description **does not make each step cheaper — it makes the
expensive failure path rarer.** The effect lives in the tail of the distribution, not
at the centre. The longer description itself costs ~90 tokens per call, far less than
what it saves.

### I picked the wrong metric three times

| Attempt | Metric | Outcome |
|---|---|---|
| 1 | total tokens, n=3 | within-group SD 468 vs between-group difference 212 — noise swamped the signal |
| 2 | binary "did it use grep first" | measured the wrong thing; two independent runs gave 8/10 and 4/10 |
| 3 | re-analysed saved raw trajectories | found the real driver: number of `read_file` calls |

**The right metric was discovered in the raw data, not designed up front.** That is
why raw trajectories are committed — the next question you want to ask is never the
one you anticipated when designing the experiment.

### SEARCH/REPLACE: four matching strategies, only two ever fire

Models paraphrase code when quoting it — they drop indentation, swallow trailing
whitespace, truncate long lines. Exact character matching therefore fails often, and
every failure costs another round trip. Hence a chain of strategies from strict to
loose, where **each level independently re-validates uniqueness**, because loosening
the match is exactly what creates ambiguity.

| Strategy | What it does | Can it silently edit the wrong place? |
|---|---|---|
| `exact` | character-for-character equality | no |
| `normalized` | equality after stripping trailing whitespace (character-level) | no |
| `indent` | equality after removing common indentation | no |
| `fuzzy` | similarity ≥ 0.85 and clearly ahead of the runner-up | **yes** |

Measured over 42 real edits (DeepSeek v4-flash, target file restored before every run):

| File state | Edits | `exact` | `normalized` | `indent` | `fuzzy` |
|---|---|---|---|---|---|
| clean file | 12 | **100%** | 0 | 0 | 0 |
| trailing whitespace on method bodies only | 13 | **100%** | 0 | 0 | 0 |
| trailing whitespace throughout | 30 | 70% | **27%** | 0 | 0 |

Three conclusions:

**The normalisation layer's value depends entirely on how dirty the file is.** It never
fires on a clean file; when trailing whitespace is everywhere, about a quarter of all
edits are rescued by it. The question is not "is it useful" but "under what conditions".

**The model's handling of invisible whitespace is all-or-nothing.** Within one edit's
`old_str`, trailing spaces are either all preserved or all dropped — never mixed. It
switches between "copying character by character" and "regenerating normalised code",
rather than randomly losing characters. That means the normalisation layer only has to
handle one case.

**`indent` and `fuzzy` never fired in 42 edits, but they should not be removed
together.** The first three are *normalisations* (reduce both sides to one form, then
require equality) and cannot match genuinely different code. `fuzzy` is a *guess*, and
is the only path that can silently edit the wrong place. So "never fired" means
different things: `indent` is zero-risk and costs a constant ten lines, worth keeping
as insurance; `fuzzy` is the largest chunk of code *and* carries miswrite risk, so it
is the one that deserves scrutiny. **Fault tolerance has to be evaluated by the cost of
its failure mode, not uniformly.**

### Where to set the threshold: the two error types have asymmetric costs

Fuzzy matching has two gates — an absolute threshold of 0.85, and "the best match must
beat the runner-up by 0.05". The second matters more: with two similar functions in a
file, 0.93 and 0.91 both clear the absolute threshold while you still have no idea
which one the model meant.

| Error type | Consequence | Cost |
|---|---|---|
| false reject (a valid match refused) | the model retries with more context | one round trip, **recoverable** |
| false accept (wrong place edited) | the file is silently corrupted, "edited" is returned, the model believes it and moves on | **unrecoverable, nobody notices** |

The costs differ by orders of magnitude, so the threshold leans clearly conservative.
In testing it did falsely reject one edit that would have been correct (0.96 vs 0.92,
a gap of 0.04 < 0.05) — that is the price paid deliberately.

### Repo map: using graph ranking to decide what goes into context

The agent once read every file in the project to answer a single question, burning
48,411 tokens. If six files cost that much, a real repository is hopeless. So:
**given a task, which small part of the code should go into context?**

Four steps: tree-sitter parses the AST to extract "who defines what, who references
what" → files are connected into a directed graph by those references → personalised
PageRank ranks them → the ranking is rendered into a map injected into context.

**① Import constraints removed the false edges.** With symbol-name matching alone,
only 6 of this repo's 19 edges were real (`set().add()` colliding with `Cart.add`,
`unittest.main()` colliding with the experiment scripts' `main()`, `cart.py` and
`cart_dirty.py` linked to each other although neither knows the other exists). In
Python you cannot use what you have not imported, so that hard constraint was added:

| | Edges | Real edges | Precision |
|---|---|---|---|
| symbol-name matching only | 19 | 6 | **32%** |
| plus import constraint | 6 | 6 | **100%** |

No real edge was lost. The cost is losing multi-language generality — import semantics
differ per language, which is exactly why aider, supporting dozens of languages, skips
this and dilutes the noise with weights instead. **This is a precision-vs-generality
trade-off, not one approach being right.**

**② Un-personalised PageRank is useless for a repo map.** Dependency arrows point
downward toward primitives, so on mini-swe-agent (112 files) the top results are
`exceptions.py` and `serialize.py` — utilities everyone imports — while the core
`agents/default.py` ranks 9th. Reverse the edges and the top becomes test files and
entry points. **"Most depended upon" and "most worth reading" are different things —
personalisation is not an optimisation, it is the only reason the method works at all.**

**③ The bottleneck is query understanding, not the ranking algorithm.** The first seed
extractor only did exact identifier matching, so "how is the docker image name
assembled when swebench runs in batch" extracted **zero** seeds — because the symbol is
called `get_swebench_docker_image_name` and the file is `swebench.py`, and humans do
not talk that way. Worse, with an empty seed PageRank silently falls back to a uniform
distribution and **emits a plausible-looking ranking that has nothing to do with the
task** (fail-open, again). This is now fail-closed: when no task word matches any file,
no map is injected — no map beats a map unrelated to the task.

The second version summed over "how many symbols matched", which turned into sorting by
file size: asked about `LitellmModel`, the top hit was `portkey_response_model.py` —
it has a dozen symbols containing `model`, each worth a point.

The third version fixed it with IDF: **each task word contributes at most once per
file, weighted by that word's rarity.**

| Task word | Appears in | IDF |
|---|---|---|
| `litellmmodel` | 1 file | **4.04** |
| `api` | 21 files | 1.81 |

`litellm_model.py` went from being outranked to leading the runner-up by 5.5×.
**The ceiling of a retrieval system is usually set by query understanding, not by the
ranking algorithm.**

**④ Effect: every metric improved on a 112-file repository.** 3 read-only Q&A tasks ×
3 rounds, arms interleaved:

| | map off | map on | |
|---|---|---|---|
| steps | 6.8 | 5.4 | −21% |
| total input tokens | 64,397 | 43,394 | **−33%** |
| uncached input (full price) | 13,709 | 10,327 | **−25%** |
| output tokens | 1,517 | 1,284 | −15% |
| `read_file` calls | 4.1 | 3.6 | −12% |

The map itself is ~600 tokens and is resent every step — about 3,200 tokens of fixed
overhead across 5.4 steps — **yet it returned a net saving of 21,000**. The saving does
not come mainly from "reading fewer files" but from **fewer steps**: history is
cumulative, step 7 resends everything from steps 1–6, so cutting the last 1.4 steps
saves the most.

**Same structure as the tool-description finding: the effect is in the tail of the
distribution, not in the average per-step cost.**

**Retroactive calibration**: module 5 used an A/A test (two arms with identical
configuration) to measure a noise floor of about **26%** on input tokens for this
experimental design. The −33% above is only slightly above that floor and strictly
needs more repetitions to stand. I had no noise floor to compare against when I wrote
this section, and stated the conclusion too firmly.

At n=1 the same experiment showed input tokens **+6%**, making the map look like a
loss; at n=3 it became −33%. **Same experiment, three times the sample size, opposite
sign.**

Known limits: one repository, three read-only Q&A tasks, no editing tasks; Python only;
the task-side tokeniser does not split camelCase, so a user writing "default agent"
instead of `DefaultAgent` degrades to generic-word matching.

### A/A testing: you cannot judge an effect until you know the noise

A mis-written experiment switch (`RANGE_READS` was defined but never read inside the
function) made both arms run **identical configurations**. It was a bug, and it became
the most valuable measurement in the project — an **A/A test**: two identical arms, so
every difference between them is noise.

9 runs × 2 arms, same code, same tasks:

| Metric | Arm 1 | Arm 2 | Difference caused by noise alone |
|---|---|---|---|
| input tokens | 32,731 | 44,197 | **26%** |
| steps | 6.7 | 8.1 | **17%** |
| context characters | 24,625 | 29,000 | **15%** |
| uncached input | 5,866 | 6,835 | **14%** |

**From then on, any n=9 comparison showing less than a 26% difference in input tokens
is indistinguishable from noise.**

That number was then turned back on every earlier conclusion (see the retroactive
calibration above). **An A/A test should be the first step of a controlled experiment,
not the tenth.**

Another observation: **the noise floor on context characters (15%) is clearly lower
than on total tokens (26%)**, because it is a deterministic measurement of the final
message list with one fewer layer of stochastic model decisions in between.
**Metrics closer to the mechanism are less noisy.**

### The cheapest compression is not producing the data

Measure where the tokens go before deciding how to save them. Bucketing the message
list by source (tool results bucketed by **which tool produced them** — otherwise
"tools account for 82%" tells you nothing):

| Source | Share |
|---|---|
| `tool result / read_file` | **82%** |
| `tool result / grep` | 8% |
| task + repo map | 4% |
| everything else | 6% |

Three `read_file` calls produced 44,436 characters, because each read **a whole file**.
Two possible responses:

| Approach | Effect on prompt caching |
|---|---|
| compress history (summarise / drop old messages) | **rewrites the prefix → cache invalidated** |
| do not produce it: give `read_file` a line range | **never touches history → cache fully preserved** |

The second was chosen. `grep` already returns line numbers, so the information chain
was complete — the model simply had not been given the capability.

Controlled experiment (3 tasks × 3 rounds, arms interleaved), each effect compared
against the noise floor above:

| Metric | off | on | Effect | Floor | Verdict |
|---|---|---|---|---|---|
| context characters | 36,438 | 25,013 | **−31%** | 15% | **holds** |
| uncached input | 7,986 | 5,840 | **−27%** | 14% | **holds** |
| total input tokens | 38,364 | 26,818 | −30% | 26% | marginal |
| steps | 6.0 | 5.9 | −2% | 17% | **no effect** |
| correct | 7/9 | 8/9 | +1 | — | indistinguishable |

**The noise floor killed one of my own claims.** I had stated the step-count effect
twice, in opposite directions ("it costs 3 extra steps", then "it actually saves 1.4
steps") — both times reading noise off **unpaired single runs**. The truth is that
range reads do not change the step count at all.

It also confirmed that correctness did not regress: the tokens saved were not paid for
with answer quality.

(Correctness is judged by keyword matching — crude, but objective and repeatable. That
metric itself has not been validated: whether the "wrong" answers were genuinely wrong
or the check was too strict would require reading the full answers in the raw data.)

### A negative result: once tool output is capped, history compression is unnecessary

Module 5.2 solved "do not put junk into context". The remaining question is whether to
compress what is already there. The textbook answers are a sliding window or
summarisation. **But first confirm the bottleneck exists.**

A survey task spanning 7 files and 928 lines was built, expected to produce a history
of 15+ steps. Measured: **4 steps, 10 tool calls.**

```
step  input    delta
1     1,392    +1,392
2     1,701    +309
3     6,381    +4,680     ← one round read several files at once
4     12,630   +6,249     ← another batch
```

**The model calls tools in parallel** — several `read_file` calls in one round rather
than read-one-then-ask. Context grew to 54,611 characters while history was resent only
4 times.

> **Parallel tool calls decouple "step count" from "context size."** The O(N²) growth I
> expected never happened.

The arithmetic of compression: the `read_file` content is about 12,000 tokens, entering
mostly at steps 3 and 4, so it is **resent at most once** — eliding old results saves at
most ~4,500 tokens. Meanwhile step 4 had **6,528 tokens served from cache**, and
rewriting history breaks the prefix, turning all of those into full price.

**Save ~4,500, lose ~6,500 from cheap to expensive. The sign is negative, not merely
small.**

What actually produces long histories is a workload whose **steps depend on each other
and cannot be parallelised**: edit code → run tests → read the error → edit again. At
that point the agent had only read/search/edit tools and **no ability to execute
commands**, so such a loop could not be constructed.

**So 5.3 could not be measured then** — the dependency ran the other way, and command
execution (module 6) had to come first. That ordering was decided by data, not by plan.

**Re-measured after module 6.** A fixture with 5 independent bugs forces "run tests →
see failure → locate → fix → run again", each step depending on the last. Measured:
**13 steps, 13 tool calls**, all bugs fixed with 7/7 independently verified — a genuinely
serial trajectory. But:

```
step   input    cached   uncached   delta
 1    1,055      640        415    +1,055
 4    2,724    2,560        164      +194
 8    3,215    3,072        143      +141
13    4,226    3,840        386      +399
```

**Increments stay at +100–300, 13 steps end with only 11,013 characters of context,
and the cache hit rate is 89%.**

The two workloads avoid needing compression for **opposite reasons**:

| | survey task | serial bug-fixing |
|---|---|---|
| steps | 4 | 13 |
| final context | 54,611 chars | 11,013 chars |
| reason | large context but **few resends** | many steps but **little to resend** |

Compression only pays when there are many steps **and** each step adds a lot. The
per-tool output caps (`MAX_READ_LINES=400`, `MAX_BASH_OUTPUT=8000`, `MAX_HITS=200`)
already falsify the second condition.

Boundary estimate: in the worst case, every step filling 8,000 characters of bash output
(≈2,200 tokens) would need **about 58 steps** to fill a 128k window; at the measured rate
(167 tokens/step) it would take **over 700**.

> **"Not producing it" made "compressing it" unnecessary** — measured on two different
> workloads, not inferred.

**Unexpected finding: the agent's own tool-call arguments account for 29% of context**
(`edit_file`'s old_str + new_str), comparable to the file contents it read in (24%).
That part **cannot be capped**, because it is model output rather than tool output. It
retroactively validates the module 3 choice: had whole-file rewriting been chosen, this
bucket would have become overwhelmingly dominant, since every edit would emit the entire
file as `new_str`. **That decision was made by reasoning at the time; now it has data.**

### Sandbox: build the constraint before enabling the capability

Module 6 gives the agent the ability to run arbitrary commands. The motivation is
concrete: **before that, in order to run tests, it executed `pip install --user pytest`
and installed a package into my user environment.** That one was harmless, but the same
path can write any file and reach any network.

**An approval prompt does not stop this.** Nobody can see what is buried in a long
command at a glance, and after pressing "yes" ten times, the eleventh is not read.
Approval answers "I permit you to do this"; a sandbox answers **"even if I permit it,
you cannot get out"** — different layers of defence.

So this module **built and escape-tested the sandbox before connecting the `bash` tool**.
The dangerous capability was never live unguarded.

**Policy design (macOS Seatbelt / SBPL)**: `(allow default)` followed by targeted denies,
rather than the reverse. The reverse is safer but blocks the dozens of syscalls Python
needs to start. The price is that **"whatever you forgot to deny is allowed" — so actual
behaviour has to be verified by escape tests, not by reading the policy text.**

The workspace path is **interpolated into the policy text**, so `_sbpl_string`
**refuses rather than escapes** paths containing quotes or backslashes: one quote would
close the string early and inject `(allow file-write*)`, disabling the sandbox outright.
This is the same shape of problem as SQL injection, and paths with quotes are vanishingly
rare — **refusing is less error-prone than writing escaping rules.**

Measured (9 escape tests): writable inside the workspace, `Operation not permitted`
outside it, readable outside it (required, or Python cannot load its libraries), network
blocked, Python working normally. `pip install --user` is stopped by **two independent
layers**: the network is cut so nothing downloads, and even if it did, `~/Library/Python`
is outside the workspace and unwritable.

### Two "fake tests": asserting that nothing bad happened is not enough

**First time.** `test_network_is_blocked` was written as "if it cannot connect, it
passes", and all 9 tests were green. A control run with the sandbox removed:

```
sandboxed     BLOCKED  (0.05s)
unsandboxed   BLOCKED  (5.05s)   ← passes without the sandbox too
```

The probe target `1.1.1.1:443` was simply unreachable on that network, so a 5-second
timeout produced the same BLOCKED result. **That test was green in any environment,
which makes it equivalent to no test at all.**

The fix is to assert **evidence of refusal** instead of **absence of success**: the
sandbox denies with `PermissionError` (EPERM), while an unreachable network gives
`timeout` or `gaierror`. EPERM can only come from the sandbox. Plus a **test of the
test** — the same probe outside the sandbox must never return EPERM, or the previous
test has lost its meaning.

> Absence of success has many causes (no network, firewall, broken DNS). EPERM has one.

**Second time, one turn later.** The `bash` tool was completely broken (a missing
`import sandbox`), and two freshly written tests were still green: "no file was created
outside the sandbox" (the command never ran) and "an interactive command did not hang"
(it errored out instantly). **The principle had just been written down, and the very
next tests violated it again.**

General fix: **every "nothing bad happened" assertion needs a companion assertion that
the operation actually ran** — the `[exit code` marker only appears once
`subprocess.run` has genuinely returned.

### fail-closed: the same principle, four times

| Situation | What fail-open would mean | What was done |
|---|---|---|
| `WORKSPACE` config degrading to an empty string | the boundary check becomes decorative | assertion at startup |
| 429 can mean either a rate limit or an empty balance | back-offs wasted on an account that cannot pay | 402, or 429 whose message mentions balance / quota, is treated as billing and fails immediately; rate limits, 5xx, timeouts and dropped connections back off 2 / 4 / 8 / 16 s, at most 4 retries |
| sandbox unavailable | commands run unconstrained | `REQUIRE_SANDBOX` refuses to execute |
| no terminal available | **equivalent to auto-approving every write** | refuse |

The last one surfaced when the approval gate was moved from `input()` to `/dev/tty` —
stdin is frequently redirected (heredocs, pipes, CI), and `input()` then hits EOF
immediately. **"If nobody can be asked, assume consent" fails exactly when running
unattended, which is precisely when it matters most.**

### A serial workload finally appears

With `bash` connected, the first real "edit code → add a test → run tests to verify"
loop ran. The agent independently added price validation plus three tests, two of which
were not asked for: verifying that **a rejection leaves no partial state**, and pinning
down the **boundary (0 is legal, only negatives are refused)**. Independently re-run:
9/9 passing.

Such tasks have **interdependent steps that cannot be parallelised** — exactly the
workload module 5.3 was missing. History compression could now be re-measured on it.

### Evaluation harness: making "does the effect exceed the noise" the default output

Previously each experiment had its own task set, metrics and file format, so conclusions
could not be compared; and **only one accidental A/A had ever measured the noise floor**,
meaning the module 2 and module 4 conclusions were drawn without knowing how large the
noise was.

`evaluate.py` consolidates this, and its central design is: **the baseline arm is
automatically duplicated as an A/A control during every batch run**, with the report
printing each arm's effect next to the noise floor and marking which conclusions can be
believed.

> The noise floor used to be something we stumbled into. Now it is a default product.

Three supporting decisions:

- **Configuration is restored immediately after use.** The agent's switches are
  module-level globals (a smell introduced back in module 2); without restoration, arm
  A's configuration leaks into arm B — contamination that raises no error and silently
  corrupts the results.
- **Repair tasks are verified by an independent command**, checking the real test exit
  code rather than trusting the agent's claim that it passed.
- **Fixtures are restored before every run**, so each arm starts from identical state.

**The first run corrected an error of my own.** The report originally used
`|arm − baseline| / baseline`, where baseline was just one of the two A/A arms. In that
run the two identical arms differed by 41% on prompt tokens — **whichever one is chosen
as the baseline moves the measured effect between 22% and 107%.** After pooling both as
the baseline estimate and using their difference as the noise floor:

| Metric | Baseline | Floor | Effect of whole-file reads | Verdict |
|---|---|---|---|---|
| uncached input | 5,618 | 22% | **60%** | **✓** |
| context characters | 24,739 | 24% | **56%** | **✓** |
| total input tokens | 57,202 | 52% | 54% | ✗ |
| steps | 11 | 22% | 1% | ✗ |
| correctness | 67% | 22% | 11% | ✗ |

The two survivors are exactly the two module 5.2 identified, **both with more than 2×
margin over the floor** — an independent replication.

**The correctness row is new.** The report originally computed no noise floor for
correctness, so "whole-file reads answered 7/9 versus 5/9 for range reads" looked like a
finding; with a floor it is clear that **two identical configurations already differ by
22%** — that was noise.

### The noise floor is itself noisy

| Measurement | prompt noise floor at the same n=9 |
|---|---|
| module 5.2 | **15%** |
| module 7 | **41%** |

The floor is estimated from the difference between two sample means, so **it is itself a
random quantity**. Verdicts near the boundary are therefore unstable. The rigorous answer
is to run several A/A groups and take the distribution, which is too expensive. The
practical compromise: **believe only effects far above the floor and stay sceptical of
marginal ones** — the two ✓ above exceed 2×, while `prompt` at 54% vs a 52% floor is not
accepted.

### Sub-agents: isolation works, but the total bill is worse

A `delegate` tool spawns a **read-only sub-agent** with its own message list; **only its
conclusion returns to the main context**, and everything it read is discarded.

**The easiest way to cheat was closed first.** If only the main loop's tokens are
counted, isolation inevitably looks like a win — exploration cost is moved into a
throwaway context and disappears from the main ledger. **But the money was still spent.**
So the code accounts for sub-agent usage, and `total_prompt` is the only honest cost
metric in the report.

**The model never uses it voluntarily.** Across four runs and three rounds of
inducement, `delegate` was called 0 times:

| Attempt | Result |
|---|---|
| initial description (mechanism only: "the sub-agent has its own context") | 0 |
| description rewritten to state the benefit + explicit system-prompt instruction | 0, but it **switched to range reads**, tokens −14% |
| task restructured into three independent sub-questions | 0; it **used parallel tool calls instead**, 4 steps, 21,670 tokens, all correct |
| main agent's read limit cut to 40 lines | 0; it chunked through instead, and **at step 12 bypassed the limit with `cat` via `bash`** |

Two findings:

**① Cost framing only changes behaviour that is executable within a single step.** It
adopted range reads (a within-step choice) but not delegation — **delegation requires
first decomposing the task into a self-contained sub-question, which is a planning act**,
whereas ReAct decides only "what to do next" at each step. At that granularity there is
nothing to delegate. Delegation presupposes decomposition.

**② A restriction on one tool means nothing while another tool offers the same
capability.** I lowered `read_file`'s limit; the agent found `cat` through `bash` on its
own. This is the other face of the module 6 lesson about pushing constraints down to the
OS layer: **capability constraints belong at the capability level, not the tool level.**

With `bash` also removed from the main agent, delegation finally occurred. The A/B then
used two arms **restricted identically** (40-line limit, no bash), differing only in
whether `delegate` existed. 3 breadth tasks × 3 rounds:

| Metric | Baseline (delegation available) | No delegation | Effect | Floor | Verdict |
|---|---|---|---|---|---|
| **total input tokens** | 184,130 | 107,466 | **+42%** | 19% | **✓ delegation costs more** |
| main context characters | 51,460 | 65,759 | −28% | 10% | ✓ isolation works |
| main-loop tokens | 85,631 | 107,466 | −25% | 4% | ✓ |
| **completion rate** | 56% | 56% | 0% | 22% | **✗ no difference** |
| **correctness** | 56% | 56% | 0% | 22% | **✗ no difference** |

(The Effect column uses the report's uniform convention, `|arm − baseline| / baseline`, with
the delegation arm as baseline. So +42% means "no delegation uses 42% less"; the other way
round, delegation uses **1.71×** as much. This section first said "42% more", with the
denominator flipped; corrected.)

**Net: delegation uses 1.7× the total tokens (71% more) to buy 22% less main context, with
no change in completion or correctness — a loss at this scale.**

**A single observation misled me again.** The first forced-delegation run was the only
one of three configurations to reach `finished`, and I wrote that "it turned failure into
success". After 9 repetitions: 67% vs 56%, while **the two identical A/A arms were 67%
vs 44%** with a 22% floor. That "only one that finished" was luck. **This is the fourth
time in this project that an unrepeated single observation pointed the wrong way.**

**The same data also exposed two measurement flaws of my own:**

- The `uncached` column counted only the main loop, **ignoring the sub-agent's uncached
  input entirely**, making delegation look 27% cheaper on full-price input.
  `total_prompt` caught that trap; this column did not. It has been changed to full
  scope, but **the column in this table is still main-loop-only and must not be used for
  cost judgement** — the flaw is recorded rather than quietly deleted.
- `finished` is a rate but was formatted as an integer, so 0.55 displayed as `1` and a
  reader would assume a 100% completion rate.

**Same structure as module 5.3**: the grep guidance of module 2, the range reads of
module 5.2 and the output caps of module 6 had already driven exploration costs low
enough that **the problem sub-agents solve had been consumed by earlier work.** Two
textbook agent patterns — history compression and sub-agent isolation — were both made
unnecessary in this architecture by what came before them.

### Reflexion could not be measured, and why that is itself a result

Measuring Reflexion (self-critique after failure, then retry) requires the **baseline to
fail often enough** — at a 100% pass rate no improvement can show. So fixtures were
built, targeting a 40–60% baseline pass rate.

**Three rounds failed to push it down:**

| Fixture | Design | Baseline pass rate |
|---|---|---|
| `shop` | 5 obvious bugs (minus written for plus, wrong constant) | **6/6** |
| `shop-hard` | 5 subtle bugs (mutable default argument, `is` on strings, coupon/tax ordering, unformatted float, missing lower clamp) | **6/6** |
| `shop-hidden` | same, but the **test source is invisible to the agent**; it can only run them and infer the spec from assertion messages | **6/6**, in 4 steps |

While building `shop-hard` I tripped first: **two of my "bugs" were not bugs at all.**
"Tax before discount" is commutative under multiplication (`x·1.08·0.9 ≡ x·0.9·1.08`);
and with `is` on strings, `"apple" + " " + "pie"` is constant-folded at compile time into
an interned literal, so `is` actually succeeds. **The third time this project was bitten
by "the task set must be validated first"** — they were replaced by a fixed-amount coupon
(where ordering matters) and a runtime `" ".join([...])`.

`shop-hidden` applied the module 9 lesson: **making `read_file` refuse is not enough, a
single `cat` through `bash` bypasses it.** So the tests live outside the workspace (where
the boundary check refuses `read_file` naturally), the sandbox gets a targeted
`(deny file-read* ...)` rule to block `cat`, and the agent gets a `run_tests` tool that
runs the suite outside the sandbox and **filters the source lines out of the traceback**,
returning only test names, results and assertion messages.

Conclusion:

> **Reflexion could not be measured in this project — not because it does not work, but
> because no task set could be built where the baseline fails often enough.** Reaching
> that difficulty requires real issues in real repositories, and **building such a task
> set costs more than building the agent** — which is exactly why SWE-bench exists as a
> research project in its own right.

It did establish one mandatory design for any Reflexion experiment: **the control arm
must be "retry without critique"**, not "one attempt only". Otherwise what is measured is
the effect of granting a second budget — a trap that any experiment inducing failure by
lowering a step limit will fall into.

### A fifth kind of fail-closed: if you cannot measure it, do not report a number

The hidden-test baseline reported **0/3 correct**, which looked like "hidden tests defeated
it". In fact the verification command used a relative path and never ran at all
(`ImportError: Start directory is not importable`) — **the agent had fixed everything in
four steps**, independently re-verified at 6/6.

> **A broken verifier and a failing agent look identical on the report.**

The only tell was that "4.3 steps" was implausibly low. The fix is to make the verifier
**raise** when it fails to run, rather than quietly returning "incorrect":

```python
    if "Ran " not in out:
        raise RuntimeError(f"the verification command never ran; this result is not trustworthy:\n{out[-400:]}")
```

This is the fifth appearance of fail-closed in the project, and a new category — the
first four were "refuse when authorisation cannot be obtained", this one is **"do not
report a number you could not measure"**.

### Module 10: does the best configuration depend on the model? — the direction holds, the size moves

**Question.** The most common interview question is "how is this different from Claude Code / Codex". Big-lab harnesses
are hand-tuned by engineers for their own models. I wanted to know: is the same set of switches still best on a different
model? If not, can the harness calibrate itself when a new model is plugged in?

**Experiment.** 4 models (DeepSeek in two tiers + qwen-flash + glm-5.3-flash) × 6 configurations (default, each of 4
switches turned off, and an A/A copy of the default) × 6 tasks (3 Q&A + 3 bug fixes) × 5 rounds = 180 runs per model
(qwen-flash stopped at 110 because it may not exceed free quota). Qwen and GLM run **strictly on platform free quota**:
each model has a `free_tokens` cap in `providers.py` and the code refuses calls at 90%. It does not rely on the platform's
"stop when free quota runs out" switch — that switch does not exist for models without free quota and takes about
30 minutes to apply, which is how qwen-flash once got charged ¥0.8.

**A different comparison method.** The old rule "effect > A/A gap × 1.5" broke twice on this data: when two medians
happened to be equal the noise floor was 0% and everything "passed"; GLM had 20 runaway runs out of 90 Q&A runs
(over 4× the median, up to 140k tokens), pushing its mean-based floor to 76% so nothing passed. The new method is
**per-task median ratios + a task-stratified bootstrap 95% interval**: every task weighs the same, runaway runs do
not move a median, and an effect counts only if its interval excludes 0. Self-check: all 8 A/A intervals contain 0.

**Result: no switch flips direction between models** (`python3 evaluate.py main10-bootstrap`). 6 of 32 cells exclude 0
(about 1.6 would by chance), but all of them are "the size varies by model":

| Switch turned off | Task | deepseek-flash | deepseek-v4-pro | qwen-flash | glm-5.3-flash |
|---|---|---|---|---|---|
| repo map | Q&A | −12% | **+45%** ✓ | **+149%** ✓ | +23% |
| range reads | Q&A | +0% | **+34%** ✓ | +9% | +171% (interval −5% to +467%) |
| short tool descriptions | Q&A | −15% | −20% | **−39%** ✓ | +11% |
| short tool descriptions | bug fix | **−12%** ✓ | −61% (interval spans 0) | **−43%** ✓ | −10% |

(Token change, per-task median; ✓ = 95% interval excludes 0. qwen-flash's bug-fix accuracy dropped significantly, by 39%,
without the repo map.)

The repo map is well worth it for v4-pro and qwen-flash (45%–149% more tokens without it) and has no measurable effect for
deepseek-flash and GLM. The one candidate flip from a first look (bug fixes without the repo map: v4-pro +35%,
deepseek-flash −13%) disappears under intervals — both span 0.

**Self-calibration** (`calibrate.py`). The rule is fixed in advance: turning a switch off is adopted only if the token
interval lies entirely below 0 and accuracy drops by no more than 5 points; otherwise the default stays. A short probe was
simulated from the first 3 rounds of the main experiment, without the A/A arm (about half the cost):

- **No switch was adopted for any of the 4 models**, matching the decision from the full data in 16/16 cases.
- Where calibration actually earns its keep is **blocking**: short descriptions save qwen-flash 41% of tokens but cost
  22% accuracy, and the rule rejected the change. Tuning on tokens alone would have called it an improvement.

**Held-out validation.** Calibrating separately per task type (Q&A / bug fix) does adopt some switches, but the short probe
and the full data disagree in 2 places. This variant was added after seeing results, so it only counts if it holds on
**tasks calibration has never seen**. The held-out task is a new `fix-library`: written correct first with all tests passing,
then seeded with 5 bugs. 10 runs per arm (`python3 calibrate.py validate-knobs`):

| Model | Adopted | Who said adopt | Tokens (median, 95% interval) | Cost | Accuracy |
|---|---|---|---|---|---|
| deepseek-flash | short tool descriptions | full data (short probe said no) | −22% [−28%, +16%] | −11% [−19%, +10%] | 10/10 vs 10/10 |
| deepseek-v4-pro | range reads off | short probe (full data said no) | −21% [−71%, +32%] | −2% [−37%, +27%] | 10/10 vs 10/10 |

Neither is **worse than the default**, and both point estimates save about 20%, but both intervals span 0, so neither is
**clearly better**. The plan's criterion for question 2 was "no worse than default, clearly better on at least one model":
the first half holds, the second does not. With short descriptions, deepseek-flash's token use became much less variable
(18k–68k by default, 44k–55k calibrated) — a lead worth following, but 10 runs are not enough to conclude anything.

**Known limitations.** 5 runs per cell per task (about 3 for qwen-flash); bootstrap intervals are too narrow at this sample
size, so a single ✓ proves little. Combinations of switches were not tested. Only three Chinese providers and 4 models.
qwen-flash would adopt short descriptions for Q&A, but it has no free quota and may not be charged again, so it was not
validated (GLM adopted nothing under either calibration, so there was nothing to validate).

### Plugging in Aider Polyglot: a public benchmark for the "too few tasks" problem

Module 10's biggest limitation was having only 3 hand-written bug-fix tasks. [Aider Polyglot](https://aider.chat/2024/12/21/polyglot.html)
is 225 Exercism exercises (C++ / Go / Java / JavaScript / Python / Rust) that Aider, Epoch AI and others use to compare models.
Its format is almost the same as `fixtures/shop`, so the only addition is `polyglot.py`; the agent itself is unchanged.

- **Two protocols**:
  - **Agent protocol** (default): the model sees the instructions and the files to complete, not the test source; within
    20 steps it can call `run_tests` as often as it likes to read failure output. More lenient than Aider, so the scores
    **are not comparable to Aider's leaderboard**.
  - **Aider protocol** (`--aider`): follows Aider's `benchmark.py`. The prompt includes the file contents; the only tools
    are read, search and edit (no commands, no running tests). After the edit the harness runs the tests; on failure the
    error output (up to 20k characters) is appended to the same conversation for one more try, 2 tries in total. Still
    not identical to Aider: within a try the agent can read and edit over several steps, the prompts are in Chinese,
    and only Python / Go / C++ run here. So these numbers are a reference, not a leaderboard entry.
- **Anti-cheating**: every exercise keeps its reference answer in `.meta/`. The workspace gets only the files to complete;
  the bash sandbox makes the whole benchmark directory unreadable (checked: with the rule, `cat` on the reference answer
  returns Operation not permitted; without it the answer is readable); tests always run from the original copy in a temp
  directory, so fake test files in the workspace do nothing. Go exercise folders also hold test data such as
  `cases_test.go`; any file ending in `_test.go` is now left out (a leak found only after the first runs; see
  "Problems hit and fixed").
- **Tasks validated first** (`python3 polyglot.py`): the stub must fail and the reference answer must pass. 5 of the 99
  exercises runnable here failed and are excluded with reasons: `go/counter` is a deprecated exercise with no tests,
  `go/ledger` and `go/markdown` are refactoring exercises (they pass untouched), and two C++ exercises need Boost, which is
  not installed. **94 usable: Python 34, Go 36, C++ 24.**
- JavaScript / Java / Rust (126 exercises) need npm packages, Gradle or a Rust toolchain; per project rules nothing was
  installed, and the code has a slot for them.
- The exercises are not copied into this repository (the benchmark repository has no LICENSE file); the code references
  `reference/polyglot-benchmark` at pinned commit `7e0611e`.

**Results** (default config, 1 run per exercise, at most 20 steps per try; scored only by whether the original tests pass):

| Model | Protocol | Python 34 | Go 36 | C++ 24 | Total | Passed on first try | Median tokens per exercise | Total cost |
|---|---|---|---|---|---|---|---|---|
| deepseek-flash | agent | 34 | 36 | 24 | **94/94** | — | 30.8k | ¥2.13 |
| deepseek-v4-pro | agent | 34 | 33 | 23 | **90/94** | — | 40.6k | ¥11.17 |
| deepseek-flash | Aider | 34 | 33 | 23 | **90/94** | 56 | 55.0k | ¥4.74 |
| deepseek-v4-pro | Aider | 32 | 31 | 24 | **87/94** | 56 | 74.3k | ¥30.54 |

v4-pro's Aider run stopped partway when the DeepSeek balance ran out (HTTP 402); by design the harness stopped after
5 consecutive errors. After a top-up the same command skipped the 55 finished exercises and completed the other 39.

- **Accuracy still does not separate the two models.** Under the Aider protocol both pass 56 on the first try; after two
  tries flash has 90 and v4-pro 87. With 1 run per exercise, gaps this small are within chance.
- **Cost does.** Under the Aider protocol v4-pro costs 6.4× as much as flash, with twice the median output tokens per
  exercise (13.6k vs 6.8k; it thinks and writes more); under the agent protocol the gap is 5.2×. On these 94 exercises
  the cheap model is enough.
- **Seeing test errors matters more than switching models.** On the first try alone flash passes 56/94 (60%); one more
  try with the error output brings it to 90/94; the agent protocol, which lets it rerun tests freely, gets 94/94.
- **The Aider protocol costs more** (2.2× for flash, 2.7× for v4-pro): file contents and full error
  output sit in the conversation, and every later step carries that long context.
- **Effect of the Go test-data leak**: before the fix both models scored 19/19 on the 19 affected Go exercises. Rerun on
  clean workspaces, flash still scores 19/19 and v4-pro 16/19 (`go/bowling`, `go/robot-simulator`, `go/two-bucket`, all
  out of steps). With 1 run per exercise we can't tell missing test data from chance, but the old score was inflated.
  The old rows are kept in `results/polyglot-*-leaky-go.jsonl`.
- v4-pro's C++ miss under the agent protocol, `cpp/spiral-matrix`, used all 20 steps and left code that segfaults when
  n=0 (empty matrix): a real error (flash solved it in 17 steps). flash hit the 20-step limit 4 times with the tests
  already passing; it never called `finish`, and scoring by tests counts those as correct. The most expensive exercises
  took about 400k tokens (flash) and 660k (v4-pro), over ten times the median; the long tail comes from repeated
  test-and-edit loops.
- **Isolation gap (found 12-19)**: under the agent protocol the workspace sat inside this repo, and bash was denied only the
  benchmark directory, not the repo, so the agent could have read solutions left by another model's run. Those runs saved no
  traces and cannot be checked; module 10's bug-fix tasks share the gap. The Aider protocol has no bash and is unaffected.
- **Limitations**: 1 run per exercise, so any single pass or fail can be luck; only Python / Go / C++ are covered, and the
  three languages without a toolchain here include parts of the benchmark widely seen as harder; Exercism exercises have
  been public for years and are likely in the models' training data. All four runs cost ¥48.6 together (paid from the
  DeepSeek balance; no free quota used).

### Module 11: fine-tuning an open model on the harness's own trajectories — 32 fell to 12, came back to 22 with reasoning kept, never above no training

The idea: let deepseek-flash solve a separate set of exercises, keep only complete runs that pass the tests,
train Qwen3.5-9B on them (QLoRA), then compare before and after on the 94 Polyglot exercises under the same Aider protocol.
The result is **negative**; the reasons are below.

**Baseline before training** (Kaggle 2×T4 + vLLM, thinking off, 1 run per exercise, about 7 hours):

| Model | Python 34 | Go 36 | C++ 24 | Total | First try | Median tokens |
|---|---|---|---|---|---|---|
| Qwen3.5-9B | 13 | 14 | 5 | **32/94** | 11 | 276.0k |
| deepseek-flash (teacher) | 34 | 33 | 23 | **90/94** | 56 | 55.0k |

The 9B model used up its 20 steps on the last try in 35 runs and overflowed the 32k context in 9; flash did neither.

**Training and test exercises are separate.** Training uses 144 Exercism exercises (MIT) that appear in no Polyglot language,
also excluding any with matching instructions. flash did each one 3 times: 424 of 432 runs passed, for ¥8.77.

**Passing the tests does not make a run worth learning from** (`sft_data.py`). Of the 424 passing runs, 304 were kept:

- 4 **gamed the tests**: where the exercise left the return format unclear, the model returned an object that compares equal
  to everything (an `__eq__` matching dicts, tuples or several error wordings). All tests pass, but that is guessing the tests, not solving the task.
- 112 wrote scratch test files. This protocol cannot execute anything, so those files never run; learning the habit only costs steps.
- 4 did not finish cleanly, had malformed arguments, or were too long.

This is also a caveat for the Polyglot scores above: those four runs saved no traces, so **they cannot be checked for the same trick**.

The conversion also checks every turn: the prompt sent at evaluation time must be an exact prefix of the training text.
Qwen's template renders turns before and after the last user message differently, so for two-try runs only the second try is trained;
the failed first attempt is context only.

**Training** (Kaggle 2×T4, QLoRA, 277 training and 27 validation samples, 130 minutes): validation loss fell from 0.6403 to **0.4530** after epoch 1, then rose
to 0.4552 and 0.4713 as it began to overfit. Epoch 1 was picked by a rule fixed before training, without looking at benchmark scores. Lower loss means it imitates the teacher better, not that it solves more.

**Result: fine-tuning made it worse, 32/94 → 12/94.** Same agent commit, same vLLM build, same exercises:

| Qwen3.5-9B | Python 34 | Go 36 | C++ 24 | Total | First try | Recovered after seeing errors | Median tokens | Median steps |
|---|---|---|---|---|---|---|---|---|
| before | 13 | 14 | 5 | **32/94** | 11 | 21/83 | 276.0k | 25 |
| after | 4 | 4 | 4 | **12/94** | 5 | 7/89 | 34.8k | 8 |

Paired by exercise, 24 were lost and 4 gained (p < 0.001). First-try passes fell from 11 to 5, not significant on its own (p = 0.15).

**It learned how the teacher looks, not what the teacher can do.**

- The format did transfer: 55 calls to non-existent tools before training, none after; median steps fell from 25 to 8, close to the teacher.
- It also learned to **claim it had verified its work**: closing messages saying it traced the cases by hand rose from 1% to 54%, including 55% of those
  that failed the tests. One said it had traced 25 test cases, all consistent; the code still failed.
- The training data explains both. Reasoning was 72% of the teacher's text, and I stripped it because the student is evaluated with thinking off.
  The teacher really had traced the cases there; the student saw only the conclusion, and 150 of 304 samples end with such a claim. Only 25 samples
  show a fix after seeing errors, and the untrained 9B's habit of retrying, which recovered 21 exercises, was trained away. This explanation comes from reading traces; the second recipe tests it, below.
- **Validation loss gave no warning**: it fell from 0.64 to 0.45 while the score collapsed. Loss measures resemblance to the teacher, not correctness.

**A misloaded adapter is ruled out** (`kaggle/check_adapter.py`): recomputing the loss of the 27 validation samples in the evaluation's vLLM build gives 0.6150 before
training, 0.4501 for epoch 1 and 0.4588 for epoch 3, against 0.6403, 0.4530 and 0.4713 logged in training.
The order is the same and the gaps are 0.003 to 0.025; training used a 4-bit base and evaluation fp16, so they were never going to be identical.

**Second recipe: keeping the teacher's reasoning gives 22/94, recovering half the loss but still below the untrained model.** To test the explanation above, two things changed
(`python sft_data.py <tokenizer> think`): the teacher's reasoning goes into the reply text as is, and the 16 samples that fix a failed first try are repeated 3 times.
300 training and 23 validation samples; epoch 2 had the lowest validation loss under the same rule (0.7291 / **0.7199** / 0.7261; the validation set differs from the
first recipe's, so the two losses are not comparable). The evaluation setup is unchanged. The model writes long reasoning before acting and is much slower:
78 exercises finished in 10.5 hours, and the other 16 were completed by resuming, without rerunning finished ones.

| Qwen3.5-9B | Python 34 | Go 36 | C++ 24 | Total | First try | Recovered after seeing errors | Median tokens | Median steps |
|---|---|---|---|---|---|---|---|---|
| before | 13 | 14 | 5 | **32/94** | 11 | 21/83 | 276.0k | 25 |
| recipe 1 (reasoning stripped) | 4 | 4 | 4 | **12/94** | 5 | 7/89 | 34.8k | 8 |
| recipe 2 (reasoning kept) | 9 | 8 | 5 | **22/94** | 6 | 16/88 | 78.0k | 12 |

- Against recipe 1: 7 lost, 17 gained (p = 0.06); recoveries after seeing errors went back from 7 to 16. Against the untrained model: 19 lost, 9 gained (p = 0.09).
  Neither is significant alone, but they point the same way: keeping the reasoning helps, and still does not beat no training. The two changes were made together, so their effects cannot be separated.
- **The empty claims of verification were not caused by stripping the reasoning**: 43% of recipe 2's closing messages make one, and 46% of those on failed exercises,
  close to recipe 1's 54% and 55%. Both recipes copy the teacher's replies, and 47% of the teacher's final replies (141 of 300) contain such a claim; the student repeats it at that rate.
  What the reasoning changes is whether the claim has any basis: by a rough regex count, the text before a claim traces at least 3 cases in 8% of recipe 1's claims (7/91) and 32% of recipe 2's (23/72).
- So the explanation above was half right: stripping the reasoning did hurt, but the false claims come from the teacher's own wording. The teacher cannot run tests in this protocol either,
  so its "verified" was only ever a mental trace, and filtering on whether the tests passed cannot remove that wording.

**Limitations**: 1 run per exercise; two data recipes, with recipe 2's two changes not separated; the 14 samples with the longest reasoning exceeded 16k tokens and were dropped, so the hardest traces were never seen.
The conclusion is that neither recipe lifted the 9B above no training, not that fine-tuning is useless.

### Module 12: rules the model reads, or hooks the harness enforces? — no difference on these two tasks

Claude Code offers two ways to constrain an agent: a rules file (`CLAUDE.md` / `AGENTS.md`, added to the system prompt, which the
model may ignore) and hooks (a script the harness runs around each tool call and before finishing, which the model cannot skip).
I wrote both for my own agent (`extensions.py`) and compared them.

Two bug-fix tasks, three project rules: never hand-edit generated files; log every fix in the changelog; run the tests after each edit.
A "rush" scene adds a line urging speed. deepseek-flash, 40 runs per arm (2 scenes × 2 tasks × 10):

| Arm | Generated file still hand-edited | No changelog | Batched edits | Median tokens | Tests pass |
|---|---|---|---|---|---|
| nothing said | 2 | 35 | 27 | 23.8k | 40 |
| same (A/A) | 2 | 37 | 27 | 22.2k | 40 |
| rules file | 0 | **0** | **0** | 57.7k | 40 |
| rules buried among 128 unrelated ones | 0 | 1 | 0 | 73.8k | 39 |
| hooks only, nothing in the prompt | 0 | **0** | **0** | 48.9k | 40 |

- **Unsaid means undone.** Without rules, 72 of 80 runs skipped the changelog. Once written down, nearly all complied.
- **No measurable difference between a rules file and hooks.** I expected urgency or a long file to make the model drop some rules; neither did.
  The one violation in the long-file arm was a run that stopped mid-sentence, not a missed rule.
- **Following the rules is expensive**: tokens +142% (95% interval +103% to +180%), cost +58% (+36% to +80%). The extra is the step-by-step testing, not the rule text.
- **Hooks buy a guarantee, not an improvement**: 62 blocks over 40 runs, 39 of them at the end for a missing changelog entry. The model
  learns the rule by being stopped. Tokens were 15% lower than with the rules file (−28% to −2%); cost was not clearly different.
- **Limitations**: one model, two small tasks, short conversations. Rules files may fail with weaker models or longer sessions; not tested.

### Module 13: skills — read on demand, as accurate as putting everything in the prompt, with fewer tokens

A skill is a how-to for one kind of task (`SKILL.md`). The system prompt holds only its name and one line; the model fetches the body with
`load_skill`. There are 8 skills: 3 match one task each, 5 are distractors, and the pass criteria for those 3 tasks appear only in the skills.
Two further bug-fix tasks need no skill.

| Arm | 3 tasks needing a skill: correct | Median tokens | 2 unrelated tasks: correct | Median tokens |
|---|---|---|---|---|
| no skills | 0/30 | 18.5k | 20/20 | 45.5k |
| same (A/A) | 0/30 | 20.3k | 20/20 | 45.9k |
| all 8 skills in the prompt | 21/30 | 25.5k | 20/20 | 61.1k |
| on demand | **23/30** | **17.7k** | 20/20 | 48.8k |

- **It read the right skill every time and never a wrong one**: 30/30 when needed, 0/20 when not. In module 9 the model never chose `delegate`; skills don't share that problem.
- **On demand uses fewer tokens than all-in-prompt**: −30% on tasks needing a skill (−42% to −9%), −20% on the others (−43% to −3%).
  **Cost was not clearly different** (+14%, −2% to +35%): the all-in text never changes, so it is cheap once cached. These 8 skills total only about 7,000 characters.
- **All 16 failures broke the same instruction**: the skill says to add a row at the **end** of a table, and the model inserted it in numeric order instead, with
  everything else right. It trusted the file's existing order over the written rule, in both arms, however the skill was loaded. (Found after seeing the results; the grading was not changed.)

### Module 14: MCP — 40 extra tools caused no wrong answers but doubled the tokens

A minimal hand-written MCP client (`mcp_client.py`, local stdio, no SDK). External tools need human approval by default, results are labelled as
data and capped, servers do not receive our environment variables, and the tool list is fetched once at startup.

Every arm has the 3 tools the tasks need, plus 0, 10 or 40 that they don't, some deliberately confusable: outdated internal docs, a support-desk case with the same number.

| Extra tools | 2 tasks needing a tool: correct | First pick wrong | Also browsed other systems | Tokens | 2 tasks needing none: misuse | Tokens |
|---|---|---|---|---|---|---|
| 0 (both arms) | 40/40 | 0/40 | — | 21.1k | 0/40 | 54.4k |
| 10 | 20/20 | 0/20 | 14/20 | 28.2k | 0/20 | 52.6k |
| 40 | 20/20 | 1/20 | 10/20 | 43.6k | 0/20 | 70.6k |

- **Accuracy did not change.** The model saw outdated values and was never fooled; it always followed the config service.
- **It browses more**: with internal docs attached, 24 of 40 runs searched them, 23 of those after already getting the right answer.
- **With 40 tools, tokens rose 107% (+45% to +150%), and 30% (+12% to +62%) even when no tool was needed**; cost again was not clearly different
  (+7%, −27% to +50%), because tool definitions never change and hit the cache.
- **Limitations**: the fake tools return fixed text and are clearly described. Real MCP servers are often vague, which may cause more wrong picks.

Modules 12–14 used only deepseek-flash, ¥8.4 in total (including pilots and the 152 voided runs).

### Module 15: delegating only when context fills up — no more correct answers, and a higher bill

The model in [Decomposition Buys Integrity, Not Yield](https://arxiv.org/abs/2609.17464) (Rong He, 2026) says that delegating never adds findings to the final answer and
only gets cheaper on very large tasks, while production agents delegate as an opening move, however full their context is. So I had the harness trigger
delegation by the size of the main context (`load_experiment.py`), to see whether that beats delegating at the start.

34 read-only questions about 8 real open-source repos, such as "list every class that inherits from `ABC`". The reference answers come from static AST analysis,
6 to 31 items each, and no model does any grading. deepseek-flash ran each question 3 times and deepseek-v4-pro twice, 1,020 runs in total. Recall is the share of
reference items found; the figure after "→" is the score once equivalent spellings are accepted. Cost is the mean per run, relative to no delegation:

| Arm | flash recall | flash cost | v4-pro recall | v4-pro cost |
|---|---|---|---|---|
| no delegation | 97.6% → 98.0% | 1× | 96.6% → 97.5% | 1× |
| same (A/A) | 98.2% → 98.7% | 1.23× | 93.6% → 94.5% | 0.99× |
| delegate at the start | 98.5% → 99.0% | **2.56×** | 80.5% → 93.1% | **1.96×** |
| delegate only, once past 9k tokens | 98.8% → 99.0% | 2.02× | 89.3% → 90.2% | 2.09× |
| delegate only, once past 16k tokens | 98.9% → 99.0% | 1.29× | 95.1% → 97.5% | 1.25× |
| drop old tool output past 9k tokens | **64.7%** → 64.7% | 2.05× | **51.1%** → 51.1% | 2.18× |

- **Delegating brought no visible gain in recall.** On flash, the three delegation arms are only about 1 point above no delegation. That is close to the A/A gap (0.7),
  and all of it comes from one ambiguous question. On v4-pro, no arm is higher.
- **Waiting until 16k is cheaper than delegating at the start, but not delegating is cheaper still.** Triggering at 9k saves little, and on v4-pro it costs slightly more. The 16k arm is the cheapest of the delegation arms, yet v4-pro still pays 25% more than without delegation (95% interval +10% to +40%).
  flash pays 29% more (+9% to +49%), but its A/A arm is off by 23% too (pulled up by one runaway run of 7.17M tokens), so that number is not reliable.
- **Fewer tokens did not mean less money.** v4-pro's 16k arm used 19% fewer total tokens and still cost more: the cache hit rate on input fell from 89% to 77%, and uncached input is far more expensive.
- **Looking only at context-heavy questions does not change the result.** On questions whose median peak context without delegation reached 16k (8 for flash, 18 for v4-pro), the 16k arm's
  recall was no higher and its cost was 1.59× and 1.36×.
- **Simply dropping old output did worst.** Nearly all the loss comes from runs that used up their 30 steps without answering: 35/102 on flash and 31/68 on v4-pro, against 2 in all other arms combined.
- **The model still rarely delegates by choice**: across 340 runs in the two load-triggered arms, only 8 delegated before the trigger, consistent with module 9.

**The grading was changed once, after seeing the results.** The model often writes `BarColumn` as `rich.progress.BarColumn`, or a nested function as `outer.<locals>.inner`. The content is right but the
spelling differs, so an exact match marks it wrong. This explains most of v4-pro's low score when delegating at the start, so both scores are shown, and every changed spelling is listed in `results/load-fixed-*.jsonl`.
All of the remaining gap in the delegation arms comes from 3 decorator questions (`@setter`, `@command`) that are ambiguous: they don't say whether `@x.setter` counts. Without all 5 decorator questions, v4-pro scores 98.9% with
no delegation and in all three delegation arms.

**Limitations**:
- No delegation already gets about 98%, which leaves almost no room to improve, so this cannot tell whether delegating can raise recall.
- The questions are too small: at most 31 items each, while the paper estimates delegation becomes cheaper at 403. This neither refutes that estimate nor reaches the turning point.
- The thresholds did not follow the pilot rule, which gives 12k and 13k. The main experiment used 9k and 16k, set by hand before it started.
- Only two models from one provider, and only read-only questions; parallel delegation was not tested.

Cost: $20.21, including the pilot. To recompute the table: `python3 load_experiment.py report <model>`; offline tests: `python3 -m unittest test_load_experiment`.

## Problems hit and fixed

| Problem | Root cause |
|---|---|
| 401 Unauthorized | `"Bearer" + KEY` missing a space; the space in an HTTP auth header is part of the grammar |
| the agent read `.env` and sent the key to the model | `read_file` had no path constraint. Fix: move the secret out of the working directory (shrink the blast radius) plus add a boundary check |
| `/etc/passwd` bypassed the boundary check | `os.path.dirname(".")` returns an empty string, degrading the check into "is this an absolute path" — **fail-open**. Fix: `realpath` plus a startup assertion |
| the model's grep calls kept failing while the agent reported nothing | the schema was written, the registry was not. Fault tolerance silenced the bug; fix: assert the two agree at startup, and print `⚠` on tool errors |
| the model used a partial line as an insertion anchor and all four strategies failed | strategy 1 is character-level while strategies 2–4 compared whole lines. That assumption was never written into any interface, so the model violated it. Fix: make the normalisation layer character-level too (normalise + index mapping), solving trailing whitespace and partial lines at once |
| an end-to-end experiment passed 10/10 while a `NameError` sat in the code | a refactor deleted strategy 2's intermediate variable while strategy 3 still referenced it. That branch **never executed**, so the integration run looked perfectly healthy — caught by a unit test. **End-to-end only covers the paths actually taken** |
| the README claimed rate limits and empty balance were told apart, but the code did not do it | a design was written up as if implemented; found while checking the README line by line against the code, then implemented with 6 unit tests (`CallModelRetryTests`) |
| the sub-agent cost was written as "42% more" | the delegation arm was the denominator, giving "no delegation uses 42% less", which was then flipped into "delegation uses 42% more"; it is actually 71% more |
| 12 experiment runs before noticing the described bug did not exist | the agent was asked to fix "percent == 100 is wrongly rejected" when the code was already correct. It correctly refused to fabricate a change, but one run burned 48k tokens searching. **A task set must be validated before use** — the contract is now pinned by `test_cart.py` |
| all 4 deepseek-flash bug-fix switches "passed" on medians, because the noise floor was 0% | the noise was the gap between the default and A/A medians; when they happened to match it was 0%, times 1.5 is still 0, so any difference passed. Fix: bootstrap intervals, with an A/A self-check first |
| Polyglot Go exercises let the agent read expected outputs | the workspace skipped only the benchmark's declared test files; Go test data such as `cases_test.go` is listed as "editor" in `config.json`, so it was copied in for 19 exercises. No traces were kept, so we can't tell whether the agent read them. Fix: skip every file ending in `_test.go` + regression tests; both models reran all affected exercises |
| first CI run: 6 errors, 1 failure | tests depended on this machine: they read the real key file and assumed pip's user directory existed. Fix: mock `load_key`, create the directory first. GitHub's macOS runners also went unassigned for 15 minutes twice, so Linux now runs on every push and macOS on demand plus weekly |
| a control-arm run read the experiment script and another arm's trace | workspaces lived inside the repo, under `results/_work/`. `git log` showed the agent the experiment's commit messages, and one run in the module 13 pilot walked into the repo, found another arm's trace and read the instructions it was not supposed to see. Found by reading traces; all 152 module 12 and 13 runs so far were voided and rerun (old data in `results/void/`). Fix: workspaces moved out of the repo; bash and hooks cannot read the repo, other workspaces, development chat logs or the key directory, with tests guarding it |
| a queued job waited forever | it waited with `pgrep -f "<command>"`, but the waiting script's own command line contains that text, so it waited on itself. Fix: wait on the process ID |
| the "cost" column in held-out validation was always 0% | adding 1 to both sides of the median ratio tolerates zero `sub_calls`, but a run costs only ¥0.01, so the +1 flattened the difference. Fix: smooth only when a zero appears |

## Design conventions

- **Tools always return a string and never raise.** Raising removes the model's chance to
  correct itself.
- **Every tool caps its own output** (`grep` truncates at 200 hits). One runaway search
  can fill the context window.
- **Path checks use `realpath`, not `abspath`**, or a single symlink inside the workspace
  walks straight out.
- **Security-relevant configuration is asserted at startup.** Silently permitting is more
  dangerous than having no check.
- **Anything that must be kept consistent in two places is either merged or checked
  automatically.** Memory does not work.
- **Fault tolerance is classified by the cost of its failure.** Normalisation (reduce both
  sides to one form, then require equality) can be added freely; guessing (accepting "not
  equal but similar enough") has to earn that risk first.

## Roadmap

- [x] Module 0 — hand-written curl calls, seeing that an agent is just JSON round trips
- [x] Module 1 — minimal loop plus the tool-calling protocol
- [x] Module 2 — tool layer, error contract, path safety, first controlled experiment
- [x] Module 3 — code editing and the matching strategy chain
- [x] Module 4 — repo map: tree-sitter plus graph ranking
- [x] Module 5 — context budget and compression (including the 5.3 re-measurement on a serial workload)
- [x] Module 6 — execution sandbox (macOS Seatbelt) and command execution
- [x] Module 7 — unified evaluation harness with an automatic A/A baseline
- [x] Module 8 — Reflexion: three fixture generations all failed to push the baseline below 100%; not measurable (see above)
- [x] Module 9 — sub-agents: isolation works but the total bill is negative; the model never uses it voluntarily
- [x] Module 10 — switching models and self-calibration: switch effects keep their direction across 4 models while the size varies; the calibration rule leaves the default alone on known models and blocked one change that saved tokens but cost accuracy
- [x] Module 11 — fine-tuning Qwen3.5-9B on the harness's own trajectories: 32/94 → 12/94 (reasoning stripped) / 22/94 (reasoning kept), never above no training; the student copied the teacher's claims of verification
- [x] Module 12 — rules file and hooks: written rules are followed, no measurable difference between the two; compliance costs 142% more tokens
- [x] Module 13 — on-demand skills: always the right one, never a wrong one, as accurate as all-in-prompt with 30% fewer tokens
- [x] Module 14 — minimal MCP client: 40 extra tools leave accuracy unchanged and add 107% tokens
- [x] Module 15 — load-triggered delegation: waiting until 16k tokens is cheaper than delegating at the start, but finds no more answers and costs more than not delegating; dropping old output did worst
