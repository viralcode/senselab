# What SenseLab 19 learned

**The search produced reusable loops from examples. The neural ranking did not beat the simpler ranking.** The improvement in English prompt handling came from a combination of retraining and explicit parsing changes. The experiment does not isolate their separate effects.

## Program discovery

[Task definitions](tasks.py) · [Per-task programs, probes and outputs](loop_report.json) · [Evaluation](check.py)

Each problem starts with eight demonstration pairs. A success requires the generated Python to match the independent reference on all 128 test lists in a suite. Each column counts entire tasks passed. The final two columns compare performance on the same 128 longer lists of length 11 to 18. Feedback inputs contain at most ten values. For feedback, the test harness answers up to three questions per problem using the reference function. No test lists are supplied to the search.

| Ranking and task group | First suite | Longer lists before feedback | Longer lists after feedback |
| --- | ---: | ---: | ---: |
| Neural, core | 19/20 | 19/20 | 20/20 |
| Simplest first, core | 20/20 | 20/20 | 20/20 |
| Neural, stretch | 1/4 | 1/4 | 1/4 |
| Simplest first, stretch | 1/4 | 1/4 | 1/4 |

The neural search asked 12 questions across the 20 core tasks. It initially chose a rule for summing trailing positive numbers that matched all eight demonstrations but only 54 of 128 test cases. Asking about a negative singleton revealed that a negative last value should produce zero. With two feedback examples it recovered a rule that passed the longer suite.

For the maximum contiguous sum challenge, 47 programs fit the original examples. The neural choice uses `s = max(x, s + x)` and tracks the peak from zero. A competing rule returned 4 for `[1,-2,3]` by effectively allowing a gap. The correct answer is 3. This is a known algorithm rediscovered within a restricted language. There is no claim of a new mathematical algorithm.

On the stretch set both settings solved the best rise from a previous low. Both failed to find a fit for counting distinct values or counting upward changes. The proposed longest equal streak rule matched the examples and only 62/128 test cases. The core set was designed to fit the language. The stretch cases explore its limits. Searching all candidates means neural ranking changes the choice among fits, with no demonstrated speed benefit.

## Training and evaluation boundaries

[episodes.js](episodes.js) derives the training library using expressions with up to two operations. Each candidate is compared on 32 probe lists with the 20 core reference functions. This eliminated 23 matching programs. Deduplication and variation checks left 1,635 distinct probe signatures. The training run generated 60,000 episodes with eight examples each and sampled three to eight examples per training step over 24 epochs. The model was trained on operator membership. The reference functions were used for exclusion and evaluation. The split does not exclude related subexpressions or establish independence from the design of the task language.

## English prompts

[Final prompts](final.json) · [Predictions for both versions](language_report.json)

The final 50 hand-written prompts were created after the last model and parsing changes. This small internal set tests familiar intents with fresh wording. Scoring compares math answers exactly, Python lesson IDs in order and expected refusals. It does not assess arbitrary code correctness.

| Final test | Version 18 | Version 19 |
| --- | ---: | ---: |
| Answerable math | 10/20 | 17/20 |
| Python task selection | 15/20 | 20/20 |
| Correctly declined ambiguous or unsupported prompts | 5/10 | 7/10 |
| Total | 30/50 | 44/50 |

Version 19 declined two answerable math prompts and reversed a percentage ratio for 39 occupied seats out of 60. It attempted arithmetic on three questions without a supported arithmetic goal, including one asking for a car brand. A verified calculation can still answer the wrong question.

The English models trained on 77,700 generated math prompts and 5,103 code prompts, yielding 15,243 and 864 distinct normalized feature sequences. The training templates and disambiguation rules changed in response to the old evaluation sets and [development prompts](development.json). The [first revision](first_language.json) scored 14/20 math, 19/20 Python and 8/10 refusals on that development set. The final system passes all 114 development and regression prompts. They are excluded from the 50-prompt result.
