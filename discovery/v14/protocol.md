# SenseLab 14 experiment plan

Use the published Lab 13 MiniLM and projection unchanged. Draw sets from the 16 FewRel validation relations. Do not use membership, group count, entity IDs, annotated answers or feedback in adaptation. The sentence still has its two endpoints marked and replaced. Prior projection training used target entity IDs on the separate training split. The pretraining history of MiniLM is uncontrolled.

Run 200 draws for each combination of three seeds (12, 41, 83) and mean examples per relation (2, 3, 5). Choose between 3 and 8 relations per draw, distribute 0 or 1 extra example to some groups by taking from others and shuffle. One unseen query per selected group is held outside fitting. Labels are for sampling and evaluation. Exclude duplicate normalized masked strings. Repeat on a stricter evaluation where queries cannot share an intervening phrase with any support in that draw.

Primary outcomes are adjusted Rand index on observed sentences and nearest-support match for future sentences, macro averaged over draws. Compare raw MiniLM, Lab 13 projection, centered mixed features, plain graph smoothing, one-sided updates, shuffled links and reciprocal updates. Use the same clustering algorithm for all. Report paired episode bootstrap intervals for descriptive differences. These draws reuse one corpus. They are not independent datasets. No claim of universal superiority follows.

The deployed method uses an agreement graph built from two related views of the same input. Both are derived from MiniLM. Local gradients optimize a peer-distribution target, with a penalty for large parameter changes. Leave the query out of all adaptation and group formation. Do not select a method or tune on reported validation scores.
