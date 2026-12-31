# Story writer results

The connected model reduced perplexity by 0.148% relative to the Transformer alone. It made 62 fewer correct top choices. The separately trained isolated networks had slightly lower perplexity than the connected version. This run gives no evidence that peer exchange improved storytelling.

## Next-token prediction

All five conditions use the same quantized Transformer. The plan uses the first 48 tokens, including the start marker. We score up to 64 subsequent tokens per story using the true preceding tokens. The 1,744 evaluation stories supplied 111,610 non-padding targets. We selected a scale of 0.15 for the connected model using 256 separate development stories and reused that value for all plan variants. Lower perplexity is better.

| Condition | Perplexity | Top choice correct | Accuracy |
| --- | --- | --- | --- |
| Transformer only | 4.59165 | 71,667 | 64.212% |
| Shared topic features alone | 4.58526 | 71,609 | 64.160% |
| Isolated story networks | 4.58481 | 71,607 | 64.158% |
| Connected story networks | 4.58487 | 71,605 | 64.156% |
| Connected with mixing disabled at test | 4.58483 | 71,605 | 64.156% |

Each comparison below uses the connected model as the numerator. Negative values favor it. Approximate 95% intervals resample whole evaluation stories in 2,000 paired draws. They exclude training variation.

| Compared with | Change in perplexity | Interval |
| --- | --- | --- |
| Transformer only | -0.1477% | -0.1854% to -0.1108% |
| Shared topic features alone | -0.0085% | -0.0139% to -0.0030% |
| Isolated story networks | +0.0014% | +0.0002% to +0.0027% |
| Connected with mixing disabled at test | +0.0008% | -0.0000% to +0.0017% |

## Topic prediction

Each planner predicts topics for the next 128 tokens. A hit requires one of the six highest predictions to overlap with up to eight target topic tokens. A word already seen in the opening can count. Mean negative log likelihood (NLL) scores the whole distribution. The semantic and cut-edge rows ablate the connected model after training. The isolated row uses a separately trained model.

| Condition | Mean NLL | At least one hit | Rate |
| --- | --- | --- | --- |
| Training frequency | 6.82835 | 411 | 23.57% |
| Shared topic features alone | 6.29929 | 1327 | 76.09% |
| Isolated story networks | 6.25648 | 1345 | 77.12% |
| Connected story networks | 6.25785 | 1341 | 76.89% |
| Connected with mixing disabled at test | 6.25910 | 1340 | 76.83% |

## Remembering a detail

This exploratory two-choice test compares the logit of the correct color with the other color. Two characters own differently colored balls. We reverse the assignment and vary the character asked about, with or without two unrelated sentences. There are 128 closely related prompts across four color pairs and four name pairs. Chance is 50%. Each trial compares two supplied choices. It does not require a generated answer.

| Gap | Transformer only | Connected |
| --- | --- | --- |
| Immediate | 36 / 64 | 33 / 64 |
| Two sentences | 33 / 64 | 33 / 64 |

## Limits

One run on synthetic fiction cannot establish general reasoning or a causal improvement in prose coherence. The pretrained model may have seen similar or identical examples. The development process included inspecting topic metrics before the final decoder finished. Perplexity across different tokenizations and corpora cannot measure improvement over the earlier LSTM. No blinded assessment of writing quality was performed.

[Full metrics](metrics.json) · [Individual scores](losses.npz) · [Color prompts](recall.json) · [All drafts and heuristic scores](samples.json)

## Generated examples

The word constraint was added after inspecting [these original generations](unfiltered.json). These are unedited display outputs with the constraint applied. Both settings below use seed 17 without the two-draft review. The browser can select seed 18 when review is enabled. The display may omit a trailing unfinished sentence.

### Lily found a little bird with a broken wing.

**Connected** · Lily found a little bird with a broken wing. It was black and shiny. She wanted to see it up close. She ran to the fence where the bird was. But the bird was not there. Lily thought it would be that night. She saw a big cat. The cat was blacky and hungry. It saw Lily and her broken bird. It wanted to catch the bird. It jumped and ran. Lily was scared.

**Transformer only** · Lily found a little bird with a broken wing. It was red and shiny and had a curled. Lily liked the bird, so she took it to her room. She put the bird in the broken and tried to make it fly. But the bird did not fly. It only sat on the broke wing and crooked. Lily was sad. She wanted to play with the bird. She asked her mom, "Can I keep the bird in my room?" Her mom said, "No, Lily, you can't keep the bird.

### A mother went to the river to

**Connected** · A mother went to the river to paddle her boat. The river was very deep. The mother paddled the boat, but she could not at the river. She was worried. When she got to the river, she saw a small hut. She called out to the hut, "Hello, I am worried. I need help to remove. Can you come with me?" The hut said, "I don't know, mother.

**Transformer only** · A mother went to the river to fish. She had a hook and a fishing rod. She put the fish in the water and waited. Suddenly, a big fish jumped out of the water! It was very big and shiny. The mother was very happy. She took the fish out and put it in her bowl. The fish was very smart as big as the tree. The mother threw the fish into the lake. The fish jumped up into the lake and swam away.

### The king sent a messenger to

**Connected** · The king sent a messenger to his friend. The messy, smelly, had a big trunk and many paws. The king was very scared. He asked his friends if they could him. They said, "No, we should you here." The messy day," The king said, "You need to keep your house could." The king was scared, but he had a plan. He went to the messy forest and found a big, angry bear.

**Transformer only** · The king sent a messenger to his friend. The messy, smelly, had a big box of toys and things. The king was very excited to see the messy, it was very big and smelly. He wanted to show the rest of the toys to his friends. But when he picked up the box, he noticed that it was not what he expected. The toys were all mixed up and messy. The king felt very bad. He decided to put the toys back in the box, but it was too late.

### He who speaks the truth

**Connected** · He who speaks the truth the street. Tom and Mia are excited. They have never seen a street and it is very big and so much fun. One day, Tom and Mia decide to go to the park. They see many trees, birds and flowers. They also see a big slide. It is very high and very long. They want to try it. Tom says, "Me too! Let's go to the slide!" They look so funny and slimy!

**Transformer only** · He who speaks the truth the street. Tom and Mia are excited. They have never seen a street and it is very pretty. They take it home and they put it on the floor. They hug each other and whoever clapped and they said "I do, I do". They laughed and laughed. They played and laughter, and they had a lot of fun. They put the street it in their room and put it on.

### When the sun rose over the mountains

**Connected** · When the sun rose over the mountains, a little girl named Emily saw a bird flying in the sky. She was so excited to see it, she ran to tell her mom. "Mommy, I saw a bird!" Her mommy said, "That bird is flying high, Emily!" Emily said that bird flew so high, she felt so excited. She wanted to fly too. But her mom said, "No, Emily. We have to leave now.

**Transformer only** · When the sun rose over the mountains, a little girl named Emily was playing with her toys. She had a big pink ball, a small red car and a friendly blue truck. Emily loved to play with her toy in the park. One day, Emily was having a fun time in the park when she saw a family green man. He was walking around the park with a big bag. Emily was curious, so she ran up to the man and asked, "What's in the bag?

### Why should we forgive our enemies

**Connected** · Why should we forgive our enemies?" they were so excited to play with them! They were so happy and they wanted to be as excited as they were. But then one day, something unexpected happened. A big truck drove over the envelope and it had a family book. The envelopes were very sad and they all started to cry. They were so scared and they started to weep. Just then, something unexpected to a refrigerator.

**Transformer only** · Why should we forgive our enemies?" they were so excited to play with them! They were so happy and they wanted to be ready to go on an adventure. One day, the two girls decided to go on a trip to a far away home. The first one to go into the big, green garden was to see the bee and the flowers. They were so excited and they ran all the way to the home, which was so high and long.

### What is the meaning of life

**Connected** · What is the meaning of life? This, they are happy. This is a way together. They take the little girl around the house to find a way to make everyone happy. They find a huge and try to look at the door. Then, they do. They make a big, loud noise. Everyone in the house is scared. But then, something unexpected happened! The family was so happy.

**Transformer only** · What is the meaning of life? This, they are happy. This is a happy one. He knows the little girl was playing with her teddy bear. He wanted to keep her in his room, but he didn't know what to do. He wanted her to be happy and play with him. Suddenly, something unexpected happened. The little girl saw him and said, "Let's play with my teddy bear!" The little girl smiled and they played together.

### Tom lost his favorite red ball in the park.

**Connected** · Tom lost his favorite red ball in the park. He was very sad and could run over to him. "Don't worry, Tom. I will help you." Tom felt like a supermarket. He will look for you and help you find your ball." Tom is a big boy now and he is not. He could have many toys. He will never leave Tom behind. He will come back and see him. " Tom and Tom were playing with the ball.

**Transformer only** · Tom lost his favorite red ball in the park. He was very sad and could run over to him. "Don't worry, Tom. I will help you." Tom felt helpless because he lost the ball. I will fix and get it for you." Tom smiled and said, "You will be happy, Tom. You are a good boy." Tom said, Tom. But you must be careful. From took the ball. They flew away in the sky.
