// Development checks and exploratory probes. Never used as training input.
const assert = require("node:assert/strict"),
  fs = require("node:fs");
const meta = JSON.parse(fs.readFileSync(0, "utf8"));
const net = require("./writer")(meta),
  head = net.dialogue();
const make = () =>
  require("./conversation")(net, (q) =>
    require("./compose").firstDraft(net, q),
  );
const results = {};
const regression = [
  [
    ["Hey there", /Hi|Hey|here/],
    ["How's it going?", /day|mind|chat/],
    ["What is SenseLab?", /Jijo John/],
    ["Who created you?", /Jijo John/],
    ["Thanks!", /welcome/i],
  ],
  [
    ["What is a neural network?", /connections/],
    ["Give me an example", /digit/],
    ["Tell me more", /Backpropagation/],
    ["What about gravity?", /Earth/],
    ["Can you explain it like I'm five?", /ball/],
    ["Compare Python and JavaScript", /Python[\s\S]*JavaScript/],
    ["Give me an example", /print[\s\S]*click/],
  ],
  [
    ["My name is Lina and I live in Cardiff", /Lina/],
    ["Where do I live?", /Cardiff/],
    ["Remember that my project is called Moonlight.", /chat|here/],
    ["What is my project called?", /Moonlight/],
    ["Call me Niamh", /Niamh/],
    ["What's my name?", /Niamh/],
    ["Actually, my project is called Daylight.", /chat|here|updated/],
    ["What's the name of my project?", /Daylight/],
    ["I have a dog named Kiki", /chat|here|updated/],
    ["What's my dog's name?", /Kiki/],
    ["What do you remember about me?", /Niamh[\s\S]+Daylight/],
  ],
  [
    ["What is 19 times (3 + 1)?", /^76$/],
    ["Now add 4 to that", /^80$/],
    ["Divide that by 5", /^16$/],
    ["Show the steps", /80 \/ 5 = 16/],
    ["What is 15 percent of 80?", /^12$/],
    ["What is 5/0?", /undefined/],
    ["What is the square root of 81?", /^9$/],
    ["What is the capital of Canada?", /Ottawa/],
    ["and Japan?", /Tokyo/],
    ["What about India?", /New Delhi/],
  ],
  [
    [
      "Notes: Zarina designed the lighthouse in Wellington on Friday. Mateo invented the rain sensor in New York on Wednesday.",
      /read/,
    ],
    ["Who designed the lighthouse?", /Zarina\.$/],
    ["Where did she design it?", /Wellington\.$/],
    ["When?", /Friday\.$/],
    ["Who invented the rain sensor?", /Mateo\.$/],
    ["Where?", /New York\.$/],
    ["When did he invent it?", /Wednesday\.$/],
    ["Summarize this", /lighthouse/],
  ],
  [
    ["Write a story about a red panda", /red panda/],
    ["Write a program that prints hello world", /print\("hello world"\)/],
    [
      "Find the second largest unique number without sorting",
      /return min\(best\)/,
    ],
    ["Give me an example", /expected result is 7/],
    ["What about an example of recursion?", /folder/],
    ["Write a loop to print the numbers from 1 to 10", /range\(1, 11\)/],
  ],
  [
    [
      "Notes: The prototype powered 24 sensors for twelve hours. The project cost 340 credits.",
      /read/,
    ],
    ["How many sensors did the prototype power?", /answer is 24\./],
    ["How much did the project cost?", /answer is 340 credits\./],
    [
      "Notes: Marie Curie was born in Warsaw in 1867. Where was Marie Curie born?",
      /answer is Warsaw\./,
    ],
    ["Where did Marie Curie die?", /enough evidence/],
    [
      "Neural Python: Sum the squares of positive odd numbers",
      /x > 0 and x % 2 != 0/,
    ],
    ["Neural Python: print hello world", /declined/],
  ],
];
let checks = 0;
for (const conversation of regression) {
  const c = make();
  for (const [q, re] of conversation) {
    const r = c.ask(q);
    assert.match(r.code || r.text, re, q + " → " + (r.code || r.text));
    checks++;
  }
}
assert.doesNotMatch(make().ask("What is my name?").text, /Lina|Niamh/);
results.regressions = {
  dialogues: regression.length,
  turns: checks,
  reset: true,
};
let recall = 0;
const prompts = new Set();
for (const line of fs.readFileSync("dialogue.txt", "utf8").split(/\r?\n/)) {
  if (!line || line.startsWith("#")) continue;
  const [id, phrases, ...answers] = line.split("|");
  for (const phrase of phrases.split(";")) prompts.add(phrase.toLowerCase());
  answers.forEach((a, i) => {
    assert.equal(
      head.generate(id, i, {
        name: "<name>",
        fact: "<fact>",
        subject: "<subject>",
      }),
      a.replace(/ *<br> */g, "\n"),
    );
    recall++;
  });
}
results.export_check = {
  training_sequences: meta.dialogue.sequences,
  exact_replays: recall,
};
function tally(cases, test) {
  const missed = [];
  for (const row of cases) {
    const [expected, actual] = test(...row);
    if (expected !== actual)
      missed.push({ question: row[0], expected, actual });
  }
  return { passed: cases.length - missed.length, total: cases.length, missed };
}
// Score topic selection only. No credit for generic responses.
results.topic = tally(
  [
    [
      "How do people teach machines to learn from examples?",
      "machine learning",
    ],
    ["I'm confused about how backpropagation works", "gradient descent"],
    [
      "How can an algorithm find something with binary search?",
      "binary search",
    ],
    ["How come we see blue when we look up at the sky?", "the blue sky"],
    ["Walk me through photosynthesis in a leaf", "photosynthesis"],
    [
      "I'd love to learn about the planets in our solar system",
      "the solar system",
    ],
    ["What exactly happens inside a neural net?", "neural networks"],
    ["Can we discuss the theory of relativity?", "relativity"],
    ["Could you unpack the idea of overfitting?", "overfitting"],
    ["Why do rainbows have different colors?", "rainbows"],
    ["Where does the salt in the ocean come from?", "oceans"],
    ["What keeps the moon going around us?", "gravity"],
    ["Could you introduce me to how SQL databases work?", "databases"],
    ["What's a good way to practice programming?", "programming"],
    ["How does a recurrent neural network remember things?", "recurrence"],
    ["I'm trying to understand what an API does", "APIs"],
    ["Can you help me get started with Python?", "Python"],
    ["What's the idea behind natural selection?", "evolution"],
    ["Why does a rainbow show up after rain?", "rainbows"],
    ["Is there an easy explanation for quantum mechanics?", "quantum physics"],
    ["I'd like to understand how to use Python dictionaries", "dictionaries"],
    ["What would be a good way to handle procrastination?", "time management"],
    ["Any pointers on improving my writing?", "writing"],
    ["How does the human brain store memories?", "the brain"],
  ],
  (q, topic) => {
    assert(!prompts.has(q.toLowerCase()));
    const r = make().ask(q);
    return [topic, r.topic || r.source];
  },
);
// The names, events and exact sentences below are outside the synthetic training data.
results.reading = tally(
  [
    [
      "Who painted the mural?",
      "Noor Shah painted the mural in Bilbao on Thursday.",
      "Noor Shah",
    ],
    [
      "Where did Noor Shah paint the mural?",
      "Noor Shah painted the mural in Bilbao on Thursday.",
      "Bilbao",
    ],
    [
      "When did Noor Shah paint the mural?",
      "Noor Shah painted the mural in Bilbao on Thursday.",
      "Thursday",
    ],
    [
      "What did Noor Shah paint?",
      "Noor Shah painted the mural in Bilbao on Thursday.",
      "the mural",
    ],
    [
      "Who restored the observatory?",
      "Kai restored the observatory in Buenos Aires in 1997.",
      "Kai",
    ],
    [
      "Where did Kai restore the observatory?",
      "Kai restored the observatory in Buenos Aires in 1997.",
      "Buenos Aires",
    ],
    [
      "When did Kai restore the observatory?",
      "Kai restored the observatory in Buenos Aires in 1997.",
      "1997",
    ],
    [
      "Who will run the robotics club?",
      "Li Wei will run the robotics club in Beijing.",
      "Li Wei",
    ],
    ["Where does Priya live?", "Priya lives in Fort Worth.", "Fort Worth"],
    ["Who is the architect?", "Nora is the architect.", "Nora"],
    ["Who is the translator?", "The translator is Amara.", "Amara"],
    ["When is the rehearsal?", "The rehearsal is in Krakow at 6 pm.", "6 pm"],
    [
      "Where is the rehearsal?",
      "The rehearsal is in Krakow at 6 pm.",
      "Krakow",
    ],
    [
      "Where does the weekly market open?",
      "The weekly market opens in Osaka on Sunday.",
      "Osaka",
    ],
    ["Who won the award?", "The award was won by Lola.", "Lola"],
    [
      "Where was the camera made?",
      "In Brighton the camera was made by hand.",
      "Brighton",
    ],
  ],
  (q, line, expected) => [expected, head.readSpan(q, line)],
);
results.unfamiliar = tally(
  [
    ["Who is the mayor of Dunbridge?"],
    ["Who built the Parthenon?"],
    ["What is the capital of Atlantis?"],
    ["Can you translate this into Icelandic?"],
    ["Why does the Larkspur bridge have eight arches?"],
    ["Explain a baryon acoustic oscillation."],
    ["Who owns the best pizza place?"],
    ["What does my neighbor think of my garden?"],
    ["How many chairs are in my house?"],
    ["Who played goalie yesterday?"],
  ],
  (q) => {
    const r = make().ask(q);
    return [
      "decline",
      r.source === "Needs context" ||
      /can't translate|can't check live/.test(r.text)
        ? "decline"
        : r.text,
    ];
  },
);
// Written after development tuning, with no further fitting on these prompts.
results.additional_topics = tally(
  [
    ["Why would someone use a tuple instead of a list?", "tuples"],
    ["Could you talk me through the water cycle?", "the water cycle"],
    ["How does a computer process instructions?", "computers"],
    ["What exactly are word embeddings used for?", "embeddings"],
    ["Can you shed some light on dark black holes?", "black holes"],
    ["Give me a beginner's overview of algebra", "algebra"],
    ["Why do we get winter and summer?", "seasons"],
    ["How would you describe a loop in Python?", "loops"],
    ["What's the reasoning behind a recursive function?", "recursion"],
    ["How do I set priorities when I keep procrastinating?", "time management"],
    ["Teach me the basics of electric current", "electricity"],
    ["What do people mean by generative AI?", "language models"],
    ["How do we know if a number is prime?", "prime numbers"],
    ["Remind me how the greenhouse effect works", "climate"],
    [
      "Can you explain the role of rewards in reinforcement learning?",
      "reinforcement learning",
    ],
    ["How would you define an art form?", "art"],
    ["How does the red planet get its color?", "Mars"],
    ["What can designers do to spark creativity?", "creativity"],
    ["How is information stored in a relational database?", "databases"],
    ["I could use some tips for debugging a script", "debugging"],
  ],
  (q, topic) => {
    assert(!prompts.has(q.toLowerCase()));
    const r = make().ask(q);
    return [topic, r.topic || r.source];
  },
);
results.additional_passages = tally(
  [
    [
      "Who refurbished the hotel?",
      "Lena Cruz refurbished the hotel in Nairobi in 2006.",
      "Lena Cruz",
    ],
    [
      "Where did Lena Cruz refurbish the hotel?",
      "Lena Cruz refurbished the hotel in Nairobi in 2006.",
      "Nairobi",
    ],
    [
      "When did Lena Cruz refurbish the hotel?",
      "Lena Cruz refurbished the hotel in Nairobi in 2006.",
      "2006",
    ],
    ["Who runs the shop?", "The shop is run by Kenji.", "Kenji"],
    ["Where is the recital?", "The recital is in Busan on Thursday.", "Busan"],
    [
      "When is the recital?",
      "The recital is in Busan on Thursday.",
      "Thursday",
    ],
    ["Where does Audrey work?", "Audrey works in San Diego.", "San Diego"],
    [
      "What did Soren discover?",
      "Soren discovered an unusual fossil in Norway.",
      "an unusual fossil",
    ],
    ["Who is the producer?", "The producer is Jade Ng.", "Jade Ng"],
    [
      "When will the team leave?",
      "The team will leave at 9 am on Friday.",
      "9 am on Friday",
    ],
    ["What did Hugo fix?", "Hugo fixed the blue bicycle.", "the blue bicycle"],
    ["Who will open the museum?", "Ana will open the museum in March.", "Ana"],
  ],
  (q, s, expected) => {
    const c = make();
    c.ask("Notes: " + s + " The garden closes on Sunday.");
    const r = c.ask(q);
    return [
      expected,
      r.evidence
        ? r.text.match(/answer is (.+)\.$/)?.[1] || r.text
        : r.source === "From your notes"
          ? "full sentence"
          : r.source,
    ];
  },
);
console.log(JSON.stringify(results));
