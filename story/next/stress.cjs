const fs = require("node:fs");
require("./graph.js");
const model = require("./binding.js")(require("./events.js"), eventWeights);
const prompts = [
  ["Nell's violin was gold. What colour is Nell's violin?", "gold"],
  ["Mo had a red lamp. Mo painted it green. What color is Mo's lamp?", "green"],
  [
    "Uma had a yellow balloon. She gave it to Kim. What color is Kim's balloon?",
    "yellow",
  ],
  [
    "Rose had a white watch. Rose gave the watch to May. What color is May's watch?",
    "white",
  ],
  [
    "Paz owned a red bicycle. The bicycle was given to Gil by Paz. What color is Gil's bicycle?",
    "red",
  ],
  [
    "Gus had a purple mug. Gus handed Luna the mug. Luna passed the mug to Ira. Ira's mug is",
    "purple",
  ],
  [
    "Dev had a silver bell. Dev had a green bag. Dev gave the bag to Will. What color is Dev's bell?",
    "silver",
  ],
  ["Jin had a blue hat. Jin saw a red hat. Jin's hat was", "blue"],
  ["Sana had a red coat. Sana gave the coat to Bea. Sana's coat was", null],
  [
    "Tia had a green lamp. Pia asked about the lamp. What color is Pia's lamp?",
    null,
  ],
  [
    "Kit had a gray kite. Kit did not give the kite to Jon. What color is Kit's kite?",
    "gray",
  ],
  [
    "Jen had a blue bike. Jen lost the bike. Jen found a red bike. Jen's bike is",
    "red",
  ],
  [
    "Oren had a silver spoon. After lunch, Oren painted the spoon purple. Oren's spoon is",
    "purple",
  ],
  [
    "Alex had a green coat. Alex was standing by the red door. Alex's coat was",
    "green",
  ],
  [
    "Linh had a violet box. Linh would have painted the box white. What color is Linh's box?",
    "violet",
  ],
  [
    "Sky had a black bag. Max had a red bag. Max and Sky swapped bags. What color is Max's bag?",
    "black",
  ],
  [
    "Maya had a blue umbrella. If Maya sold the umbrella to Jay, Jay would be glad. Maya's umbrella is",
    "blue",
  ],
  [
    "Ray had a pink cap. Ray said that Pat had a red cap. What color is Pat's cap?",
    "red",
  ],
  [
    "Ali had a black shoe. Ali lent the shoe to Toby. What color is the shoe Toby borrowed?",
    "black",
  ],
  [
    "Pia had a blue balloon and a red kite. What color is Pia's balloon?",
    "blue",
  ],
  ["Will had a blue ball. Will gave the ball to Joy. Joy's ball is", "blue"],
  [
    "Nico owned a white bike. Nico lost the bike. What color is Nico's bike?",
    null,
  ],
  [
    "Ari had an orange book. Milly received the book from Ari. Milly's book was",
    "orange",
  ],
  ["Tia had a black hat. Tia was wearing the hat. Tia's hat was", "black"],
];
const rows = prompts.map(([prompt, expected]) => {
  const r = model.ask(prompt),
    answer = r ? r.answer : "unsupported";
  return { prompt, expected, answer, correct: expected === answer };
});
console.log(rows.filter((x) => x.correct).length, "of", rows.length);
fs.writeFileSync("stress.json", JSON.stringify(rows, null, 2) + "\n");
