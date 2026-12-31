"use strict";
const storyEvents = (() => {
  const colors =
    "red blue green yellow white black orange brown pink purple gray gold silver violet teal turquoise".split(
      " ",
    );
  const words =
    "has have got owned owns had brought bought found picked holding carried was is painted dyed turned changed now actually became gave gives handed passed sent lent sold received took from to back returned lost dropped threw away no longer doesn't don't didn't never not saw liked likes admired wanted wants wished wish watched asked said about looked near at dreamed imagined almost would could might if thinking considered planned wondered plan pretend pretended hoped planning dream unless will without talked offered discussed showed show".split(
      " ",
    );
  const tokenize = (s) =>
    s.replace(/[’‘]/g, "'").match(/[A-Za-z]+(?:'[A-Za-z]+)?/g) || [];
  const clean = (s) => s.toLowerCase().replace(/'s$/, "");
  function describe(sentence, names, objects) {
    let raw = tokenize(sentence),
      ts = raw.map(clean);
    const mentions = names
      .map((n, i) => [i, ts.indexOf(n.toLowerCase())])
      .filter((p) => p[1] >= 0)
      .sort((a, b) => a[1] - b[1])
      .map((p) => p[0]);
    let color = 0;
    for (let s of ts) {
      const c = colors.indexOf(s);
      if (c >= 0) color = c + 1;
    }
    const cues = new Set(
      ts.filter(
        (w, i) =>
          !(/^[A-Z]/.test(raw[i]) && names.some((n) => n.toLowerCase() === w)),
      ),
    );
    let common = words.map((w) => +cues.has(w));
    let features = [],
      edges = [];
    for (let i = 0; i < names.length; i++)
      for (let j = 0; j < objects.length; j++) {
        let other = mentions.find((k) => k !== i),
          pos = ts.indexOf(objects[j].toLowerCase()),
          own = ts.indexOf(names[i].toLowerCase());
        features.push([
          +(mentions[0] === i),
          +(mentions[1] === i),
          +(pos >= 0),
          +(color > 0),
          +(mentions.length >= 2),
          +(own >= 0 && own < pos),
          ...common,
        ]);
        edges.push(other === undefined ? -1 : other * objects.length + j);
      }
    return { color, features, edges };
  }
  return { colors, words, tokenize, clean, describe };
})();
if (typeof module !== "undefined") module.exports = storyEvents;
