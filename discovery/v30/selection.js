// Parse a rank separately from how values are compared. These controls
// condition the existing byte network. No Python programs live here.
function selectionRules() {
  const ordinal =
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth".split(
      " ",
    );
  const direction =
    /\b(largest|highest|greatest|biggest|maximum|max|smallest|lowest|least|minimum|min)\b/g;
  const banned =
    /\b(?:without|avoid(?:ing)?|no|never|do not|don['’]t|must not|cannot|can['’]t|not)\s+(?:(?:use|using|calling|any|a|the|built[- ]?in|python|list|array|full|explicitly|by)\s+)*(?:\.\s*)?(?:sorting|sort|sorted)\b/i;
  function noSort(q) {
    const text = q
      .replace(/\bdon['’]t\b/gi, "do not")
      .replace(/\bcan['’]t\b/gi, "cannot")
      .replace(/\bpython['’]s\b/gi, "python")
      .replace(/[\x60"']/g, "")
      .replace(/\blist\.sort/gi, "sort");
    return banned.test(text);
  }
  // Words that can be present without adding an unsupported operation.
  const vocabulary = new Set([
    ...ordinal,
    ...[
      "a an the which in of from on with and but for what how",
      "is are this its my all me it to do i want need please",
      "can could you would should given take give these them find return compute calculate",
      "get determine pick select obtain identify retrieve extract output show write make create implement",
      "program function script python code algorithm solution routine method that returns finds takes value",
      "values integer integers number numbers numeric numerical list array sequence data input element elements",
      "item items entries entry salary salaries score scores unsorted kth nth unique distinct different",
      "deduplicated duplicate duplicates ties repeats repeated keep keeping allowing ignore ignoring skip skipping exclude",
      "excluding without remove removing no discard discarding eliminate eliminating count counting each only once",
      "including include retain retaining allow any or using use by calling built builtin full",
      "sort sorted sorting avoid avoiding never not must cannot linear constant time space extra",
      "auxiliary single one pass scan loop through over traversal null none if fewer than",
      "two enough available exists missing absent",
    ]
      .join(" ")
      .split(" "),
  ]);
  const unclear = {
    reason:
      "Give a single numerical rank and direction, for example “third smallest distinct value”. For a variable rank, ask for the kth value.",
  };
  function parse(q) {
    if (
      !q ||
      /:\/\/|\bsolve\s*\(|\bthen\b|;|\n/i.test(q) ||
      /^\s*(?:print|display|output)\s*["'“‘]/i.test(q)
    )
      return null;
    const s = q
      .toLowerCase()
      .replace(/[\x60“”]/g, "")
      .replace(/\brunner[ -]?up\b/g, "second highest")
      .replace(/\b(k|n)[ -]th\b/g, "$1th")
      .replace(/([a-z0-9])[-–—]([a-z])/g, "$1 $2");
    const orders = [...s.matchAll(direction)].map((m) => m[1]);
    if (!orders.length) return null;
    const forbid = noSort(s);
    const words = s.match(/[a-z]+|\d+(?:st|nd|rd|th)?/g) || [];
    // "Largest first" describes how to order the output, not an ordinal.
    if (words.indexOf("first") > words.indexOf(orders[0]) && !forbid)
      return null;
    const ranks = [];
    for (const t of words) {
      if (ordinal.includes(t)) ranks.push(ordinal.indexOf(t) + 1);
      else if (/^\d+(st|nd|rd|th)$/.test(t)) ranks.push(parseInt(t, 10));
      else if (t === "kth" || t === "nth") ranks.push(null);
    }
    if (!ranks.length && !forbid && !/\b(?:distinct|unique)\b/.test(s))
      return null;
    if (orders.length !== 1 || ranks.length > 1 || /-\d|\d\.\d/.test(s))
      return unclear;
    if (
      /\b(?:first\s+(?:two|three)|(?:two|three|four|five|several|top|bottom)\s+(?:distinct\s+|unique\s+)?(?:largest|highest|biggest|smallest|lowest))\b/.test(
        s,
      )
    )
      return unclear;
    const k = ranks.length ? ranks[0] : 1;
    if (k !== null && (k < 1 || k > 1000))
      return {
        reason: "Use a positive rank up to 1,000 or supply k as an argument.",
      };
    const distinct =
      /\b(?:unique|distinct|different|nonrepeating|deduplicated)\b|\b(?:ignore|ignoring|skip|skipping|without|excluding|exclude|remove|removing|no|discard|discarding|eliminate|eliminating|do not count|don't count)\s+(?:any |all )?(?:repeats?|duplicates?|duplicate values|ties)\b|\bcount(?:ing)? (?:duplicates|each value) (?:only )?once\b/.test(
        s,
      );
    const repeated =
      /\b(?:count|counting|include|including|keep|keeping|allow|allowing|with|retain|retaining)\s+(?:all )?(?:duplicates?|repeats?|ties)\b/.test(
        s.replace(
          /(?:do not count|don't count|count(?:ing)? duplicates (?:only )?once)/g,
          "",
        ),
      );
    if (distinct && repeated)
      return {
        reason: "Choose either distinct values or counting duplicates.",
      };
    if (
      /\b(?:exactly once|appear\w* once|occur\w* once|nonrepeating|not unique|non unique|not distinct)\b/.test(
        s,
      )
    )
      return {
        reason:
          "Here distinct values count once even when repeated. Filtering for values that occur exactly once is a different request.",
      };
    if (!forbid && /\bsort(?:ing|ed)?\b/.test(s))
      return {
        reason:
          "The rank decoder uses a scan. Remove the sorting requirement to use it.",
      };
    // Decline unsupported extra operations instead of dropping the constraint.
    const bare = s
      .replace(/\bpython['’]s\b/g, "python")
      .replace(/\bo\s*\(\s*n\s*\)/g, "linear")
      .replace(/\bo\s*\(\s*1\s*\)/g, "constant")
      .replace(/don['’]t|can['’]t/g, "cannot")
      .replace(/\b\d+(st|nd|rd|th)\b/g, "");
    const unknown = (bare.match(/\d+|[a-z]+/g) || []).filter(
      (t) => !vocabulary.has(t) && t !== orders[0],
    );
    if (
      unknown.length ||
      /\b(?:sum|pair|indices|index|greater than|less than|at least|at most|more than|not the)\b/.test(
        s,
      )
    )
      return {
        extraConditions: true,
        reason:
          "I can select a ranked number, but can’t verify every condition here. Specify the rank and any duplicate policy separately from other operations.",
      };
    if (/\b(?:duplicates|repeats|ties)\b/.test(s) && !distinct && !repeated)
      return unclear;
    if (k !== 2 && /\b(?:constant|linear)\b/.test(bare))
      return {
        reason:
          "This version only verifies an explicit linear-time, constant-space request for rank two.",
      };
    return {
      k,
      high: /^(largest|highest|greatest|biggest|maximum|max)$/.test(orders[0]),
      distinct: !repeated,
      assumed: !distinct && !repeated,
      noSort: forbid,
    };
  }
  // Check the independent mathematical definition by counting values on
  // either side. Neither the decoder nor the emitted scan sees the examples.
  function examples(spec) {
    const { k, high, distinct } = spec;
    function check(data, rank = k) {
      const values = distinct ? [...new Set(data)] : data;
      const want =
        values.length < rank || rank < 1
          ? undefined
          : values.find((x) => {
              let ahead = 0,
                ties = 0;
              for (const v of values) {
                if (x === v) ties++;
                else if (high ? v > x : v < x) ahead++;
              }
              return ahead < rank && rank <= ahead + ties;
            });
      return { args: k === null ? [data, rank] : [data], want: want ?? null };
    }
    const n = k ?? 2;
    const full = [9, 9, 4, 7, 7, -1];
    if (n > 4) for (let i = 0; i < n; i++) full.push(-i - 2);
    const wide = Array.from({ length: n + 1 }, (_, i) => i + 11);
    const repeated = n > 4 ? [...wide, 11, n + 11] : [5, 1, 5, 4, 2, 4];
    const reversed = n > 4 ? wide.reverse() : [3, 9, 0, 9, 7];
    return [
      check(full, n),
      check([], n),
      check([6, 6, 6], n),
      check([-7, -2, -2, -8, -3], n),
      check(repeated, k ?? 3),
      check(reversed, k ?? 1),
    ];
  }
  function trace(s) {
    return [
      "Rank " + (s.k ?? "k"),
      s.high ? "largest first" : "smallest first",
      s.distinct
        ? "distinct values" + (s.assumed ? " (assumed)" : "")
        : "duplicates count",
      "no sorting",
      "missing rank returns None",
    ].join(" · ");
  }
  return { parse, noSort, examples, trace };
}
if (typeof module !== "undefined") module.exports = selectionRules;
