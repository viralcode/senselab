// One ephemeral conversation. No browser storage or service connections.
// The neural head produces words. Keep copied facts, quotations, calculations
// and drafts separate so the UI can show how a response was produced.
function createConversation(net, write) {
  const model = net.dialogue();
  const tools =
    typeof chatReading === "function"
      ? { chatReading, chatCalculation, chatAtlas }
      : require("./chat_tools");
  const atlas = tools.chatAtlas(),
    notes = tools.chatReading(),
    facts = new Map(),
    counts = new Map();
  const history = [];
  // Estimate the topic again without question framing. Only consult this
  // shorter view when the full turn is ambiguous or has little coverage.
  const discourse = new Set(
    "a an i m trying can could should would are is was has have do does there here be will did what why how come we me you they us to about from actually some any when for like by at one an the in through with as on tell explain look see want need s please know help this that idea of get give question my your new topic discuss through example something simple terms different exactly really theory and is am it into making make work works".split(
      " ",
    ),
  );
  let focus = null,
    lastNumber = null,
    turn = 0;
  const clean = (s) =>
    s
      .trim()
      .replace(/[’]/g, "'")
      .replace(/\s+/g, " ")
      .replace(/[.?!.]+$/, "")
      .trim();
  const norm = (s) =>
    clean(s)
      .toLowerCase()
      .replace(/\bfavourite\b/g, "favorite")
      .replace(/\s+name$/, "");
  const gen = (label, i = 0, slots = {}) => model.generate(label, i, slots);
  const next = (id) => {
    const i = counts.get(id) || 0;
    counts.set(id, (i + 1) % 3);
    return i;
  };
  function remember(key, value) {
    key = norm(key);
    facts.delete(key);
    facts.set(key, clean(value));
    if (facts.size > 48) facts.delete(facts.keys().next().value);
  }
  function person(key, value) {
    return key === "live"
      ? "you live in " + value
      : key === "like"
        ? "you like " + value
        : key === "work"
          ? "you're working on " + value
          : "your " + key + " is " + value;
  }
  function answer(q) {
    const raw = clean(q);
    const s = raw
      .replace(
        /^(?:hi|hello|hey)(?: there| senselab)?[,!.\s]+(?=(?:who|my|i|what|how|can|do|could|write|is|tell|why|where|call|are|would)\b)/i,
        "",
      )
      .replace(/^(?:please|can you please|i want you to)[, ]+/i, "")
      .replace(/^whats\b/i, "what is");
    const name = facts.get("name");
    const memory = "Chat memory";
    const emit = (text, source = "SenseLab", extra = {}) => ({
      text,
      source,
      ...extra,
    });
    function unknown(subject) {
      focus = { label: "unknown" };
      const i = next("@unknown");
      return emit(
        subject && subject.length <= 64
          ? gen("+unclear", i, { subject })
          : gen("@unknown", i),
        "Needs context",
      );
    }
    function use(label, style = 0, slots = {}, source) {
      focus = { label, style, slots };
      return emit(gen(label, style, slots), source);
    }
    function quote(text, extracted = null) {
      focus = { label: "notes" };
      const fact = extracted;
      if (fact)
        return emit(gen("+read", 0, { fact }), "From your notes", {
          evidence: text,
          span: fact,
          reader: extracted ? "passage" : "short",
        });
      return emit(
        gen("+passage", next("+passage")) + "\n\n" + text,
        "From your notes",
      );
    }
    function readNotes(question, strict = false) {
      const line = notes.read(question, focus?.label === "notes");
      const reader = model.passage;
      const match = reader?.extract(question, notes.lines());
      const supported = line && (!reader || reader.supported(question, line));
      if (
        match &&
        (!supported ||
          /^how\b/i.test(question) ||
          line.split(/\s+/).length > 16 ||
          !model.readSpan(question, line))
      ) {
        notes.focusLine(match.sentence);
        return quote(match.sentence, match.span);
      }
      if (supported) {
        // The old extractor is specialized for short facts. For a long
        // sentence with uncertain evidence, quote it without guessing a span.
        if (line.split(/\s+/).length > 16 || /^how\b/i.test(question)) {
          focus = { label: "notes" };
          return emit(
            "I found a related sentence, but I couldn't verify an answer.\n\n" +
              line,
            "From your notes",
          );
        }
        return quote(line, model.readSpan(question, line));
      }
      if (line || strict) {
        focus = { label: "notes" };
        return emit(
          "I couldn't find enough evidence for that in your notes.",
          "From your notes",
        );
      }
      return null;
    }
    function describe(label, style = 0) {
      const social = label.startsWith("@");
      if (!social) focus = { label, style };
      else if (!["@thanks", "@yes", "@clarify"].includes(label))
        focus = { label, style };
      return emit(
        gen(label, style),
        "SenseLab",
        social ? {} : { topic: label, style },
      );
    }
    let m;
    const recap =
      /^(?:(?:can you |please )?(?:recap|summari[sz]e)(?: (?:our |this |the )?(?:chat|conversation|discussion))?|what (?:have we (?:talked about|discussed)|did we (?:discuss|talk about)|were we (?:discussing|talking about)))$/i;
    const aboutMe =
      /^(?:what (?:do you (?:know|remember)|did i tell you) about me|what (?:do you remember|have i told you)|tell me about myself)$/i;
    if (aboutMe.test(s)) {
      const items = Array.from(facts, ([k, v]) => person(k, v));
      if (!items.length)
        return emit(
          "I don't have any personal details from you in this chat yet.",
          memory,
        );
      return emit(
        "Here's what you shared in this chat.\n\n" +
          items.map((t) => "• " + t[0].toUpperCase() + t.slice(1)).join("\n"),
        memory,
      );
    }
    if (recap.test(s)) {
      const asked = history.slice(-6).map((t) => "• " + t.q.slice(0, 150));
      return emit(
        asked.length
          ? "Here are your recent messages.\n\n" + asked.join("\n")
          : "We're at the start of a new chat.",
        memory,
      );
    }
    if (
      /^(?:what (?:was my (?:last|previous|first) (?:question|message)|did i (?:just |last |first )?(?:say|ask|tell you)(?: you| before| earlier)?)|repeat my last (?:question|message))$/i.test(
        s,
      )
    ) {
      const previous = /first/i.test(s) ? history[0] : history.at(-1);
      return emit(
        previous
          ? "You said “" + previous.q + "”"
          : "This is your first message in this chat.",
        memory,
      );
    }
    if (
      /^(?:what(?:'s| is| was) (?:my name|my first name|my nickname)|who am i|do you (?:know|remember) (?:me|my name)|what did i (?:say my name was|ask you to call me)|what do you call me)(?: again)?$/i.test(
        s,
      )
    )
      return emit(
        name ? gen("+name", next("+name"), { name }) : gen("@personal"),
        memory,
      );
    if ((m = s.match(/^forget (?:my )?(.+)$/i)) && facts.delete(norm(m[1])))
      return emit(
        "I've removed that detail from my chat memory. Earlier messages are still visible until you start a new chat.",
        memory,
      );
    // Pasted material is quoted as data. Never send its contents to the writer.
    const reading = q.match(
      /^\s*(?:please\s+)?(summari[sz]e|tldr|tl;dr|read|notes?|context|passage|remember)(?:(?: this| the following| these)(?: text| notes| article| passage)?)?\s*[:\n]\s*([\s\S]+)/i,
    );
    if (reading) {
      const sameTurn =
        !/^sum|^tl/i.test(reading[1]) &&
        reading[2]
          .trim()
          .match(
            /^([\s\S]+[.!])\s+((?:Who|What|Which|When|Where|Why|How)\s+[^?]+\?)$/i,
          );
      const lines = notes.add(sameTurn ? sameTurn[1] : reading[2]);
      focus = { label: "notes" };
      if (sameTurn) return readNotes(clean(sameTurn[2]), true);
      if (/^sum|^tl/i.test(reading[1]))
        return emit(notes.summary(), "Key sentences");
      return emit(
        "I've read " +
          lines +
          " sentence" +
          (lines === 1 ? "" : "s") +
          ". Ask me about the text or request a summary.",
        memory,
      );
    }
    if (
      /^(?:summari[sz]e|give me a summary|tldr|tl;dr|summary|what are the main points)\b/i.test(
        s,
      )
    ) {
      if (notes.count) return emit(notes.summary(), "Key sentences");
      if (focus && !/^[@+]/.test(focus.label) && focus.style !== undefined)
        return emit(gen(focus.label, 0));
      return emit(
        "Paste a passage after “Summarize:” and I'll pick out the main sentences.",
      );
    }
    if (raw.length > 1400 || q.split("\n").length > 3) {
      notes.add(q);
      focus = { label: "notes" };
      return emit(
        "I'll use this passage for questions in this chat. What would you like to find?",
        memory,
      );
    }
    const statement = s.replace(
      /^(?:actually[, ]+|no[, ]+|remember (?:that )?|please remember (?:that )?|just so you know[, ]+|you can )+/i,
      "",
    );
    // Names and attributes are copied, not restricted by the English vocabulary.
    if (
      (m = statement.match(
        /^(?:my name(?:'s| is)|call me|i go by) (.{1,60}?)(?:,? and (.+))?$/i,
      )) ||
      ((m = statement.match(
        /^[Ii](?:'m| am) (\p{Lu}[\p{L}'-]{1,28})(?:[,.!]|$)/u,
      )) &&
        !/^(?:fine|great|good|okay|ok|sad|happy|bored|tired|well|lonely|stressed|sorry|back|upset|here|excited|frustrated)$/i.test(
          m[1],
        ))
    ) {
      remember("name", m[1]);
      if (m[2]) {
        const other = m[2].match(
          /^(?:my (.+?) is |(?:i )?(like|love|live in) )(.+)$/i,
        );
        if (other)
          remember(
            other[1] || (/^live/i.test(other[2]) ? "live" : "like"),
            other[3],
          );
      }
      return emit(
        gen("+meet", next("+meet"), { name: facts.get("name") }),
        memory,
      );
    }
    if (
      ((m = statement.match(
        /^my (.{1,60}?) (?:is(?: called| named)?|are|will be) (.+)$/i,
      )) &&
        !q.trim().endsWith("?")) ||
      (m = statement.match(
        /^i have (?:a|an) (.{1,60}?) (?:called|named) (.+)$/i,
      ))
    ) {
      remember(m[1], m[2]);
      return emit(gen("+store", next("+store")), memory);
    }
    if (
      (m = statement.match(/^i (?:live in|am from|come from) (.+)$/i)) ||
      (m = statement.match(/^i'm from (.+)$/i))
    ) {
      remember(/^i live/i.test(statement) ? "live" : "hometown", m[1]);
      return emit(gen("+store", next("+store")), memory);
    }
    if ((m = statement.match(/^i (?:like|love|enjoy) (.+)$/i))) {
      remember("like", m[1]);
      return use("+chat", 0, { subject: m[1] }, memory);
    }
    if (
      (m = statement.match(
        /^i(?:'m| am) (?:working on|building|making|developing) (.+)$/i,
      ))
    ) {
      remember("work", m[1]);
      return use("+working", 0, { subject: m[1] }, memory);
    }
    if ((m = statement.match(/^i(?:'m| am) (an? .{1,80})$/i))) {
      remember("occupation", m[1]);
      return emit(gen("+store", next("+store")), memory);
    }
    if (
      /^remember (?:that )?/i.test(s) ||
      (/^(?:actually|correction)[, :]/i.test(s) && /\bis\b/i.test(statement)) ||
      (!q.trim().endsWith("?") &&
        !/^(?:what|who|how|where|why|when|is|this|that|do|it|which|tell|write|make|explain|give|my|your)\b/i.test(
          s,
        ) &&
        /^[\p{L}\d][\p{L}\d '._-]{0,55} (?:is|means|stands for|lives in|works at|was born in) .+/iu.test(
          statement,
        ))
    ) {
      notes.add(statement);
      focus = { label: "notes" };
      return emit(gen("+store", next("+store")), memory);
    }
    let field = s.match(
      /^(?:(?:do you (?:know|remember)|tell me) )?(?:what(?:'s| is| was| are| were)? |which is )?(?:the name of )?my (.+?)(?:'s name| called| named| again)?$/i,
    )?.[1];
    if (/^where (?:do i live|am i living)/i.test(s)) field = "live";
    else if (/^where am i from/i.test(s)) field = "hometown";
    else if (/^what do i (?:like|love|enjoy)/i.test(s)) field = "like";
    else if (/^what am i (?:working on|building|making|developing)/i.test(s))
      field = "work";
    if (field && facts.has(norm(field)))
      return emit(
        gen("+fact", 0, { fact: person(norm(field), facts.get(norm(field))) }),
        memory,
      );
    if (
      /^what (?:time|date|day) is it(?: today| now| right now)?$|^what(?:'s| is) the (?:time|date|day)(?: today| now)?$|^today's date$/i.test(
        s,
      )
    ) {
      return emit(
        new Date().toLocaleString(undefined, {
          dateStyle: "full",
          timeStyle: "short",
        }),
        "Device clock",
      );
    }
    if (
      /\b(?:you|senselab|your)\b/i.test(s) &&
      /\b(?:parameter count|parameters|weights do you have)\b/i.test(s)
    )
      return emit(
        "SenseLab 30 has " +
          model.parameters.toLocaleString("en-US") +
          " parameters across the Python writer, dialogue model and reader before any local lessons.",
        "Model information",
      );
    if (
      /^(?:can|could|do) you (?:generate|write|help me (?:with|write)) (?:python )?(?:python|code|programs|scripts|functions)$/i.test(
        s,
      )
    )
      return describe("@capabilities");
    const math = tools.chatCalculation(s, lastNumber);
    if (math) {
      lastNumber = math.value;
      focus = { label: "math", detail: math.detail };
      return emit(math.text, "Calculator", { detail: math.detail });
    }
    const ask = s.replace(
      /^(?:and |(?:what|how) about |(?:now )?what about )+/i,
      "",
    );
    const capital = atlas(ask, focus?.label === "+capital");
    if (capital) return use("+capital", 0, capital, "Offline reference");
    const code =
      /^(?:(?:can|could|would) you )?(?:(?:write|make|build|create|generate|give me|implement|show me|code) (?:.{0,40}\b)?(?:program|script|code|function|loop|python|class|algorithm)\b|(?:print|sort|reverse|remove|sum|count|filter|flatten)\s|(?:open|launch) (?:the )?(?:website|browser|google|https?:)|(?:python|code)\s*:)/i;
    const direct = /^neural python\s*:\s*/i;
    if (direct.test(s) || code.test(s) || net.selectionRules?.parse(s)?.k) {
      const prompt = s.replace(
        /^(?:(?:can|could|would) you |(?:neural python|python|code)\s*:\s*)/i,
        "",
      );
      const draft = direct.test(s)
        ? { ...net.translate(prompt), raw: true }
        : write(prompt);
      if (!draft?.code)
        return emit(
          draft?.reason ||
            "I couldn't generate a complete draft. Can you describe a small Python function with one input and its expected output?",
          "Python writer",
        );
      const detail = draft.selection
        ? net.selectionRules.trace(draft.selection)
        : draft.trace;
      focus = {
        label: "code",
        detail,
        prompt,
        code: draft.code,
        selection: draft.selection,
      };
      const source = draft.translated
        ? draft.raw
          ? "Neural translation · raw"
          : "Neural translation"
        : draft.byte
          ? draft.selection
            ? "Rule-assisted rank"
            : "Legacy byte decoder"
          : "Python writer";
      return emit(gen("+draft"), source, {
        prompt,
        code: draft.code,
        detail,
        draft,
      });
    }
    if (notes.count) {
      if (
        /\?$/.test(q.trim()) ||
        /^(?:what|when|why|which|who|how|where|tell me|according|do you|is |does |did |can you|in the)/i.test(
          s,
        )
      ) {
        const found = readNotes(s);
        if (found) return found;
      }
    }
    if (field && /^(?:what|do you|where|which|tell me)/i.test(s))
      return emit(
        "I don't have that detail in this chat yet. What should I remember?",
        memory,
      );
    if (
      (m = s.match(
        /^(?:(?:can|could|would) you )?(?:(?:write|make|compose|draft|tell|give|create)(?: me)? (?:a |an |the )?(?:short |little |tiny |bedtime |quick )?)?(story|poem|email)(?: (?:to (.+?) )?(?:about|on|for|of|featuring|regarding) (.+))?$/i,
      ))
    ) {
      const kind = m[1].toLowerCase(),
        subject =
          m[3] ||
          {
            story: "a little fox",
            poem: "a quiet river",
            email: "our meeting",
          }[kind] ||
          "the moon";
      const slots = { subject, name: m[2] || "there" };
      if (kind === "email") return use("+mail", 0, slots, "Writing exercise");
      const id = kind === "story" ? "+story" : "+poem";
      const i = 2;
      focus = { label: id, slots, style: i };
      return emit(
        kind === "story"
          ? gen(id, 0, slots) +
              "\n\n" +
              gen(id, 1, slots) +
              "\n\n" +
              gen(id, 2, slots)
          : [0, 1, 2].map((j) => gen(id, j, slots)).join("\n"),
        "Writing exercise",
      );
    }
    if (
      (m = s.match(
        /^(?:.*?\bideas? (?:for|about|on)|brainstorm(?: ideas for)?) (.+)$/i,
      ))
    )
      return use("+ideas", 0, { subject: m[1] }, "Writing exercise");
    if (
      (m = s.match(/^(?:my goal is to|i want to|how can i|help me) (.+)$/i)) &&
      /^(?:learn|improve|finish|practice|start|develop|build|become|study|master|organize)\b/i.test(
        m[1],
      )
    )
      return use("+goal", 0, { subject: "to " + m[1] });
    if (
      (m = s.match(
        /^(?:quiz me|test me|ask me a question)(?: (?:about|on) (.+))?$/i,
      ))
    ) {
      const subject =
        m[1] ||
        (focus?.style !== undefined && !/^[@+]/.test(focus.label)
          ? focus.label
          : null);
      if (subject) return use("+quiz", 0, { subject });
    }
    const current = focus,
      relate = ask
        .replace(/^(?:can|could|would) you /i, "")
        .match(
          /^(?:(?:what(?:'s| is) (?:the )?)?(?:differences? between |compare |contrast ))?(.+?) (?:vs\.?|versus|and|with|to) (.+)$/i,
        );
    if (
      relate &&
      /compare |contrast |differences? between | vs\.? | versus /i.test(ask)
    ) {
      const pair = relate.slice(1).map((x) => model.classify(x));
      if (
        pair.every(
          (t) => t.hits && t.similarity >= 0.5 && !/^[@?]/.test(t.label),
        ) &&
        pair[0].label !== pair[1].label
      ) {
        const subjects = pair.map((t) => t.label);
        focus = { label: "pair", subjects, style: 0 };
        return emit(subjects.map((l) => gen(l)).join("\n\n"), "Two concepts");
      }
      return unknown();
    }
    const example = /\b(?:examples?|analogy|illustrate)\b/i.test(ask);
    const simpler =
      /\b(?:simple terms|simply|like i(?:'m| am) (?:5|five)|eli5|plain english|simpler|simplify)\b/i.test(
        ask,
      );
    const more = /\b(?:in depth|more about|in detail|go deeper on)\b/i.test(
      ask,
    );
    const condensed = ask
      .replace(
        /^(?:(?:can|could|would) you |(?:tell|teach|show) me (?:more )?about |what (?:can you tell me|do you know|do you think) about |(?:can we|let's) talk about |(?:(?:give|show) me )?(?:an? )?(?:real[ -]life )?examples? (?:of|for) |explain (?:the concept of )?|the theory of |what about |eli5[ :]+|what(?:'s| is| are) (?:an? |the )?)+/i,
        "",
      )
      .replace(
        / (?:to me|in (?:simple terms|detail|plain english)|simply|like i(?:'m| am) (?:five|5)|with (?:an? )?examples?|please)$/i,
        "",
      );
    const full = model.classify(s.replace(/\bfavourite\b/i, "favorite"));
    const short = model.classify(condensed);
    let route = full;
    if (
      short.hits &&
      !/^[@?]/.test(short.label) &&
      short.similarity >= 0.54 &&
      short.margin >= 0.11 &&
      (short.similarity >= full.similarity - 0.04 || /^[@?]/.test(full.label))
    )
      route = short;
    // Short generic follow-ups inherit a topic. A named new subject wins.
    if (
      /^[@?]/.test(route.label) &&
      /^(?:and |what about |how about )/i.test(s) &&
      short.similarity > 0.58
    )
      route = short;
    const coverage = (t) => t.hits / Math.max(1, t.content.length);
    const strongTopic = (t) =>
      !/^[@?]/.test(t.label) &&
      t.similarity >= 0.8 &&
      t.margin >= 0.3 &&
      t.content.length <= 5 &&
      t.hits > 0;
    if (
      (route.margin < 0.12 ||
        route.similarity < 0.5 ||
        coverage(route) < 0.45) &&
      !/^(@live|@personal)$/.test(route.label)
    ) {
      const reduced = (
        condensed.toLowerCase().match(/[a-z0-9]+/g) || []
      ).filter((t) => !discourse.has(t));
      if (reduced.length && reduced.length <= 7) {
        const candidate = model.classify(reduced.join(" "));
        if (
          strongTopic(candidate) ||
          (candidate.label === route.label &&
            candidate.similarity > route.similarity &&
            candidate.margin > route.margin)
        )
          route = candidate;
      }
    }
    const enough =
      strongTopic(route) ||
      (route.similarity >= 0.49 &&
        route.margin >= 0.08 &&
        (!route.content.length || coverage(route) >= 0.45));
    const follow =
      route.label.startsWith("?") ||
      (route.label === "@yes" &&
        /^(?:please do|yes please|sure|go ahead)$/i.test(s));
    if (
      (follow && enough) ||
      /^(?:explain (?:it|that|the code|your answer)|show (?:your work|the steps)|how did you (?:get|do) that|why|another one|what next|go on|keep going|and then|make it simpler)$/i.test(
        s,
      )
    ) {
      if (route.label === "?context")
        return emit(
          history.length
            ? "Your last message was “" + history.at(-1).q + "”"
            : "This is our first turn.",
          memory,
        );
      if (!current || current.label === "unknown")
        return emit(
          "What would you like me to expand on? Give me a topic or a passage.",
          "Needs context",
        );
      if (current.label === "math" && current.detail)
        return emit(current.detail, "Calculator");
      if (current.label === "code") {
        if (example && current.selection) {
          const e = net.selectionRules.examples(current.selection)[0];
          return emit(
            "Try " +
              JSON.stringify(e.args) +
              " in Studio. The expected result is " +
              JSON.stringify(e.want) +
              ".",
            "Python writer",
          );
        }
        return emit(
          current.detail ||
            "I can draft this code, but I can't reliably explain each line. Try it with a small input and a known expected result in Studio.",
          "Python writer",
        );
      }
      if (current.label === "notes")
        return emit(notes.summary(), "Key sentences");
      if (current.label === "math")
        return emit("Try a different calculation.", "Calculator");
      if (current.label === "+capital")
        return emit(gen("+capital", 1, current.slots), "Offline reference");
      const i =
        example || route.label === "?example"
          ? 1
          : simpler || route.label === "?simple"
            ? current.style === 0
              ? 1
              : 0
            : current.label[0] === "@" || current.label[0] === "+"
              ? (current.style + 1) % 3
              : current.style === 2
                ? 1
                : 2;
      if (current.label === "pair") {
        current.style = i;
        return emit(
          current.subjects.map((l) => gen(l, i)).join("\n\n"),
          "Two concepts",
        );
      }
      if (current.label === "+story" || current.label === "+poem")
        return emit(
          "That's the end of this short piece. Give me a new subject and I can try another version.",
          "Writing exercise",
        );
      if (!/^[@+]/.test(current.label) && current.style === i && i === 1)
        return emit(
          "I've used my example for " +
            current.label +
            ". I can explain more about it, or you can give me an example of your own.",
          "SenseLab",
          { topic: current.label, style: i },
        );
      current.style = i;
      return emit(
        gen(current.label, i, current.slots),
        current.label.startsWith("+") ? "Chat context" : "SenseLab",
        /^[@+]/.test(current.label) ? {} : { topic: current.label, style: i },
      );
    }
    // A topic match alone is weak evidence for a specific time, amount or person.
    const narrow =
      /^(?:who (?:did|discovered|invented|wrote|won)|when (?:was|did|will)|how (?:far|tall|long|high|heavy|big|many|much)|what (?:is|was) the (?:distance|size|height|weight|length|date|mass|price|population))\b/i.test(
        ask,
      );
    if (
      !enough ||
      route.label === "@unknown" ||
      route.label[0] === "?" ||
      (narrow && !route.label.startsWith("@") && route.similarity < 0.82)
    )
      return unknown(
        !narrow &&
          /(?:tell me about|explain|what is|talk about|do you know about)/i.test(
            ask,
          )
          ? condensed
          : null,
      );
    if (route.label === "@personal" && name)
      return emit(gen("+name", next("+name"), { name }), memory);
    if (route.label === "@hello" && name)
      return emit(gen("+intro", next("+intro"), { name }));
    const style = route.label.startsWith("@")
      ? [
          "@identity",
          "@limits",
          "@capabilities",
          "@personal",
          "@purpose",
          "@creator",
          "@live",
        ].includes(route.label)
        ? 0
        : next(route.label)
      : example || simpler
        ? 1
        : more
          ? 2
          : 0;
    return describe(route.label, style);
  }
  function ask(q) {
    if (!q.trim() || q.length > 12000)
      throw Error("Enter a message of up to 12,000 characters.");
    const reply = answer(q.trim());
    history.push({ q: q.trim(), reply, id: ++turn });
    if (history.length > 48) history.shift();
    return reply;
  }
  return { ask, history };
}
if (typeof module !== "undefined") module.exports = createConversation;
