// Views share one writer. The conversation itself exists only in this tab.
function mountChat30(net, write, openDraft) {
  const $ = (id) => document.getElementById(id),
    box = $("chatMessage"),
    log = $("chatLog"),
    steps = $("chatSteps"),
    scroller = $("chatScroll");
  let chat = null;
  function sync() {
    const active = location.hash === "#chat";
    $("chatView").hidden = !active;
    $("pythonView").hidden = active;
    $("chatTab").setAttribute("aria-pressed", String(active));
    $("pythonTab").setAttribute("aria-pressed", String(!active));
    document.body.classList.toggle("talking", active);
    document.title = "SenseLab 30 · " + (active ? "Chat" : "Python studio");
    if (active) fit();
    window.scrollTo(0, 0);
  }
  $("pythonTab").onclick = () => {
    location.hash = "python";
  };
  $("chatTab").onclick = () => {
    location.hash = "chat";
  };
  window.addEventListener("hashchange", sync);
  $("chatAbout").onclick = () => {
    $("chatInfo").hidden = !$("chatInfo").hidden;
    $("chatAbout").setAttribute("aria-expanded", String(!$("chatInfo").hidden));
  };
  function node(parent, tag, text, style) {
    const e = document.createElement(tag);
    if (text) e.textContent = text;
    if (style) e.className = style;
    parent.append(e);
    return e;
  }
  function button(parent, label, action) {
    const b = node(parent, "button", label);
    b.type = "button";
    b.onclick = action;
    return b;
  }
  function copier(parent, text, label) {
    const b = button(parent, label, async () => {
      try {
        await navigator.clipboard.writeText(text);
        b.textContent = "Copied";
      } catch {
        b.textContent = "Select to copy";
      }
      setTimeout(() => (b.textContent = label), 1400);
    });
  }
  function fit() {
    box.style.height = "auto";
    box.style.height = box.scrollHeight + "px";
    $("chatSend").disabled = !box.value.trim();
  }
  function notice(text = "") {
    $("chatNotice").textContent = text;
    $("chatNotice").hidden = !text;
  }
  function reset() {
    chat = null;
    log.replaceChildren();
    steps.replaceChildren();
    $("chatWelcome").hidden = false;
    box.value = "";
    $("chatFile").value = "";
    fit();
    notice();
    scroller.scrollTop = 0;
    box.focus();
  }
  $("chatNew").onclick = reset;
  function render(q, r) {
    $("chatWelcome").hidden = true;
    const mine = node(log, "article", null, "mine");
    mine.setAttribute("aria-label", "You");
    node(mine, "div", q, "said");
    const article = node(log, "article", null, "theirs");
    article.setAttribute("aria-label", "SenseLab");
    const head = node(article, "div", "SenseLab", "answerHead");
    if (r.source !== "SenseLab") node(head, "small", r.source);
    copier(head, r.text + (r.code ? "\n\n" + r.code : ""), "Copy");
    node(article, "div", r.text, "said");
    if (r.code) {
      node(node(article, "pre"), "code", r.code.trimEnd());
      const row = node(article, "div", null, "chat-row");
      button(row, "Open in Python studio", () => {
        if (openDraft(r.prompt, r.draft)) location.hash = "python";
      });
      copier(row, r.code, "Copy Python");
    }
    if (r.evidence) {
      const d = node(article, "details");
      node(d, "summary", "Source sentence");
      node(d, "div", r.evidence);
    }
    if (r.detail && r.detail !== r.text) {
      const d = node(article, "details");
      node(d, "summary", r.code ? "Draft details" : "Show calculation");
      node(d, "div", r.detail);
    }
    while (log.children.length > 96) {
      log.firstChild.remove();
      log.firstChild.remove();
    }
    steps.replaceChildren();
    const options = r.code
      ? []
      : r.source === "Needs context"
        ? ["Add context"]
        : r.source === "From your notes" ||
            r.source === "Key sentences" ||
            /^(?:notes|read|passage|context):/i.test(q)
          ? ["Summarize the text"]
          : r.source === "Chat memory" && /\bmy\b/i.test(q)
            ? ["What do you remember about me?"]
            : r.source === "Calculator" && r.detail
              ? ["Double that", "Show the steps"]
              : r.source === "SenseLab" && r.topic
                ? [
                    ...(r.style === 1 ? [] : ["Give me an example"]),
                    ...(r.style === 2 ? [] : ["Go deeper"]),
                    "Quiz me",
                  ]
                : [];
    for (const s of options)
      button(steps, s, () => {
        if (s === "Add context") {
          box.value = "Notes: " + box.value;
          fit();
          box.focus();
        } else send(s);
      });
    // For long replies keep the beginning in view.
    scroller.scrollTop = scroller.scrollHeight;
    if (article.offsetHeight > scroller.clientHeight)
      scroller.scrollTop +=
        article.getBoundingClientRect().top -
        scroller.getBoundingClientRect().top;
  }
  function send(input) {
    const q = input.trim();
    if (!q) return;
    notice();
    try {
      chat ??= createConversation(net, write);
      const reply = chat.ask(q);
      if (input === box.value) box.value = "";
      fit();
      render(q, reply);
    } catch (e) {
      notice(
        e.message || "I couldn't finish that reply. Try a shorter message.",
      );
    }
    box.focus({ preventScroll: true });
  }
  box.oninput = fit;
  $("chatForm").onsubmit = (e) => {
    e.preventDefault();
    send(box.value);
  };
  box.onkeydown = (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      send(box.value);
    }
  };
  for (const b of document.querySelectorAll("#chatWelcome [data-start]"))
    b.onclick = () => send(b.dataset.start);
  $("chatNotes").onclick = () => $("chatFile").click();
  $("chatFile").onchange = async () => {
    const file = $("chatFile").files[0];
    if (!file) return;
    if (file.size > 48000)
      return notice("Choose a text file of up to 11,993 characters.");
    const initial = box.value;
    try {
      const t = await file.text();
      if (file !== $("chatFile").files[0]) return;
      if (!t.trim() || t.includes("\0") || t.length + 7 > box.maxLength)
        return notice(
          "Choose a nonempty text file of up to 11,993 characters.",
        );
      if (
        initial !== box.value ||
        (box.value.trim() &&
          !confirm("Replace your unsent message with the text of this file?"))
      )
        return;
      box.value = "Notes: " + t;
      notice();
      fit();
      box.focus();
    } catch {
      notice("I couldn't read the file. Try pasting the text here.");
    } finally {
      $("chatFile").value = "";
    }
  };
  sync();
}
