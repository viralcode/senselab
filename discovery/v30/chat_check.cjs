// Exercise the actual offline HTML, including the existing Python writer.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const { resolve, join } = require("node:path");
const { pathToFileURL } = require("node:url");
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const page = await browser.newPage({
      offline: true,
      viewport: { width: 1150, height: 810 },
    });
    page.setDefaultTimeout(6000);
    const errors = [],
      network = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("request", (r) => {
      if (/^https?:/.test(r.url())) network.push(r.url());
    });
    const url = pathToFileURL(
      resolve(process.argv[2] || "dist/SenseLab30-Studio.html"),
    ).href;
    const snap = async (name) => {
      if (process.argv[3])
        await page.screenshot({ path: join(process.argv[3], name + ".png") });
    };
    const $ = (s) => page.locator(s);
    const msg = $("#chatMessage");
    const bot = $(".theirs .said");
    const send = async (q, expect) => {
      const n = await bot.count();
      await msg.fill(q);
      await msg.press("Enter");
      assert.equal(
        await bot.count(),
        n + 1,
        await $("#chatNotice").textContent(),
      );
      const response = await bot.last().innerText();
      assert.match(response, expect, q + " → " + response);
    };
    await page.goto(url + "#chat");
    await $("#chatWelcome").waitFor();
    await snap("chat-empty");
    assert(await $("#pythonView").isHidden());
    await page.locator("#chatWelcome button").first().click();
    assert.match(await bot.last().innerText(), /neural network/i);
    await page.locator("#chatSteps button").first().click();
    assert.match(await bot.last().innerText(), /digit/);
    await snap("chat-answers");
    await send("Go deeper", /Backpropagation/);
    await send("What about gravity?", /Earth/);
    await send("Call me Alex", /Alex/);
    await $("#pythonTab").click();
    await $("#request29").fill("Keep my unsent Python request");
    await $("#chatTab").click();
    await send("Who am I?", /Alex/);
    await send("What is 23 * 5?", /^115$/);
    await send("Divide that by 5", /^23$/);
    await send("How did you get that?", /115 \/ 5/);
    await $("#chatFile").setInputFiles({
      name: "sample.txt",
      mimeType: "text/plain",
      buffer: Buffer.from(
        "The comet exhibit opens on Friday. The curator is Mira.",
      ),
    });
    await page.waitForFunction(() =>
      document.getElementById("chatMessage").value.includes("The comet"),
    );
    assert.match(await msg.inputValue(), /The comet/);
    await $("#chatSend").click();
    await send("Who is the curator?", /Mira/);
    await send(
      "Remember that my pet is <img src=x onerror=alert(1)>",
      /chat|updated|use that/,
    );
    await send("What is my pet?", /<img/);
    assert.equal(await $("#chatLog img").count(), 0);
    await $("#pythonTab").click();
    assert.equal(
      await $("#request29").inputValue(),
      "Keep my unsent Python request",
    );
    await $("#chatTab").click();
    await send(
      "Find the second largest unique number without sorting",
      /draft|Python/,
    );
    assert.match(
      await $("#chatLog code").last().textContent(),
      /return min\(best\)/,
    );
    await page
      .getByRole("button", { name: "Open in Python studio" })
      .last()
      .click();
    await $("#code29").waitFor();
    assert.match(await $("#code29").inputValue(), /return min\(best\)/);
    assert.equal(await $("#args29").inputValue(), "[[9,9,4,7,7,-1]]");
    await $("#chatTab").click();
    await send(
      "Notes: The prototype powered 24 sensors for twelve hours. How many sensors did the prototype power?",
      /answer is 24/,
    );
    await send(
      "Neural Python: Sum the squares of positive odd numbers",
      /draft|Python/,
    );
    assert.match(
      await $("#chatLog code").last().textContent(),
      /x > 0 and x % 2 != 0/,
    );
    await page
      .getByRole("button", { name: "Open in Python studio" })
      .last()
      .click();
    assert.equal(await $("#mode29").inputValue(), "translate");
    await $("#chatTab").click();
    await $("#chatNew").click();
    assert.equal(await bot.count(), 0);
    assert(await $("#chatWelcome").isVisible());
    await page.setViewportSize({ width: 375, height: 740 });
    await snap("chat-mobile");
    await send("What's my name?", /don't know|tell me your name/i);
    await send("What is recursion?", /Recursion/);
    await send("Give me an example", /folder/);
    await msg.fill("line one");
    await msg.press("Shift+Enter");
    assert.equal(await msg.inputValue(), "line one\n");
    assert(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    );
    await snap("chat-mobile-replies");
    await msg.fill("");
    await send("My name is Eliza", /Eliza/);
    await page.reload();
    await $("#chatWelcome").waitFor();
    assert.equal(await bot.count(), 0);
    assert.equal(await msg.inputValue(), "");
    assert.deepEqual(network, []);
    assert.deepEqual(errors, []);
    console.log(
      "Offline chat, follow-ups, arithmetic, memory, file reading, literal rendering, Python handoff, reset, reload and mobile layout passed. HTTP requests:",
      network.length,
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
