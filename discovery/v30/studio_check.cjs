// Optional isolated, offline browser regression. Requires Playwright and Chrome.
const { chromium } = require("playwright");
const assert = require("node:assert/strict"),
  fs = require("node:fs");
const { pathToFileURL } = require("node:url");
(async () => {
  const b = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const page = await b.newPage({ offline: true, acceptDownloads: true });
    const errors = [];
    page.on("pageerror", (e) => {
      errors.push(e.message);
      console.error(e.message);
    });
    await page.goto(
      pathToFileURL(
        require("node:path").resolve(
          process.argv[2] || "dist/SenseLab30-Studio.html",
        ),
      ).href,
    );
    page.setDefaultTimeout(22000);
    const $ = (id) => page.locator("#" + id + "29");
    const click = async (id) => $(id).click();
    const result = async () => {
      await page.locator("#result29.good,#result29.warn").waitFor();
      const msg = await $("result").innerText();
      console.log(msg.slice(0, 155));
      return msg;
    };
    const download = async (id) => {
      const [d] = await Promise.all([page.waitForEvent("download"), click(id)]);
      return fs.readFileSync(await d.path(), "utf8");
    };
    async function write(q) {
      await $("request").fill(q);
      await click("write");
    }
    await click("load");
    await write("write a loop that terminates at 10, loop should print 1 - 10");
    assert((await result()).endsWith("1\n2\n3\n4\n5\n6\n7\n8\n9\n10"));
    await $("code").fill("for i in range(1, 10):\n    print(i)");
    await click("test");
    assert((await result()).includes("differs"));
    await click("fix");
    assert((await result()).includes("Repaired"));
    const ranked = "Find the second largest unique number without sorting";
    await write(ranked);
    const generated = await $("code").inputValue();
    assert(generated.includes("return min(best)"));
    assert.match(await $("origin").innerText(), /Neural translation/i);
    await $("overlap").waitFor();
    assert.match(await $("overlap").innerText(), /Exact match/);
    assert(!/\b(?:sort|sorted)\b/.test(generated));
    assert.equal(await $("args").inputValue(), "[[9,9,4,7,7,-1]]");
    assert.equal(await $("want").inputValue(), "7");
    await click("test");
    const passed = await result();
    assert(
      passed.includes("Test passed · 7") &&
        passed.includes("5 rank checks passed"),
    );
    await $("code").fill("def solve(data):\n    return sorted(set(data))[-2]");
    assert(await $("overlap").isHidden());
    await click("test");
    assert((await result()).includes("excludes sorting"));
    assert(await $("remember").isDisabled());
    await click("fix");
    assert((await result()).includes("rank checks passed"));
    assert.equal(await $("code").inputValue(), generated);
    await $("code").fill("def solve(data):\n    return 7");
    await click("test");
    assert((await result()).includes("Rank check"));
    assert(await $("remember").isDisabled());
    await $("mode").selectOption("byte");
    await click("write");
    assert.match(await $("code").inputValue(), /return second/);
    assert.match(await $("origin").innerText(), /Rule-assisted rank/i);
    await $("args").fill("[[-8,-2,-2,-3]]");
    await $("want").fill("-3");
    await click("test");
    assert((await result()).includes("Test passed · -3"));
    for (const chip of ["Filtered rank", "Odd squares"]) {
      await page.getByText(chip, { exact: true }).click();
      await click("write");
      assert.equal(await $("mode").inputValue(), "translate");
      assert.match(await $("origin").innerText(), /Neural translation · raw/i);
      if (chip === "Filtered rank") {
        await $("overlap").waitFor();
        assert.match(await $("overlap").innerText(), /No match among/);
      }
      assert(await $("fix").isHidden());
      assert(await $("lesson").isHidden());
      await click("test");
      assert((await result()).includes("Test passed"));
    }
    await write("sum the even numbers greater than 71");
    await $("overlap").waitFor();
    assert.match(await $("overlap").innerText(), /when numbers are ignored/);
    await write("print hello world");
    assert.match(await $("info").innerText(), /declined/);
    await $("mode").selectOption("auto");
    await write("Select the k-th smallest including duplicates");
    await $("args").fill("[[4,1,4,2,2],3]");
    await $("want").fill("2");
    await click("test");
    assert((await result()).includes("Test passed · 2"));
    await page.getByText("Word counts", { exact: true }).click();
    await click("write");
    assert.equal(
      await $("origin")
        .innerText()
        .then((x) => x.toLowerCase()),
      "legacy byte decoder",
    );
    await click("test");
    assert((await result()).includes("Test passed"));
    await page.getByText("Nested lists", { exact: true }).click();
    await click("write");
    await click("test");
    assert((await result()).includes("Test passed"));
    await write("flatten nested lists recursively then sum the list");
    await $("args").fill("[[[3],2,[[6,-4]]]]");
    await $("want").fill("7");
    await click("test");
    assert((await result()).includes("Test passed"));
    await page.locator("#examplePanel29 summary").click();
    await click("numbers");
    await click("synthesize");
    assert((await result()).includes("Independent check passed"));
    await $("autoLearn").check();
    await click("chain");
    await click("synthesize");
    assert((await result()).includes("4 generated cross-checks passed"));
    await page
      .getByText("Learned and saved locally.", { exact: true })
      .waitFor();
    assert((await download("js")).includes("Math.abs"));
    assert((await download("cli")).includes("json.load"));
    assert((await download("class")).includes("class Solution"));
    await page.reload();
    await page.getByText("Recall", { exact: true }).click();
    assert((await $("code").inputValue()).includes("dict.fromkeys"));
    await write("Sort distinct magnitudes then sum the list");
    await $("args").fill("[[-5,5,1,2]]");
    await $("want").fill("8");
    await click("test");
    assert((await result()).includes("Test passed"));
    await page.locator("#examplePanel29 summary").click();
    await click("strings");
    await click("synthesize");
    assert((await result()).includes("Independent check passed"));
    await $("sampleName").fill("Unseen signed values");
    await $("samples").fill("[[0],0]\n[[1],1]\n[[2],2]");
    await click("synthesize");
    await $("ambiguity").waitFor();
    assert((await $("question").innerText()).includes("[-1]"));
    await $("clarify").fill("1");
    await click("confirm");
    assert((await result()).includes("Independent check failed"));
    await $("samples").fill("[[0],0]\n[[1],1]\n[[2],2]\n[[-4],4]");
    await click("synthesize");
    assert((await result()).includes("Independent check failed"));
    assert(await $("remember").isDisabled());
    await click("retry");
    assert((await result()).includes("4 tests passed"));
    await page.locator("#context29 summary").click();
    const text =
      'def greet(name):\n    return \'hi \'+name\n\ndef magnitude(a):\n    """Absolute value of a signed number."""\n    return None\n';
    await $("source").setInputFiles({
      name: "demo.py",
      mimeType: "text/plain",
      buffer: Buffer.from(text),
    });
    await $("matches").waitFor();
    await $("query").fill("absolute value");
    assert.equal(await $("symbols").inputValue(), "1");
    assert((await download("patch")).includes("return solve(a)"));
    await click("call");
    assert((await $("code").inputValue()).includes("demo.magnitude(a)"));
    await click("standard");
    await $("query").fill("square root");
    assert(
      (await $("symbols").locator("option:checked").innerText()).includes(
        "math.sqrt",
      ),
    );
    await click("call");
    assert((await $("code").inputValue()).includes("math.sqrt(x)"));
    await page.getByText("Forget", { exact: true }).click();
    await page
      .locator("#library29 button")
      .first()
      .waitFor({ state: "detached" });
    assert.deepEqual(errors, []);
    console.log(
      "Offline UI, independent checks, retry, persistence, transfer, JS, CLI, class and file tools passed",
    );
  } finally {
    await b.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
