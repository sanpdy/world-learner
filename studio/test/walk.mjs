/** Uses the Studio as a person would, from an empty folder. `node test/walk.mjs [folder for pictures]` */

import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { chromium } from "playwright";

/** A box as a GLB file, standing on the ground, in the color of whoever it belongs to. */
function model(wide, high) {
  const corners = [0, 1, 2, 3, 4, 5, 6, 7].map((i) => [(i & 1 ? 0.5 : -0.5) * wide, i & 2 ? high : 0, (i & 4 ? 0.5 : -0.5) * wide]);
  const faces = [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]];
  const points = faces.flatMap(([a, b, c, d]) => [a, b, c, a, c, d]).flatMap((i) => corners[i]);
  const data = Buffer.from(new Float32Array(points).buffer);
  const head = {
    asset: { version: "2.0" },
    buffers: [{ byteLength: data.length }],
    bufferViews: [{ buffer: 0, byteLength: data.length }],
    accessors: [{ bufferView: 0, componentType: 5126, count: points.length / 3, type: "VEC3", min: corners[0], max: corners[7] }],
    materials: [{ name: "side" }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 }, material: 0 }] }],
    nodes: [{ mesh: 0, name: "body" }],
    scenes: [{ nodes: [0] }],
  };
  const text = Buffer.from(JSON.stringify(head));
  const padded = Buffer.concat([text, Buffer.alloc((4 - (text.length % 4)) % 4, " ")]);
  const words = (...all) => Buffer.from(new Uint32Array(all).buffer);
  return Buffer.concat([words(0x46546c67, 2, 28 + padded.length + data.length, padded.length, 0x4e4f534a), padded, words(data.length, 0x004e4942), data]);
}

const pictures = process.argv[2];
const root = mkdtempSync(join(tmpdir(), "studio-"));
const python = process.env.PYTHON?.includes("/") ? resolve(process.env.PYTHON) : (process.env.PYTHON ?? "python");
const server = spawn(python, ["-m", "worldlearner", "studio", "--no-browser", `--root=${join(root, "runs")}`], {
  cwd: root, // world folders are made here
  stdio: ["ignore", "pipe", "inherit"],
});
const address = await new Promise((found, failed) => {
  server.stdout.once("data", (text) => found(String(text).trim()));
  server.once("exit", () => failed(new Error("the server did not start")));
});

process.once("SIGTERM", () => (server.kill(), process.exit(1)));
const browser = await chromium.launch({ args: ["--enable-unsafe-swiftshader"] }).catch((error) => {
  server.kill();
  throw error;
});
const page = await browser.newPage({ viewport: { width: 1440, height: 860 } });
// Lets the page be late, as it is on a busy computer: pictures are drawn before the rest of the page follows.
await page.addInitScript(() => {
  const post = MessagePort.prototype.postMessage;
  MessagePort.prototype.postMessage = function (...all) {
    if (window.late) setTimeout(() => post.apply(this, all), window.late);
    else post.apply(this, all);
  };
});
const problems = [];
const landscape = [];
page.on("response", (answer) => /my_realm\/models\/house/.test(answer.url()) && landscape.push(answer.url()));
page.on("pageerror", (error) => problems.push(error.message));
page.on("console", (message) => message.type() === "error" && problems.push(`${message.text()} ${message.location().url}`));
const began = Date.now();
const say = (text) => console.log(`${((Date.now() - began) / 1000).toFixed(1).padStart(5)} s  ${text}`);
const picture = async (name) => pictures && (await page.screenshot({ path: join(pictures, `${name}.png`) }));
/** How bright the viewport is on average, from 0 to 255. */
const brightness = async () => {
  const shot = (await page.locator(".stage canvas").screenshot()).toString("base64");
  const other = await browser.newPage();
  const mean = await other.evaluate(async (shot) => {
    const image = new Image();
    image.src = `data:image/png;base64,${shot}`;
    await image.decode();
    const canvas = Object.assign(document.createElement("canvas"), { width: 64, height: 64 });
    const g = canvas.getContext("2d");
    g.drawImage(image, 0, 0, 64, 64);
    return g.getImageData(0, 0, 64, 64).data.reduce((sum, value, i) => (i % 4 === 3 ? sum : sum + value), 0) / (64 * 64 * 3);
  }, shot);
  await other.close();
  return mean;
};
const button = (name, exact = false) => page.getByRole("button", { name, exact });
const must = (ok, text) => {
  if (!ok) throw new Error(text);
  say(text);
};

try {
  await page.goto(address);
  await button("Start Run").waitFor();
  must(!page.url().includes("#"), "the token is gone from the address");
  await page.getByLabel("steps", { exact: true }).fill("60000");
  await page.getByLabel("checkpoint every").fill("10000");
  await picture("1-build");
  await button("Start Run").click();
  await page.getByText(/Live: one of the 8 worlds it learns in/).waitFor({ timeout: 60_000 });
  const step = async () => Number((await page.locator(".at", { hasText: "Step" }).textContent()).replace(/\D/g, ""));
  const early = await step();
  await page.waitForFunction((early) => Number(document.querySelector(".at").textContent.replace(/\D/g, "")) > early, early);
  say("it can be watched while it learns");
  await page.waitForFunction(() => document.querySelectorAll(".track s").length > 3, null, { timeout: 180_000 });
  await picture("2-train");
  await page.locator("footer", { hasText: "finished at step" }).waitFor({ timeout: 180_000 });
  await page.locator(".at", { hasText: "Checkpoint 60," }).waitFor();
  must((await button("Pause", true).count()) === 1, "training finished, and it goes on playing");

  await page.keyboard.press("[");
  await page.locator(".at", { hasText: "Checkpoint 50," }).waitFor();
  await page.keyboard.press("Space");
  const tick = () => page.getByLabel("Position in the episode").inputValue();
  await page.waitForTimeout(200);
  const before = await tick();
  await page.waitForTimeout(300);
  must((await tick()) === before, "paused");
  await page.keyboard.press(".");
  await page.waitForTimeout(100);
  must(Number(await tick()) === Number(before) + 1, "one tick forward");
  await page.keyboard.press("Space");

  await page.keyboard.press("3");
  await page.getByLabel("episodes", { exact: true }).fill("20");
  await button("Evaluate this Checkpoint").click();
  await page.locator("tbody tr").waitFor({ timeout: 60_000 });
  await button("Watch episode 1").click();
  await page.getByText(/evaluation episode 1/).waitFor();
  say("evaluated, and an episode of it is shown");
  await picture("3-evaluate");

  await page.keyboard.press("4");
  await page.getByText("pole lean").waitFor();
  await picture("4-play");

  await page.keyboard.press("2");
  await page.getByLabel("reward", { exact: true }).fill("0.5");
  await page.getByLabel("steps", { exact: true }).fill("20000");
  await button("Fork with 2 changes").click();
  await page.locator(".left .row").nth(1).waitFor({ timeout: 60_000 });
  await page.locator("footer", { hasText: "finished at step" }).waitFor({ timeout: 60_000 });
  await button(/^Compare/).first().click();
  await page.waitForTimeout(1500);
  say("forked, trained and compared");
  await picture("5-fork");

  await button("Run", true).click();
  await page.getByRole("menuitem", { name: "New Run" }).waitFor();
  await picture("6-menu");
  await page.keyboard.press("Escape");
  await page.keyboard.press("Control+k");
  await page.getByRole("combobox", { name: "Type a command" }).fill("speed 2");
  await page.keyboard.press("Enter");
  await button("2×", true).waitFor();
  say("a command from the palette works");

  await page.keyboard.press("w");
  await page.getByPlaceholder("my_world").fill("meteors");
  await picture("7-new-world");
  await button("Make it").click();
  await page.getByText("meteors as it is now, played at random").waitFor({ timeout: 30_000 });
  await page.getByText(/No problems found/).waitFor({ timeout: 30_000 });
  say("a new world plays before it is trained");
  must((await page.locator(".left .row").count()) === 0, "it does not show the Runs of other worlds");
  await picture("8-world");
  await page.getByLabel("steps", { exact: true }).fill("400000");
  await button("Start Run").click();
  await page.locator(".left .row", { hasText: "meteors" }).waitFor({ timeout: 60_000 });
  await page.locator("footer", { hasText: /meteors.*finished at step/ }).waitFor({ timeout: 90_000 });
  await page.waitForTimeout(2500);
  await picture("9-world-trained");
  await page.keyboard.press("1");
  await page.getByText(/meteors as it is now, played by meteors from step 4/).waitFor({ timeout: 30_000 });
  say("the trained agent plays the world");
  const code = join(root, "meteors", "world.py");
  const written = readFileSync(code, "utf8");
  const edit = async (from, to, sign) => {
    must(written.includes(from), `editing: ${from}`);
    const start = Date.now();
    writeFileSync(code, written.replace(from, to));
    await page.getByText(sign).first().waitFor({ timeout: 30_000 });
    say(`  shown after ${Date.now() - start} ms`);
  };
  await edit('("gem", "hit", "closer")', '("gem", "hit", "nearer")', /'closer', 'gem', 'hit'.*nearer/);
  await picture("10-mistake");
  await edit("HEARTS = 3", "HEARTS = 5", /No problems found/);
  await page.getByLabel("gravity").fill("6");
  await page.waitForTimeout(3000);
  await picture("11-tried");
  // Several values in one setting are an experiment.
  await page.getByLabel("gravity").fill("25");
  await page.getByLabel("steps", { exact: true }).fill("40000");
  await page.getByLabel("rate", { exact: true }).fill("0.001, 0.0003");
  await button("Try all, 2 Runs").click();
  const tries = page.getByRole("region", { name: "Experiment" });
  await tries.getByText("2 Runs", { exact: true }).waitFor({ timeout: 90_000 });
  must((await tries.locator("tbody tr").count()) === 2, "each value has a row");
  await tries.getByText(/One seed each/).waitFor();
  await tries.locator("tbody tr").first().click();
  await page.getByRole("region", { name: "What happens in an episode" }).waitFor();
  await picture("11-experiment");
  say("an experiment ranks two values");
  await page.evaluate("document.activeElement.blur()");
  await page.keyboard.press("a");
  await page.getByText(/^claude mcp add worldlearner -- .* mcp /).waitFor();
  await page.keyboard.press("Escape");
  await page.keyboard.press("1");
  await page.locator("header").click({ position: { x: 400, y: 10 } });
  await page.evaluate("document.activeElement.blur()");

  for (const template of ["crates", "duel", "minichess", "realm", "sumo", "village", "walker"]) {
    await page.keyboard.press("w");
    await page.getByPlaceholder("my_world").fill(`my_${template}`);
    await page.getByLabel("start from").selectOption(template);
    await button("Make it").click();
    await page.getByText(new RegExp(`my_${template} as it is now, played (at random|by its own)`)).waitFor({ timeout: 60_000 });
    // The largest world takes the longest, so it is made smaller and its episodes shorter.
    if (template === "realm") {
      for (const [name, value] of Object.entries({ minutes: 0.5, columns: 48, rows: 32, people: 60 })) {
        await page.getByLabel(name, { exact: true }).fill(String(value));
      }
    }
    await page.getByText(/No problems found/).waitFor({ timeout: 300_000 });
    await page.waitForTimeout(500);
    await picture(`12-${template}`);
    await page.evaluate("document.activeElement.blur()");
    say(`the template ${template} plays`);
  }

  // Somebody adds models of their own: a village wears them, and a map becomes a landscape.
  await page.locator("header select").selectOption({ label: "my_village" });
  await page.getByText(/my_village as it is now/).waitFor({ timeout: 60_000 });
  await page.getByLabel("GLB files").setInputFiles([
    { name: "person.glb", mimeType: "model/gltf-binary", buffer: model(0.5, 1.7) },
    { name: "house.glb", mimeType: "model/gltf-binary", buffer: model(3, 3) },
  ]);
  await page.getByLabel("look of farmer").locator("option", { hasText: "person (default)" }).waitFor({ state: "attached" });
  await page.getByLabel("look of woodcutter").selectOption("house");
  await page.getByLabel("size of woodcutter").fill("0.5");
  await page.getByLabel("size of woodcutter").press("Enter");
  await page.waitForTimeout(1000);
  await picture("12-models");
  await page.getByLabel("GLB files").setInputFiles({ name: "bad.glb", mimeType: "model/gltf-binary", buffer: Buffer.from("nothing") });
  await page.getByText(/not a GLB file/).waitFor();
  problems.splice(0, problems.length, ...problems.filter((text) => !text.includes("/api/models/bad"))); // that one was meant
  await page.evaluate("document.activeElement.blur()");
  await page.keyboard.press("m");
  await page.keyboard.press("m");
  say("a village wears models that were just added");

  // It gets dark on a map, unless somebody does not want that. Paused, so that it takes no time to draw.
  await page.keyboard.press("Space");
  await page.locator("header select").selectOption({ label: "my_realm" });
  await page.getByText(/my_realm as it is now/).waitFor({ timeout: 60_000 });
  await page.waitForTimeout(1500);
  await page.getByLabel("Position in the episode").fill("345");
  await page.evaluate("document.activeElement.blur()");
  await page.waitForTimeout(700);
  const night = await brightness();
  await picture("12-night");
  await page.keyboard.press("t");
  await page.waitForTimeout(700);
  const day = await brightness();
  must(day > 1.3 * night, `a map is darker at night: ${night.toFixed(0)} and ${day.toFixed(0)}`);
  await page.keyboard.press("t");
  await page.keyboard.press("Space");

  // A world that goes on, and that can be changed.
  await page.getByLabel("kingdoms", { exact: true }).fill("40");
  await page.getByRole("alert").filter({ hasText: "1 to 12" }).waitFor();
  must(await button("Start Run").isDisabled(), "what the world does not allow cannot be started");
  await page.getByLabel("kingdoms", { exact: true }).fill("4");
  await page.keyboard.press("Escape");
  await page.getByRole("tab", { name: "Play" }).click();
  await button("Play live").click();
  await button("meteor", true).waitFor({ timeout: 60_000 });
  await page.locator(".sides tbody tr").first().click();
  await page.getByLabel("Selected").getByText("ruled by").waitFor();
  // From a kingdom to whoever rules it, whose life has a story.
  const ruler = page.locator(".about .tie").first();
  const name = (await ruler.innerText()).trim();
  await ruler.click();
  await page.getByLabel("Selected").getByRole("heading", { name }).waitFor();
  await page.getByLabel("Selected").getByText("loved", { exact: true }).waitFor();
  await page.getByRole("button", { name: "Follow", exact: true }).click();
  say(`somebody is found and followed: ${name}`);
  // Parents, partners or children of somebody, and then their family in turn. Some have nobody yet.
  await page.evaluate("document.activeElement.blur()");
  await page.keyboard.press("g");
  const cards = page.getByLabel("Family tree", { exact: true }).locator(".card");
  await cards.first().waitFor();
  must((await cards.first().innerText()).includes(name), "the tree is about whoever was picked");
  if ((await cards.count()) > 1) {
    const relative = (await cards.nth(1).locator("b").innerText()).replace("♛", "").trim();
    await cards.nth(1).click();
    await page.getByLabel("Selected").getByRole("heading", { name: relative }).waitFor();
    await page.locator('.card[aria-pressed="true"]', { hasText: relative }).waitFor();
  }
  await page.waitForTimeout(400);
  await picture("12-family");
  await page.keyboard.press("h");
  await page.locator(".reigns tbody tr").nth(3).waitFor();
  await page.locator(".spread canvas").hover();
  await page.locator(".told-then").waitFor();
  await picture("12-ages");
  await page.keyboard.press("Escape");
  await page.locator(".history").waitFor({ state: "detached" });
  say("families and kingdoms have a past");
  const map = await page.locator(".stage canvas").boundingBox();
  await button("meteor", true).click();
  await page.mouse.click(map.x + map.width / 2, map.y + map.height / 2);
  await button("wars", true).click();
  await page.locator('.tool[aria-label="wars"][aria-pressed="false"]').waitFor({ timeout: 60_000 });
  await page.waitForTimeout(500);
  await picture("12-live");
  must(landscape.length > 0, "the map asks for its models");
  say("a world goes on live and can be changed");

  // Whoever leaves can come back to the same people and what they lived through.
  const keeps = page.getByLabel("Saved worlds").locator(".keep");
  await page.keyboard.press("s");
  await page.getByText("Saving the world").waitFor({ state: "detached" });
  // What somebody did since then is worth keeping, however short it was.
  await button("rain", true).click();
  await page.mouse.click(map.x + map.width / 2, map.y + map.height / 2);
  await page.waitForTimeout(1000);
  const told = await page.locator(".columns.live .told").last().innerText();
  await button("End this world").click();
  await button("Play live").waitFor();
  await keeps.nth(1).waitFor(); // the one that was saved, and the one that was left
  must((await keeps.first().innerText()).includes("when you left"), "a world that was left is saved");
  await keeps.first().locator("img").waitFor();
  await picture("12-saved");
  await keeps.first().locator(".go").click();
  await page.locator(".columns.live .told", { hasText: told.split("\n").at(-1) }).first().waitFor({ timeout: 60_000 });
  must(!(await page.locator(".hud").innerText()).match(/tick [0-3],/), "it goes on where it was");
  await page.keyboard.press("h");
  await page.locator(".reigns tbody tr").nth(3).waitFor();
  must((await page.locator(".reigns tbody td").first().innerText()) === "0:00", "and remembers how it began");
  await page.keyboard.press("Escape");
  await button("End this world").click();
  await keeps.last().hover();
  const many = await keeps.count();
  await keeps.last().getByRole("button", { name: "Delete" }).click();
  await keeps.last().getByRole("button", { name: "Really delete" }).click();
  await page.waitForFunction((count) => document.querySelectorAll(".keep").length === count - 1, many);
  await page.keyboard.press("1");
  say("a world is saved, left, and goes on later");

  // Two that learned nothing yet are enough to see that everything about opponents works.
  await page.locator("label", { has: page.getByText("world", { exact: true }) }).locator("select").selectOption("my_duel");
  await page.getByText(/my_duel as it is now, played by its own expert/).waitFor({ timeout: 60_000 });
  await page.getByLabel("steps", { exact: true }).fill("3000");
  await page.getByLabel("worlds", { exact: true }).fill("16");
  await page.getByLabel("seconds", { exact: true }).fill("5");
  await button("Start Run").click();
  await page.locator("footer", { hasText: /my-duel.*finished at step/ }).waitFor({ timeout: 90_000 });
  await page.getByText("Won against the expert (1 is always)").waitFor();
  await page.keyboard.press("3");
  await page.getByLabel("opponent").selectOption({ label: "the expert" });
  await page.getByLabel("episodes", { exact: true }).fill("20");
  await button("Evaluate this Checkpoint").click();
  await page.locator("td", { hasText: /^expert$/ }).waitFor({ timeout: 60_000 });
  await button("Rate all").click();
  await page.getByText(/Ratings in my_duel/).waitFor({ timeout: 90_000 });
  await page.locator("header").click({ position: { x: 400, y: 10 } });
  await page.keyboard.press("d");
  await page.waitForTimeout(500);
  await picture("13-duel");
  await page.keyboard.press("d");
  say("agents play against others and are rated");

  const world = page.locator("header select");
  await page.keyboard.press("1");
  await page.evaluate(() => (window.late = 60));
  for (const name of ["my_duel", "my_village", "my_walker", "my_duel", "my_village", "my_walker", "my_duel", "my_village"]) {
    await world.selectOption({ label: name });
    await page.getByText(`${name} as it is now, played`).waitFor({ timeout: 60_000 });
  }
  await page.evaluate(() => (window.late = 0));
  must(!problems.some((text) => /undefined/.test(text)), `worlds are switched while the page is late ${problems.join("\n")}`);
  await world.selectOption({ label: "All worlds" });
  await page.locator(".left h3", { hasText: "my_duel" }).waitFor();
  await picture("14-all-worlds");
  await page.locator(".left h3 button", { hasText: "meteors" }).click();
  must((await world.inputValue()) === "meteors", "the Runs of all worlds are shown by world");
  // The oldest: the Runs of the experiment were trained after the edit.
  await page.locator(".left .row", { hasText: "meteors" }).last().click();
  await page.keyboard.press("2");
  await page.getByText("edited since").waitFor();
  say("the Run says that its world has changed");
  await page.getByLabel("rate", { exact: true }).fill("fast");
  await button("Fork with 1 change").click();
  await page.getByText(/rate must be float/).waitFor({ timeout: 60_000 });
  say("a mistake is explained");

  server.kill();
  await page.getByText("The Studio server is not answering").waitFor({ timeout: 10_000 });
  say("a lost server is noticed");
  const unexpected = problems.filter((p) => !/409|ERR_CONNECTION|Failed to fetch/.test(p));
  must(!unexpected.length, `no errors in the page ${unexpected.join("\n")}`);
} catch (error) {
  await picture("failed");
  console.error(error, problems);
  // So that it can be read on GitHub without opening the log.
  if (process.env.GITHUB_ACTIONS) console.log(`::error::${String(error).replace(/\s+/g, " ").slice(0, 600)}`);
  process.exitCode = 1;
} finally {
  await browser.close();
  server.kill();
  rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
}
