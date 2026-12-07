"use strict";

const assert = require("node:assert/strict");
const { chromium, devices } = require("playwright");

const base = process.env.HANABI_URL || "http://127.0.0.1:8787/play/hanabi/";
const button = (page, name) => page.getByRole("button", { name, exact: true });
const text = (page, selector) => page.locator(selector).textContent();
const waitTurn = (page, label) => page.waitForFunction(
  (label) => document.querySelector("#turn").textContent === label, label);
const waitMoves = (page, count) => page.waitForFunction(
  (count) => document.querySelectorAll("#history li").length === count, count);

async function state(page, code) {
  const response = await page.request.get(new URL(`api/rooms/${code}`, page.url()).href);
  assert.equal(response.status(), 200);
  return response.json();
}

function inspect(snapshot, seat) {
  assert.equal(snapshot.seat, seat);
  assert.equal(snapshot.game.seat, seat);
  const wire = JSON.stringify(snapshot);
  assert.doesNotMatch(wire, /"(draw_order|seed|token|seats|training_hand)"\s*:/);
  for (const card of snapshot.game.hand) {
    assert.deepEqual(Object.keys(card).sort(), ["colors", "ranks"]);
  }
}

async function checkClueBacks(page, pressed) {
  const partner = page.locator("#partner");
  assert.equal(await partner.locator(".card-back").count(), pressed ? 5 : 0);
  assert.equal(await partner.locator(".card-corner").count(), pressed ? 0 : 5);
  assert.equal(await page.locator("#hand .card-back").count(), 5);
  if (pressed) {
    assert.equal(await partner.locator(".card[data-color], .card-last-copy, .card-unusable").count(), 0);
    assert.equal(await page.locator("#clue-choices button").count(), 0);
  }
}

async function main() {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_EXECUTABLE, chromiumSandbox: true });
  try {
    const host = await browser.newPage();
    const guest = await browser.newPage({ ...devices["iPhone 13"], defaultBrowserType: "chromium" });
    const observer = await browser.newPage();
    const errors = [];
    for (const page of [host, guest, observer]) {
      page.setDefaultTimeout(12000);
      page.on("pageerror", (error) => errors.push(error.message));
    }
    await host.goto(base);
    await button(host, "Create room").click();
    await host.locator("#waiting-room").waitFor();
    const code = await text(host, "#invite-code");
    const invite = await host.locator("#invite-link").inputValue();
    assert.equal(new URL(invite).search, `?room=${code}`);
    assert.equal((await state(host, code)).game, null);

    await guest.goto(invite);
    await guest.locator("#join-seat:enabled").waitFor();
    assert.equal(await guest.locator("#room-code").inputValue(), code);
    assert.equal((await state(host, code)).status, "waiting");
    await button(guest, "Join room").click();
    await Promise.all([host.locator("#table").waitFor(), guest.locator("#table").waitFor()]);
    await waitTurn(host, "Your turn");
    await waitTurn(guest, "Teammate’s turn");
    inspect(await state(host, code), 0);
    inspect(await state(guest, code), 1);
    assert.equal(await guest.locator("#hand .card-back").count(), 5);

    await observer.goto(invite);
    await button(observer, "Join room").click();
    await observer.locator("#error").waitFor();
    assert.equal(await observer.locator("#table").isVisible(), false);
    const sockets = [];
    guest.on("websocket", (socket) => sockets.push(new URL(socket.url()).pathname));
    await guest.reload();
    await guest.locator("#table").waitFor();
    assert.equal((await state(guest, code)).seat, 1);
    const tableTitle = guest.getByRole("heading", { name: "Fireworks" });
    assert.equal(await tableTitle.evaluate((title) => title === document.activeElement), true);
    assert.equal(await tableTitle.evaluate((title) => getComputedStyle(title).outlineStyle), "none");
    await guest.keyboard.press("Tab");
    await guest.keyboard.press("Tab");
    assert.equal(await guest.locator("#hand button:focus-visible").count(), 1);
    assert.equal(await guest.locator(":focus").evaluate((card) => getComputedStyle(card).outlineStyle), "solid");

    await host.locator('#clue-choices button:not(.empty-clue)').first().click();
    await host.locator("#send-clue").click();
    await waitTurn(guest, "Your turn");
    assert.match(await text(guest, "#incoming-clue"), /^Teammate clued /);
    await button(guest, "Give a clue").click();
    await guest.locator('#clue-choices button:not(.empty-clue)').first().click();
    await guest.locator("#send-clue").click();
    await waitTurn(host, "Your turn");
    assert.match(await text(host, "#incoming-clue"), /^Teammate clued /);
    assert.match(await text(guest, "#history li:first-child span"), /^You clued /);
    assert.equal(await guest.locator("#clue-given").isVisible(), true);
    assert.equal(await guest.locator("#clue-received").isVisible(), true);

    await button(guest, "Review").click();
    const previousTurn = button(guest, "Previous turn");
    const nextTurn = button(guest, "Next turn");
    const scrubber = guest.getByRole("slider", { name: "Replay turn" });
    const [previousArea, sliderArea, nextArea] = await Promise.all(
      [previousTurn, scrubber, nextTurn].map((control) => control.boundingBox()));
    assert.ok(previousArea.x + previousArea.width <= sliderArea.x);
    assert.ok(sliderArea.x + sliderArea.width <= nextArea.x);
    assert.ok(previousArea.width >= 44 && nextArea.width >= 44);
    assert.equal(await nextTurn.isDisabled(), true);
    await previousTurn.click();
    await guest.waitForFunction(() => document.getElementById("replay-position").textContent === "Turn 1 of 2");
    assert.match(await text(guest, "#replay-event"), /^Teammate clued /);
    assert.ok(await guest.locator("#replay-hand .clue-match").count() > 0);
    assert.equal(await guest.locator("#replay-hand .card-back").count(), 5);
    assert.equal(await guest.locator("#replay-reveal").isVisible(), false);
    assert.equal(await guest.locator("#replay-notes").isVisible(), false);
    await nextTurn.focus();
    await guest.keyboard.press("Enter");
    await guest.waitForFunction(() => document.getElementById("replay-position").textContent === "Turn 2 of 2");
    assert.equal(await guest.locator(":focus").getAttribute("id"), "replay-next-turn");
    assert.equal(await nextTurn.isDisabled(), true);
    await button(guest, "Back to table").click();
    assert.equal((await state(guest, code)).game.turn, 2);

    const guestCard = guest.locator("#partner .card").first();
    await guestCard.scrollIntoViewIfNeeded();
    const area = await guestCard.boundingBox();
    const touchscreen = await guest.context().newCDPSession(guest);
    await touchscreen.send("Input.dispatchTouchEvent", {
      type: "touchStart", touchPoints: [{ x: area.x + area.width / 2, y: area.y + area.height / 2 }],
    });
    await checkClueBacks(guest, true);
    assert.ok(await guest.locator("#partner .clue-slip").count() > 0);
    await touchscreen.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
    await checkClueBacks(guest, false);
    assert.ok(await guest.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth));
    assert.ok(sockets.some((path) => path.endsWith(`/${code}/socket`)));

    for (let turn = 2; turn < 54; turn++) {
      const actor = turn % 2 ? guest : host;
      if (await actor.locator("#outcome").isVisible()) break;
      await waitTurn(actor, "Your turn");
      const { game } = await state(actor === host ? guest : host, code);
      const unplayable = game.partner.findIndex((card) => card.rank !== game.fireworks[card.color] + 1);
      await actor.locator("#hand button").nth(Math.max(0, unplayable)).click();
      await button(actor, "Play card").click();
      await Promise.all([waitMoves(host, turn + 1), waitMoves(guest, turn + 1)]);
    }
    await Promise.all([host.locator("#outcome").waitFor(), guest.locator("#outcome").waitFor()]);
    assert.equal(await text(host, "#outcome-body"), await text(guest, "#outcome-body"));
    const roomOutcome = guest.locator("#outcome-title");
    assert.equal(await roomOutcome.evaluate((title) => title === document.activeElement), true);
    const completed = (await state(host, code)).game;
    assert.equal(completed.score, 0);
    const finalPlayer = completed.history.at(-1).player === 0 ? host : guest;
    await button(finalPlayer, "Review").click();
    const finalNote = button(finalPlayer, `Turn ${completed.turn} · Last fuse`);
    await finalNote.waitFor();
    assert.match(await text(finalPlayer, "#replay-note-impact"), /last fuse.*0/i);
    assert.match(await text(finalPlayer, "#replay-note-coach"), /The computer would/);
    await button(finalPlayer, "Previous turn").click();
    await finalPlayer.waitForFunction(() => document.querySelector("#replay-note").hidden);
    await finalNote.click();
    await finalPlayer.locator('#replay-note-turns [aria-current="step"]').waitFor();
    assert.match(await text(finalPlayer, "#replay-event"), /^You misplayed /);
    await button(finalPlayer, "See hand before move").click();
    await button(finalPlayer, "See result").waitFor();
    assert.equal(await text(finalPlayer, "#replay-position"), `Turn ${completed.turn - 1} of ${completed.turn}`);
    assert.equal(await finalNote.getAttribute("aria-current"), "step");
    await button(finalPlayer, "See result").click();
    await finalPlayer.waitForFunction((turn) => document.querySelector("#replay-position").textContent === `Turn ${turn} of ${turn}`, completed.turn);
    await button(finalPlayer, "Back to table").click();
    await guest.reload();
    await roomOutcome.waitFor();
    assert.equal(await guest.evaluate(() => document.activeElement === document.body), true,
      "Reloading a finished room should leave focus at the start of the page");

    const downloaded = [];
    observer.context().on("request", (request) => downloaded.push(new URL(request.url()).pathname));
    await observer.goto(base);
    await button(observer, "Play solo").waitFor();
    assert.equal(await button(observer, "Play with AI online").count(), 0);
    assert.equal(downloaded.some((path) => path.endsWith(".weights")), false);
    await observer.locator("#play-style").selectOption("competitive");
    await button(observer, "Play solo").click();
    await observer.locator("#table").waitFor();
    assert.equal(await text(observer, "#partner-type"), "On-device · Competitive");
    assert.equal(downloaded.filter((path) => path.endsWith("recurrent.weights")).length, 1);
    await observer.waitForFunction(() => Boolean(navigator.serviceWorker.controller));
    await observer.context().setOffline(true);
    await observer.locator("#partner .card").first().hover();
    await observer.mouse.down();
    await checkClueBacks(observer, true);
    await observer.mouse.move(0, 0);
    await observer.mouse.up();
    await checkClueBacks(observer, false);

    await observer.locator("#partner").focus();
    await observer.keyboard.down("Space");
    await checkClueBacks(observer, true);
    await observer.keyboard.up("Space");
    await checkClueBacks(observer, false);

    const history = observer.locator("#history li");
    await observer.locator("#clue-choices button:not(.empty-clue)").first().click();
    await observer.locator("#send-clue").click();
    await waitMoves(observer, 2);
    const partialDeal = await history.allTextContents();
    const facesBeforeReload = await observer.locator("#partner .card").evaluateAll(
      (cards) => cards.map((card) => card.getAttribute("aria-label")));
    await observer.reload();
    await observer.locator("#table").waitFor();
    assert.deepEqual(await history.allTextContents(), partialDeal);
    assert.deepEqual(await observer.locator("#partner .card").evaluateAll(
      (cards) => cards.map((card) => card.getAttribute("aria-label"))), facesBeforeReload);
    assert.equal(await text(observer, "#partner-type"), "On-device · Competitive");
    assert.equal(await observer.locator("#clue-given").isVisible(), true);
    await button(observer, "New game").click();
    const restart = observer.getByRole("dialog", { name: "Start over?" });
    assert.equal(await restart.getByRole("combobox", { name: "Solo style" }).inputValue(), "competitive");
    assert.equal(await restart.locator("#style-details").textContent(), "The computer can risk a fuse to score more points.");
    await button(observer, "Keep playing").click();
    await observer.getByRole("link", { name: "Hanabi home" }).click();
    await button(observer, "Resume solo").waitFor();
    await button(observer, "New solo game").click();
    await button(observer, "Keep playing").click();
    await button(observer, "Resume solo").click();
    await observer.locator("#table").waitFor();
    assert.deepEqual(await history.allTextContents(), partialDeal);
    assert.equal(await text(observer, "#teammate-name"), "Computer");
    await button(observer, "Review").click();
    await button(observer, "Previous turn").click();
    await observer.waitForFunction(() => document.getElementById("replay-position").textContent === "Turn 1 of 2");
    assert.match(await text(observer, "#replay-event"), /^You clued /);
    assert.ok(await observer.locator("#replay-partner .clue-match").count() > 0);
    assert.equal(await observer.locator("#replay-reveal").isVisible(), false);
    await button(observer, "Back to table").click();
    while (!(await observer.locator("#outcome").isVisible())) {
      const turn = await history.count();
      assert.ok(turn < 90, "Solo deal exceeded the turn bound");
      await observer.locator("#hand button").first().click();
      await button(observer, "Play card").click();
      await observer.waitForFunction((previous) =>
        document.querySelectorAll("#history li").length > previous &&
        !document.getElementById("restart").disabled, turn);
    }
    const soloOutcome = observer.locator("#outcome-title");
    assert.equal(await soloOutcome.evaluate((title) => title === document.activeElement), true);
    const finalMoves = await history.count();
    await button(observer, "Review").click();
    await observer.locator("#replay-notes").waitFor();
    await observer.waitForFunction(() => document.querySelector("#replay-notes-status").hidden ||
      document.querySelector("#replay-notes-status").textContent.startsWith("No misplays"));
    await observer.locator("#replay-slider").fill("0");
    await observer.waitForFunction(() => document.getElementById("replay-position").textContent === "Start of deal");
    await observer.getByRole("checkbox", { name: "Show my card faces" }).check();
    await observer.locator("#replay-hand .card-corner").first().waitFor();
    assert.equal(await observer.locator("#replay-hand .card-corner").count(), 5);
    assert.equal(await button(observer, "Previous turn").isDisabled(), true);
    await button(observer, "Next turn").click();
    await observer.waitForFunction((turn) =>
      document.getElementById("replay-position").textContent === `Turn 1 of ${turn}`, finalMoves);
    assert.match(await text(observer, "#replay-event"), /^You clued /);
    await button(observer, "Back to table").click();
    assert.equal(await history.count(), finalMoves);
    await observer.setViewportSize({ width: 390, height: 664 });
    await observer.reload();
    await soloOutcome.waitFor();
    assert.equal(await soloOutcome.evaluate((title) => title === document.activeElement), false,
      "Reloading a finished solo deal should leave focus at the start of the page");
    await observer.keyboard.press("Tab");
    const skipLink = observer.getByRole("link", { name: "Skip to the game" });
    assert.equal(await skipLink.evaluate((link) => link === document.activeElement), true);
    assert.equal(await skipLink.evaluate((link) => getComputedStyle(link).outlineStyle), "solid");
    await observer.evaluate((room) => localStorage.setItem("hanabi.last-table", room), code);
    await observer.getByRole("link", { name: "Hanabi home" }).press("Enter");
    await button(observer, "Resume solo").waitFor();
    for (const control of [
      button(observer, "Resume solo"), button(observer, "New solo game"),
      button(observer, "Create room"), button(observer, "Join room"), observer.locator("#resume-room"),
    ]) {
      const bounds = await control.boundingBox();
      assert.ok(bounds && bounds.y >= 0 && bounds.y + bounds.height <= 664,
        "The phone welcome screen should show its controls without scrolling");
    }
    assert.equal(downloaded.some((path) => path.includes("/api/")), false);
    assert.deepEqual(errors, []);
    console.log("Passed room privacy, post-game model notes, replay navigation, reconnect, offline solo, and hold-to-peek");
  } finally {
    await browser.close();
  }
}

main().catch((error) => { console.error(error); process.exitCode = 1; });
