import { test } from "node:test";
import assert from "node:assert/strict";
import { parseStop, optNumber, requestMessages, rate, takeKey, splitThink, withoutThink, thinksOf, thinkFor, nextThink } from "./chat.ts";

test("stop strings drop blank lines", () => {
  assert.deepEqual(parseStop("a\n\n  b \n"), ["a", "b"]);
});
test("an empty number is unset, zero is zero", () => {
  assert.equal(optNumber(""), undefined);
  assert.equal(optNumber("0"), 0);
  assert.equal(optNumber("x"), undefined);
});
test("a stopped empty reply is not sent back", () => {
  const m = requestMessages([
    { role: "user", content: "hi" },
    { role: "assistant", content: "" },
    { role: "user", content: "again" },
  ]);
  assert.deepEqual(m.map((x) => x.role), ["user", "user"]);
});
test("the whole conversation is sent", () => {
  const m = requestMessages([
    { role: "user", content: "a" },
    { role: "assistant", content: "b" },
    { role: "user", content: "c" },
  ]);
  assert.equal(m.length, 3);
});
test("rate", () => {
  assert.equal(rate(100, 2000), "50.0 tok/s");
  assert.equal(rate(0, 10), "");
});
test("the key leaves the URL and keeps the other parameters", () => {
  assert.deepEqual(takeKey("?key=k&server=http%3A%2F%2Fh", null), { key: "k", cleaned: "?server=http%3A%2F%2Fh" });
  assert.deepEqual(takeKey("?key=k", null), { key: "k", cleaned: "" });
  assert.deepEqual(takeKey("", "s"), { key: "s", cleaned: null });
});

test("a finished think block is split from the answer", () => {
  assert.deepEqual(splitThink("<think>\nhmm\n</think>\n\nHello"), { think: "hmm", answer: "Hello", thinking: false });
});
test("an unfinished think block is still thinking", () => {
  const p = splitThink("<think>step one");
  assert.equal(p.thinking, true);
  assert.equal(p.think, "step one");
  assert.equal(p.answer, "");
});
test("a reply whose opening tag lives in the prompt", () => {
  assert.deepEqual(splitThink("reasoning</think>answer"), { think: "reasoning", answer: "answer", thinking: false });
});
test("history carries the answer, not the reasoning", () => {
  assert.equal(withoutThink("<think>x</think>y"), "y");
  const m = requestMessages([{ role: "user", content: "q" }, { role: "assistant", content: "<think>x</think>" }]);
  assert.equal(m.length, 1);
});
test("a model's thinking settings come from its capabilities", () => {
  assert.deepEqual(thinksOf(["chat", "thinking"]), ["on", "off"]);
  assert.deepEqual(thinksOf(["reasoning_effort", "chat"]), ["low", "medium", "high"]);
  assert.deepEqual(thinksOf(["chat"]), []);
  assert.deepEqual(thinksOf(undefined), []);
});
test("the thinking control cycles through the default and each setting", () => {
  const thinks = ["on", "off"];
  assert.equal(nextThink("", thinks), "on");
  assert.equal(nextThink("on", thinks), "off");
  assert.equal(nextThink("off", thinks), "");
  assert.equal(nextThink("", []), "");
});
test("a setting another model takes is not sent to this one", () => {
  assert.equal(thinkFor("high", ["on", "off"]), "");
  assert.equal(thinkFor("off", ["on", "off"]), "off");
});
