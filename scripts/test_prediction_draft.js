/* Exercise the actual frontend suggestion handler in a DOM stub.
 * This is a frontend component test, not a real browser acceptance run.
 * No network or backend is started. Run: node scripts/test_prediction_draft.js */
"use strict";
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const element = () => ({
  children: [], style: {}, value: "", scrollHeight: 32,
  set innerHTML(value) { this.children = []; },
  appendChild(child) { this.children.push(child); },
  focus() { this.focused = true; }
});
const nodes = Object.fromEntries(["chatSugs", "chatSugs2", "chatInput"].map(id => [id, element()]));
const messages = [];
const context = vm.createContext({
  PAGES: {}, $: id => nodes[id], document: { createElement: element }, messages
});
vm.runInContext(fs.readFileSync(path.join(__dirname, "../backend/static/workspace.chat.js"), "utf8"), context);
vm.runInContext("chatSend = text => messages.push(text)", context);
const run = "run-123456abcdef";
const template = "Predict with run " + run + ': {"temperature": <value>, "load": <value>}';
const receipt = "**Experiment completed**\nPrediction draft: " + template
  + "\nSynthetic sample: temperature 26, load 0.8.";
context.suggestFor(receipt);
for (const id of ["chatSugs", "chatSugs2"]) {
  const draft = nodes[id].children.find(button => button.textContent === "Draft prediction");
  assert.ok(draft, id + " exposes the prediction draft");
  draft.onclick();
  assert.equal(nodes.chatInput.value, template);
  assert.equal(messages.length, 0, "draft never sends or predicts");
}
const sample = nodes.chatSugs2.children.find(button => button.textContent === "Predict demo sample");
sample.onclick();
assert.equal(messages[0], "Predict with run " + run + ': {"temperature": 26, "load": 0.8}');
context.suggestFor("Experiment completed but a run-bound draft was not supplied");
assert.equal(nodes.chatSugs2.children.some(button => button.textContent === "Draft prediction"), false);
console.log("Prediction draft UI component: exact run, no auto-send, exact demo sample, no fabricated draft.");
