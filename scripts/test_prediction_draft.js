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

const sent = messages.length;
context.suggestFor("Ready.");
const find = nodes.chatSugs2.children.find(button => button.textContent === "Find public datasets");
assert.ok(find, "Free-text public dataset search is offered");
find.onclick();
assert.equal(nodes.chatInput.value, "Find datasets for: ");
assert.equal(messages.length, sent, "drafting a public query sends nothing");
const status = nodes.chatSugs2.children.find(button => button.textContent === "Run status");
status.onclick();
assert.equal(messages.at(-1), "Show run status");
context.suggestFor("Dataset metadata is available.");
const list = nodes.chatSugs2.children.find(button => button.textContent === "List datasets");
assert.ok(list);
list.onclick();
assert.equal(messages.at(-1), "List datasets");
console.log("Action-first suggestions: dataset query draft is safe; local factual commands are sent directly.");
context.suggestFor("Review public sample.\nTo gather this sample, reply: Confirm gather sample D2");
nodes.chatSugs2.children.find(button => button.textContent === "Confirm public sample").onclick();
assert.equal(messages.at(-1), "Confirm gather sample D2");
nodes.chatSugs2.children.find(button => button.textContent === "Cancel gathering").onclick();
assert.equal(messages.at(-1), "Cancel gather sample");
context.esc = value => String(value).replace(/&/g, "&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
const sid = "12345678-1234-1234-1234-123456789abc";
const receiptURL = "/sessions/" + sid + "/dataset-evidence/" + sid + "?project_id=" + sid;
assert.ok(context.richText("[Dataset evidence](" + receiptURL + ")").includes('href="' + receiptURL + '"'));
assert.ok(!context.richText("[Unsafe](/sessions/" + sid + "/delete)").includes('href='));
console.log("Public sample confirmation and restricted evidence receipt links: passed.");

context.suggestFor("Dataset discovery receipt.\nAvailable sample actions: **Gather sample D2**; **Gather sample D5**. Select one to review what would be downloaded.");
assert.deepEqual(nodes.chatSugs2.children.map(button => button.textContent), ["Gather sample D2", "Gather sample D5"]);
nodes.chatSugs2.children[1].onclick();
assert.equal(messages.at(-1), "Gather sample D5");
console.log("Only sample actions offered by the verified catalog receipt are shown.");
