const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const core = fs.readFileSync("backend/static/workspace.core.js", "utf8");
const extracted = core.slice(core.indexOf("function showLLMProviderDetails"), core.indexOf("async function refreshLLMStatus"));
const nodes = {};
const posts = [];
const buttons = [];
let html;
const node = () => ({ textContent: "", disabled: false, addEventListener(_, handler) { this.click = handler; } });
const context = {
  $: id => nodes[id], els: () => buttons, esc: x => String(x), titleCase: x => x,
  modal: (_, content) => { html = content; },
  post: async (_, body) => posts.push(JSON.parse(JSON.stringify(body))),
  refreshLLMStatus: () => {},
};
for (const id of ["cloudProviderConsent", "providerSelectMessage", "groqModelApply", "groqModelChoice", "groqModelMessage"]) nodes[id] = node();
for (const provider of ["nvidia", "cloudflare", "local"]) buttons.push(Object.assign(node(),{dataset:{provider,model:provider==="local"?"":"dummy-model"}}));
nodes.groqModelChoice.value="openai/gpt-oss-20b";
vm.createContext(context);
vm.runInContext(extracted, context);
(async () => {
  context.showLLMProviderDetails({provider:"local",provider_options:[
    {provider:"nvidia",configured:true,model:"dummy-model"},{provider:"cloudflare",configured:true,model:"dummy-model"},
    {provider:"groq",configured:true},{provider:"local",configured:true},{provider:"ollama",configured:false,missing:["OLLAMA_MODEL"]}],
    groq_models:[{id:"openai/gpt-oss-20b",label:"GPT OSS"}]});
  assert.match(html,/free quota depends/i); assert.match(html,/cloudProviderConsent/); assert.match(html,/Needs setup/);
  await buttons[0].click(); assert.equal(posts.length,0); assert.match(nodes.providerSelectMessage.textContent,/Confirm cloud/);
  nodes.cloudProviderConsent.checked=true; await buttons[0].click();
  assert.deepEqual(posts[0],{provider:"nvidia",model:"dummy-model",cloud_consent:true});
  assert.equal(nodes.cloudProviderConsent.checked,false);
  nodes.cloudProviderConsent.checked=true; await buttons[1].click();
  assert.equal(posts[1].provider,"cloudflare");
  nodes.cloudProviderConsent.checked=true; await nodes.groqModelApply.click();
  assert.equal(posts[2].provider,"groq");
  await buttons[2].click(); assert.equal(posts[3].provider,"local"); assert.equal(posts[3].cloud_consent,false);
  console.log("Provider UI consent, NVIDIA/Cloudflare/Groq choices and local return: passed (component harness).");
})().catch(e=>{console.error(e);process.exitCode=1;});
