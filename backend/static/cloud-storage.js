"use strict";
const $ = id => document.getElementById(id);
const message = text => { $("message").textContent = text; };
let busy = false;
async function api(path, options) {
  const response = await fetch(path, options);
  if (response.status === 401) { location.replace("/auth/login"); throw new Error("Sign in again."); }
  const result = await response.json();
  if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "Request failed.");
  return result;
}
function options(select, rows) {
  select.replaceChildren(new Option("Choose one", ""));
  for (const row of rows) select.add(new Option(row.name, row.id));
}
function buttons() {
  $("save-project").disabled = busy || !$("confirm").checked || !$("project").value;
  $("save-dataset").disabled = busy || !$("confirm").checked || !$("dataset").value;
}
async function datasets() {
  options($("dataset"), []);
  const selected = $("project").value;
  if (!selected) return buttons();
  const result = await api("/datasets?project_id=" + encodeURIComponent(selected) + "&page_size=100");
  if ($("project").value === selected) options($("dataset"), result.items || []);
  buttons();
}
async function refresh() {
  const rows = await api("/cloud-storage/records");
  const records = $("records");
  records.replaceChildren();
  for (const entry of rows.projects) {
    const li = document.createElement("li");
    li.textContent = "Project: " + entry.snapshot.name + " · " + entry.saved_at;
    records.append(li);
  }
  for (const entry of rows.datasets) {
    const li = document.createElement("li");
    li.textContent = "Dataset: " + entry.name + " · " + entry.size_bytes + " bytes · SHA-256 " + entry.sha256;
    records.append(li);
  }
  if (!records.children.length) records.textContent = "No saved records.";
}
async function save(kind, id) {
  if (!id || !$("confirm").checked || busy) return;
  busy = true; buttons(); message("Saving and verifying…");
  try {
    const result = await api("/cloud-storage/" + kind + "/" + encodeURIComponent(id),
      {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({confirm:true})});
    if (result.verified !== true) throw new Error("Backup not confirmed.");
    message("Saved and verified. Local data unchanged.");
    try { await refresh(); } catch (_) { message("Backup verified; cloud list refresh failed."); }
  } catch (error) { message(error.message); }
  finally { busy = false; $("confirm").checked = false; buttons(); }
}
$("project").onchange = () => { datasets().catch(e => message(e.message)); buttons(); };
$("dataset").onchange = buttons;
$("confirm").onchange = buttons;
$("save-project").onclick = () => save("projects", $("project").value);
$("save-dataset").onclick = () => save("datasets", $("dataset").value);
$("refresh").onclick = () => refresh().catch(e => message(e.message));
(async () => {
  try {
    const status = await api("/cloud-storage/status");
    $("status").textContent = status.connected ? "Connected to your private Supabase account." :
      "Cloud storage is not connected. Your current local workspace remains available.";
    if (!status.connected) return;
    $("controls").hidden = $("cloud-records").hidden = false;
    options($("project"), (await api("/projects?page_size=100")).items || []);
    await refresh();
  } catch (e) { $("status").textContent = e.message; }
})();
