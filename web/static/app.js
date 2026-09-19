/* Gen 3 battle web client: lobby -> team builder -> battle.  Vanilla JS, talks to web/server.py.
   Note: this file is intentionally ASCII-only; use HTML entities for special characters. */
"use strict";

const S = {
  screen: "lobby",
  dex: null,
  info: null,
  name: localStorage.getItem("pb.name") || "",
  room: null,                       // {code, token, side, mode, bot}
  team: loadTeam(),                 // array of 6 (set | null)
  view: null,                       // last /state payload
  log: [],
  since: 0,
  poll: null,
  problems: [],
  validMsg: "",
  showIO: false,
  ioText: "",
  joinCode: "",
  submittingTeam: false,
  schema: null,                     // /api/rules/schema
  rules: loadRules(),               // {preset, values} being edited / to be used for the next room
  rulesInfo: null,                  // server normalisation result: {summary, derived, mechanics, problems}
  pendingMode: null,                // {mode, bot} chosen in the lobby, awaiting the rules page
  rulesReturn: "lobby",             // where "Back" on the rules page goes
  rulesReadOnly: false,
};

function loadRules() {
  try {
    const r = JSON.parse(localStorage.getItem("pb.rules") || "null");
    if (r && r.preset && r.values) return r;
  } catch (e) { /* ignore */ }
  return null;
}
function saveRules() { if (S.rules) localStorage.setItem("pb.rules", JSON.stringify(S.rules)); }
/* rules currently governing the room (from the server view) or being edited */
function currentRules() {
  if (S.view && S.view.rules) return { preset: S.view.rules.preset, values: S.view.rules.values };
  return S.rules || { preset: "gen3_ou", values: S.schema ? S.schema.presets.gen3_ou.values : {} };
}
function rv(key) { const r = currentRules(); return r.values ? r.values[key] : undefined; }

const STATS = ["hp", "atk", "def", "spa", "spd", "spe"];
const STAT_NAMES = { hp: "HP", atk: "Atk", def: "Def", spa: "SpA", spd: "SpD", spe: "Spe" };
const STATUS_NAMES = { brn: "BRN", par: "PAR", psn: "PSN", tox: "TOX", slp: "SLP", frz: "FRZ" };
const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// ------------------------------------------------------------------ persistence / api
function loadTeam() {
  try {
    const t = JSON.parse(localStorage.getItem("pb.team") || "null");
    if (Array.isArray(t) && t.length === 6) return t;
  } catch (e) { /* ignore */ }
  return [null, null, null, null, null, null];
}
function saveTeam() {
  localStorage.setItem("pb.team", JSON.stringify(S.team));
  S.problems = []; S.validMsg = "";     // validation results are stale once the team changes
}

async function api(path, method = "GET", body = null) {
  const opts = { method, headers: { "Content-Type": "application/json" } };
  if (body) opts.body = JSON.stringify(body);
  const r = await fetch(path, opts);
  let data = null;
  try { data = await r.json(); } catch (e) { data = null; }
  if (!r.ok) throw new Error((data && (data.error || (data.problems || []).join("\n"))) || `HTTP ${r.status}`);
  return data;
}

let toastTimer = null;
function toast(msg, ok = false) {
  const el = $("#toast");
  el.textContent = msg;
  el.className = "toast" + (ok ? " ok" : "");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), 3500);
}

// ------------------------------------------------------------------ set helpers
function emptySet(species) {
  return { species, moves: [], ability: null, item: null, nature: "hardy", evs: { hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 }, level: 100 };
}
function isHP(moveId) { return moveId && moveId.startsWith("hiddenpower"); }
function pickMoves(usageMoves, learnset, picker) {
  const chosen = [];
  const pool = usageMoves.filter(([m]) => learnset.includes(m));
  while (chosen.length < 4 && pool.length) {
    const idx = picker(pool);
    const [m] = pool.splice(idx, 1)[0];
    if (isHP(m) && chosen.some(isHP)) continue;
    if (!chosen.includes(m)) chosen.push(m);
  }
  return chosen;
}
function weightedIndex(pool) {
  const total = pool.reduce((a, [, w]) => a + w, 0);
  let r = Math.random() * total;
  for (let i = 0; i < pool.length; i++) { r -= pool[i][1]; if (r <= 0) return i; }
  return pool.length - 1;
}
function commonSet(speciesId) {
  const sp = S.dex.species[speciesId];
  const u = sp.usage;
  const set = emptySet(speciesId);
  const abilities = u.abilities.filter(([a]) => sp.abilities.includes(a) && !S.dex.abilities[a].banned);
  set.ability = abilities.length ? abilities[0][0] : sp.abilities.find((a) => !S.dex.abilities[a].banned) || sp.abilities[0];
  set.item = u.items.length ? u.items[0][0] : "leftovers";
  set.moves = pickMoves(u.moves, sp.learnset, () => 0);
  if (u.spreads.length) { set.nature = u.spreads[0].nature.toLowerCase(); set.evs = { ...u.spreads[0].evs }; }
  return set;
}
function randomSet(speciesId) {
  const sp = S.dex.species[speciesId];
  const u = sp.usage;
  const set = emptySet(speciesId);
  const abilities = u.abilities.filter(([a]) => sp.abilities.includes(a) && !S.dex.abilities[a].banned);
  set.ability = abilities.length ? abilities[weightedIndex(abilities)][0] : sp.abilities[0];
  set.item = u.items.length ? u.items[weightedIndex(u.items)][0] : "leftovers";
  set.moves = pickMoves(u.moves, sp.learnset, weightedIndex);
  if (u.spreads.length) {
    const sp2 = u.spreads[weightedIndex(u.spreads.map((s) => [s, s.share]))];
    set.nature = sp2.nature.toLowerCase(); set.evs = { ...sp2.evs };
  }
  return set;
}
function calcStats(set) {
  const sp = S.dex.species[set.species];
  const nat = S.dex.natures[set.nature] || {};
  const L = rv("level") || 100;
  const dvs = rv("stat_formula") === "dv_statexp";
  const out = {};
  for (const s of STATS) {
    const base = sp.baseStats[s], ev = Number(set.evs[s] || 0);
    if (dvs) {
      const raw = Math.floor(((base + 15) * 2 + 64) * L / 100);
      out[s] = s === "hp" ? raw + L + 10 : raw + 5;
    } else if (s === "hp") out[s] = Math.floor((2 * base + 31 + Math.floor(ev / 4)) * L / 100) + L + 10;
    else {
      let v = Math.floor((2 * base + 31 + Math.floor(ev / 4)) * L / 100) + 5;
      if (nat.plus === s) v = Math.floor(v * 1.1);
      if (nat.minus === s) v = Math.floor(v * 0.9);
      out[s] = v;
    }
  }
  if (rv("special_stat") === "single") out.spd = out.spa;
  return out;
}
function evTotal(set) { return STATS.reduce((a, s) => a + Number(set.evs[s] || 0), 0); }
function teamForServer() {
  return S.team.filter(Boolean).map((s) => ({ ...s, moves: s.moves.filter(Boolean) }));
}
function typeBadge(t) { return `<span class="type t-${t}">${t}</span>`; }
const NO_ACC_TARGETS = new Set(["self", "allySide", "allyTeam", "all", "foeSide"]);
/* "Thunderbolt - Electric, Special, 95 Power, 100 Acc, 10% paralyze" */
function moveLabel(id) {
  const m = S.dex.moves[id];
  const parts = [m.type, m.category];
  if (m.category !== "Status") parts.push(m.basePower ? `${m.basePower} Power` : "variable Power");
  if (m.accuracy === true) { if (!NO_ACC_TARGETS.has(m.target)) parts.push("never misses"); }
  else parts.push(`${m.accuracy} Acc`);
  if (m.priority) parts.push(`${m.priority > 0 ? "+" : ""}${m.priority} Priority`);
  const summary = m.summary || m.shortDesc;
  if (summary && summary !== "no extra effect") parts.push(summary);
  return `${m.name} - ${parts.join(", ")}`;
}

// ------------------------------------------------------------------ rendering
function render() {
  const app = $("#app");
  if (!S.dex) { app.innerHTML = `<div class="card">Loading data&hellip;</div>`; return; }
  if (S.screen === "lobby") app.innerHTML = renderLobby();
  else if (S.screen === "rules") app.innerHTML = renderRules();
  else if (S.screen === "builder") app.innerHTML = renderBuilder();
  else if (S.screen === "battle") app.innerHTML = renderBattle();
  const rulesSummary = S.view && S.view.rules ? ` &middot; ${esc(S.view.rules.summary)}` : "";
  $("#topbar-info").innerHTML = S.room
    ? `Room <b>${esc(S.room.code)}</b> &middot; ${S.room.mode === "pvp" ? "Multiplayer" : "vs Bot"}${rulesSummary} &middot; you are ${esc(S.name || "Player")}`
    : (S.info ? `LAN: ${esc(S.info.lanUrl)}` : "");
  bind();
}

function renderLobby() {
  const bots = S.dex.bots.map((b) => `
    <div class="card mode-card ${b.available ? "" : "disabled"}" data-act="bot" data-bot="${b.id}" title="${esc(b.description)}">
      <h2>Play vs ${esc(b.name)}</h2><div class="muted">${esc(b.description)}</div>
    </div>`).join("");
  return `
    <div class="col">
      <div class="card">
        <h2>Welcome</h2>
        <div class="row">
          <div class="field"><label>Your name</label><input id="name" value="${esc(S.name)}" placeholder="Player" maxlength="24"></div>
          <div class="muted">Your team is saved in this browser. Build it after picking a mode.</div>
        </div>
      </div>
      <div class="modes">
        ${bots}
        <div class="card mode-card" data-act="create-pvp">
          <h2>Multiplayer &mdash; create room</h2>
          <div class="muted">Get a 4-letter code. The other player joins from any device on this network${S.info ? ` via <b>${esc(S.info.lanUrl)}</b>` : ""} (or a second tab on this device).</div>
        </div>
        <div class="card mode-card" style="cursor:default">
          <h2>Multiplayer &mdash; join room</h2>
          <div class="muted">Enter the code from the other player.</div>
          <div class="row" style="margin-top:auto"><input id="join-code" placeholder="CODE" maxlength="4" style="width:110px;text-transform:uppercase" value="${esc(S.joinCode)}"><button class="primary" data-act="join-pvp">Join</button></div>
        </div>
      </div>
      <div class="card sub row" style="justify-content:space-between">
        <span class="muted">Format: Smogon [Gen 3] OU, 73-species / 113-move pool. Species Clause, Sleep Clause Mod and the OU banlist are enforced.</span>
        <span class="row"><button data-modal="dict">Dictionary</button><button data-modal="rules">Rule book</button></span>
      </div>
    </div>`;
}

// ------------------------------------------------------------------ rules page
function requirementsMet(field, values) {
  return Object.entries(field.requires || {}).every(([dep, allowed]) => allowed.includes(values[dep]));
}
function requirementText(field) {
  return Object.entries(field.requires || {}).map(([dep, allowed]) => {
    const f = S.schema.fields.find((x) => x.key === dep);
    const labels = allowed.map((v) => { const o = (f.options || []).find((x) => x.value === v); return o ? o.label : String(v); });
    return `${f.label}: ${labels.join(" or ")}`;
  }).join("; ");
}

function renderRules() {
  const sc = S.schema;
  if (!sc) return `<div class="card">Loading rules&hellip;</div>`;
  if (!S.rules) S.rules = { preset: "gen3_ou", values: { ...sc.presets.gen3_ou.values } };
  const r = S.rules, ro = S.rulesReadOnly;
  const info = S.rulesInfo || {};
  const presetOpts = Object.entries(sc.presets).map(([k, p]) => `<option value="${k}" ${r.preset === k ? "selected" : ""}>${esc(p.label)}</option>`).join("");
  const note = sc.presets[r.preset] && sc.presets[r.preset].note;
  const derived = new Set(info.derived || []);
  const groups = sc.groups.map((g) => {
    const fields = sc.fields.filter((f) => f.group === g);
    const rows = fields.map((f) => {
      const v = r.values[f.key];
      const met = requirementsMet(f, r.values);
      const isDerived = derived.has(f.key);
      const dis = ro || !met || (!f.engine && f.type !== "enum");
      let control = "";
      if (f.type === "enum") {
        control = f.options.map((o) => {
          const unavailable = !f.engine && o.value !== f.default;
          const optDis = ro || unavailable || (!met && o.value !== f.default);
          return `<label class="opt ${optDis ? "off" : ""}" title="${esc(o.desc)}">
            <input type="radio" name="rule-${f.key}" value="${esc(String(o.value))}" data-rule="${f.key}" data-vtype="${typeof o.value}" ${String(v) === String(o.value) ? "checked" : ""} ${optDis ? "disabled" : ""}>
            ${esc(o.label)}${unavailable ? ' <span class="muted">(not available yet)</span>' : ""}${o.desc ? `<div class="opt-desc">${esc(o.desc)}</div>` : ""}</label>`;
        }).join("");
      } else if (f.type === "bool") {
        control = `<label class="opt ${dis ? "off" : ""}"><input type="checkbox" data-rule="${f.key}" data-vtype="boolean" ${v ? "checked" : ""} ${dis ? "disabled" : ""}> ${v ? "On" : "Off"}</label>`;
      } else {
        control = `<input type="number" data-rule="${f.key}" data-vtype="number" value="${v}" min="${f.min}" max="${f.max}" ${dis ? "disabled" : ""} style="width:110px">`;
      }
      const req = f.requires && Object.keys(f.requires).length ? `<div class="muted" style="font-size:11px">Requires ${esc(requirementText(f))}${met ? "" : " &mdash; currently unavailable"}</div>` : "";
      const der = isDerived ? `<div class="derived">Set automatically because a prerequisite is off.</div>` : "";
      return `<div class="rule-row ${met ? "" : "unmet"}"><div class="rule-label"><b>${esc(f.label)}</b><div class="muted" style="font-size:12px">${esc(f.desc)}</div>${req}${der}</div><div class="rule-control">${control}</div></div>`;
    }).join("");
    return `<div class="card"><h3>${esc(g)}</h3>${rows}</div>`;
  }).join("");
  const backLabel = S.rulesReturn === "builder" ? "&larr; Team builder" : "&larr; Lobby";
  const cont = ro ? "" : `<button class="primary" data-act="rules-continue">${S.rulesReturn === "builder" ? "Apply rules" : "Continue to team builder"}</button>`;
  return `
    <div class="col">
      <div class="row" style="justify-content:space-between">
        <h2 style="margin:0">Battle rules${ro ? ' <span class="muted">(read-only, set by the room creator)</span>' : ""}</h2>
        <div class="row"><button data-act="rules-back">${backLabel}</button><button data-act="rules-reset" ${ro ? "disabled" : ""}>Reset to preset</button><button data-modal="rules">Rule book</button>${cont}</div>
      </div>
      <div class="card sub">
        <div class="row"><div class="field"><label>Preset</label><select id="rule-preset" ${ro ? "disabled" : ""}>${presetOpts}</select></div>
          <div>Effective: <b>${esc(info.summary || sc.presets[r.preset].label)}</b>${info.mechanics ? ` <span class="badge">${esc(info.mechanics)} mechanics</span>` : ""}</div></div>
        ${note ? `<div class="muted" style="margin-top:6px">${esc(note)}</div>` : ""}
        <div class="muted" style="margin-top:6px">Mutually exclusive choices are single selections; options whose prerequisites are off are greyed out and reset automatically, so no contradictory combination can be submitted.</div>
        ${(info.problems || []).length ? `<div class="problems" style="margin-top:6px">${esc(info.problems.join("\n"))}</div>` : ""}
      </div>
      <div class="rules-grid">${groups}</div>
    </div>`;
}

async function normalizeRules() {
  const r = await api("/api/rules/validate", "POST", { rules: S.rules });
  if (r.ok) {
    S.rules = { preset: r.rules.preset, values: r.rules.values };
    S.rulesInfo = { summary: r.summary, derived: r.derived, mechanics: r.mechanics, problems: [] };
  } else {
    S.rulesInfo = { ...(S.rulesInfo || {}), problems: r.problems };
  }
  saveRules();
}
function openRulesPage(returnTo, readOnly = false) {
  S.rulesReturn = returnTo;
  S.rulesReadOnly = readOnly;
  if (readOnly && S.view && S.view.rules) S.rules = { preset: S.view.rules.preset, values: { ...S.view.rules.values } };
  if (!S.rules) S.rules = { preset: "gen3_ou", values: { ...S.schema.presets.gen3_ou.values } };
  S.screen = "rules";
  render();
  normalizeRules().then(render).catch((e) => toast(e.message));
}
function applyPreset(preset) {
  S.rules = { preset, values: { ...S.schema.presets[preset].values } };
  S.rulesInfo = null;
}

function renderBuilder() {
  const room = S.room;
  const v = S.view;
  let roomInfo = "";
  if (room && room.mode === "pvp") {
    const p = v ? v.players : [];
    const other = p[1 - room.side];
    roomInfo = `<div class="card sub row">
      <div>Room code <span class="code">${esc(room.code)}</span></div>
      <div class="muted">Share it${S.info ? ` with the LAN URL <b>${esc(S.info.lanUrl)}</b>` : ""}.</div>
      <div>Opponent: ${other && other.joined ? `<b>${esc(other.name)}</b> ${other.ready ? "(ready)" : "(building team)"}` : "<i>waiting to join&hellip;</i>"}</div>
      <div>You: ${p[room.side] && p[room.side].ready ? "<b>ready</b>" : "not ready"}</div>
    </div>`;
  } else if (room) {
    roomInfo = `<div class="card sub row"><div>Opponent: <b>${esc(v && v.players[1] ? v.players[1].name : "Bot")}</b></div><div class="muted">Submit a team to start.</div></div>`;
  }
  const ready = v && v.players[room.side] && v.players[room.side].ready;
  const slots = S.team.map((set, i) => renderSlot(set, i, ready)).join("");
  const rules = v && v.rules;
  const rulesBar = rules ? `<div class="card sub row" style="justify-content:space-between">
      <div>Rules: <b>${esc(rules.summary)}</b> <span class="badge">${esc(rules.mechanics)} mechanics</span>
        ${rv("abilities") === false ? '<span class="badge">no abilities</span>' : ""}${rv("held_items") === false ? '<span class="badge">no items</span>' : ""}
        ${rv("stat_formula") === "dv_statexp" ? '<span class="badge">DVs, no natures/EVs</span>' : ""}</div>
      <button data-act="change-rules" ${ready ? "disabled" : ""}>${rules.canEdit ? "Change rules" : "View rules"}</button>
    </div>` : "";
  return `
    <div class="col">
      <div class="row" style="justify-content:space-between">
        <h2 style="margin:0">Team builder</h2>
        <div class="row">
          <button data-act="back">&larr; Lobby</button>
          <button data-modal="dict">Dictionary</button>
          <button data-modal="rules">Rule book</button>
          <button data-act="random-team" ${ready ? "disabled" : ""}>Random team</button>
          <button data-act="clear-team" ${ready ? "disabled" : ""}>Clear</button>
          <button data-act="toggle-io">${S.showIO ? "Hide" : "Import / Export"}</button>
          <button data-act="validate" ${ready || S.submittingTeam ? "disabled" : ""}>Validate</button>
          <button data-act="ready" class="primary" ${ready || S.submittingTeam ? "disabled" : ""}>${ready ? "Ready &mdash; waiting&hellip;" : "Ready"}</button>
        </div>
      </div>
      ${rulesBar}
      ${roomInfo}
      ${S.showIO ? `<div class="card"><label>Team JSON (edit and click Import, or copy to save)</label><textarea class="io" id="io">${esc(S.ioText || JSON.stringify(teamForServer(), null, 1))}</textarea>
        <div class="row" style="margin-top:8px"><button data-act="import">Import</button><button data-act="export">Refresh export</button></div></div>` : ""}
      ${S.problems.length ? `<div class="card problems"><b>Team is not valid:</b>\n${esc(S.problems.join("\n"))}</div>` : ""}
      ${S.validMsg ? `<div class="card valid">${esc(S.validMsg)}</div>` : ""}
      <div class="slots">${slots}</div>
    </div>`;
}

function bannedTiers() {
  const tier = rv("tier");
  return new Set(S.schema && tier ? (S.schema.tierBans[tier] || []) : ["Uber"]);
}

function renderSlot(set, i, locked) {
  const bt = bannedTiers();
  const speciesOpts = Object.entries(S.dex.species).sort((a, b) => a[1].name.localeCompare(b[1].name))
    .map(([id, sp]) => `<option value="${id}" ${set && set.species === id ? "selected" : ""}>${esc(sp.name)}${bt.has(sp.tier) ? ` (banned: ${esc(sp.tier)})` : ""}</option>`).join("");
  const dis = locked ? "disabled" : "";
  const noItems = rv("held_items") === false, noAbilities = rv("abilities") === false, dvs = rv("stat_formula") === "dv_statexp";
  let body = `<div class="muted">Empty slot</div>`;
  if (set) {
    const sp = S.dex.species[set.species];
    const st = calcStats(set);
    const total = evTotal(set);
    const abilityOpts = sp.abilities.map((a) => `<option value="${a}" ${set.ability === a ? "selected" : ""}>${esc(S.dex.abilities[a].name)}${S.dex.abilities[a].banned ? " (banned)" : ""}</option>`).join("");
    const itemOpts = `<option value="">- none -</option>` + Object.entries(S.dex.items).sort((a, b) => a[1].name.localeCompare(b[1].name))
      .map(([id, it]) => `<option value="${id}" ${set.item === id ? "selected" : ""}>${esc(it.name)}</option>`).join("");
    const learn = sp.learnset.slice().sort((a, b) => S.dex.moves[a].name.localeCompare(S.dex.moves[b].name));
    const moveSel = [0, 1, 2, 3].map((k) => {
      const cur = set.moves[k] || "";
      const opts = `<option value="">-</option>` + learn.map((m) => `<option value="${m}" ${cur === m ? "selected" : ""}>${esc(moveLabel(m))}</option>`).join("");
      return `<select data-slot="${i}" data-field="move" data-k="${k}" ${dis}>${opts}</select>`;
    }).join("");
    const natureOpts = Object.entries(S.dex.natures).sort().map(([id, n]) => `<option value="${id}" ${set.nature === id ? "selected" : ""}>${id[0].toUpperCase() + id.slice(1)}${n.plus ? ` (+${STAT_NAMES[n.plus]} -${STAT_NAMES[n.minus]})` : ""}</option>`).join("");
    const evInputs = STATS.map((s) => `<div class="field"><label>${STAT_NAMES[s]}</label><input type="number" min="0" max="255" step="4" value="${set.evs[s] || 0}" data-slot="${i}" data-field="ev" data-stat="${s}" ${dis}></div>`).join("");
    const ability = S.dex.abilities[set.ability] || {};
    const item = S.dex.items[set.item] || {};
    body = `
      <div class="row" style="margin-bottom:6px">${sp.types.map(typeBadge).join(" ")} <span class="muted"><b>Base stats:</b> ${STATS.map((s) => `${STAT_NAMES[s]} ${sp.baseStats[s]}`).join(" / ")}</span></div>
      <div class="grid-2">
        <div class="field"><label>Ability${noAbilities ? " (disabled by rules)" : ""}</label><select data-slot="${i}" data-field="ability" ${dis} ${noAbilities ? "disabled" : ""}>${abilityOpts}</select><div class="desc">${noAbilities ? "Abilities do not exist under these rules." : esc(ability.shortDesc || "")}</div></div>
        <div class="field"><label>Item${noItems ? " (disabled by rules)" : ""}</label><select data-slot="${i}" data-field="item" ${dis} ${noItems ? "disabled" : ""}>${itemOpts}</select><div class="desc">${noItems ? "Held items do not exist under these rules." : esc(item.shortDesc || "No held item.")}</div></div>
      </div>
      <label style="margin-top:6px">Moves</label>
      <div class="grid-2">${moveSel}</div>
      <div class="grid-2" style="margin-top:6px">
        <div class="field"><label>Nature${dvs ? " (ignored: DV rules)" : ""}</label><select data-slot="${i}" data-field="nature" ${dis} ${dvs ? "disabled" : ""}>${natureOpts}</select></div>
        <div class="field"><label>EV total${dvs ? " (ignored: stat experience is maxed)" : ""}</label><div class="ev-total ${total > 510 && !dvs ? "bad" : ""}">${dvs ? "n/a" : total + " / 510"}</div></div>
      </div>
      <div class="grid-6" style="margin-top:6px">${dvs ? evInputs.replace(/<input /g, "<input disabled ") : evInputs}</div>
      <label style="margin-top:6px">Final stats (level ${rv("level") || 100}${dvs ? ", DVs 15, max stat exp" : ", 31 IVs"})</label>
      <div class="stats">${STATS.map((s) => `<div>${STAT_NAMES[s]}<b>${st[s]}</b></div>`).join("")}</div>`;
  }
  return `
    <div class="card">
      <div class="slot-title">
        <div class="name">${i + 1}. <select data-slot="${i}" data-field="species" ${dis}><option value="">- empty -</option>${speciesOpts}</select></div>
        <div class="row" style="gap:4px">
          <button class="small" data-act="common" data-slot="${i}" ${set ? "" : "disabled"} ${dis} title="Most common competitive set">Common set</button>
          <button class="small" data-act="random-slot" data-slot="${i}" ${dis}>Random</button>
          <button class="small danger" data-act="clear-slot" data-slot="${i}" ${set ? "" : "disabled"} ${dis}>&times;</button>
        </div>
      </div>
      ${body}
    </div>`;
}

function hpClass(pct) { return pct <= 20 ? "low" : pct <= 50 ? "mid" : ""; }
function statusBadge(st) { return st ? `<span class="badge status ${st}">${STATUS_NAMES[st] || st}</span>` : ""; }
function boostBadges(boosts) {
  return Object.entries(boosts || {}).map(([k, v]) => `<span class="badge ${v > 0 ? "up" : "down"}">${v > 0 ? "+" : ""}${v} ${STAT_NAMES[k] || k}</span>`).join("");
}
function volatileBadges(vols) {
  return (vols || []).map((v) => `<span class="badge">${esc(v.id)}${v.hp != null ? ` ${v.hp}` : ""}${v.turns != null ? ` (${v.turns})` : ""}</span>`).join("");
}
function conditionBadges(conds) {
  return Object.entries(conds || {}).map(([k, v]) => `<span class="badge">${esc(k)}${v.layers ? ` x${v.layers}` : ""}${v.duration ? ` (${v.duration})` : ""}</span>`).join("");
}

function renderBattle() {
  const v = S.view;
  const b = v && v.battle;
  if (!b) return `<div class="card">Waiting for the battle to start&hellip;</div>`;
  const me = b.me, opp = b.opp;
  const myActive = me.team.find((p) => p.isActive) || me.team.find((p) => !p.fainted) || me.team[0];
  const oppActive = opp.team.find((p) => p.revealed && p.isActive);
  const oppName = v.players[1 - v.you].name;

  let banner = "";
  if (b.ended) {
    const win = b.winner === v.you;
    banner = `<div class="banner ${b.winner == null ? "" : win ? "win" : "lose"}">${b.winner == null ? "The battle ended in a tie." : win ? "You won!" : `${esc(b.winnerName)} won.`}
      <button data-act="new-battle" class="primary" style="margin-left:12px">New battle</button><button data-act="back" style="margin-left:6px">Lobby</button></div>`;
  }

  const oppCard = oppActive ? `
    <div class="active-card">
      <div class="headline"><span class="name">${esc(oppActive.name)}</span><span>${oppActive.types.map(typeBadge).join(" ")} ${statusBadge(oppActive.status)}</span></div>
      <div class="hpbar ${hpClass(oppActive.hpPct)}"><div style="width:${oppActive.hpPct}%"></div></div>
      <div class="row muted" style="font-size:12px">${oppActive.hpPct}% HP ${boostBadges(oppActive.boosts)} ${volatileBadges(oppActive.volatiles)}</div>
      <div class="muted" style="font-size:12px">Revealed moves: ${oppActive.revealedMoves.length ? esc(oppActive.revealedMoves.join(", ")) : "none yet"}${oppActive.lostItem ? ` &middot; lost item: ${esc(oppActive.lostItem)}` : ""}</div>
    </div>` : `<div class="muted">No active Pok&eacute;mon</div>`;
  const oppTeam = opp.team.map((p) => p.revealed
    ? `<div class="mon-chip ${p.isActive ? "active" : ""} ${p.fainted ? "fainted" : ""}">${esc(p.name)} ${statusBadge(p.status)}<div class="hp-mini"><div style="width:${p.hpPct}%"></div></div><div class="muted">${p.hpPct}%</div></div>`
    : `<div class="mon-chip muted">???</div>`).join("");

  const myCard = `
    <div class="active-card">
      <div class="headline"><span class="name">${esc(myActive.name)}</span><span>${myActive.types.map(typeBadge).join(" ")} ${statusBadge(myActive.status)}</span></div>
      <div class="hpbar ${hpClass(100 * myActive.hp / myActive.maxhp)}"><div style="width:${100 * myActive.hp / myActive.maxhp}%"></div></div>
      <div class="row muted" style="font-size:12px">${myActive.hp} / ${myActive.maxhp} HP ${boostBadges(myActive.boosts)} ${volatileBadges(myActive.volatiles)}</div>
      <div class="muted" style="font-size:12px">${esc(myActive.abilityName)} &middot; ${esc(myActive.itemName || "no item")} &middot; ${STATS.slice(1).map((s) => `${STAT_NAMES[s]} ${myActive.stats[s]}`).join(" / ")}</div>
    </div>`;
  const myTeam = me.team.map((p) => `<div class="mon-chip ${p.isActive ? "active" : ""} ${p.fainted ? "fainted" : ""}">${esc(p.name)} ${statusBadge(p.status)}<div class="hp-mini"><div style="width:${100 * p.hp / p.maxhp}%"></div></div><div class="muted">${p.hp}/${p.maxhp}</div></div>`).join("");

  // actions
  const req = b.request;
  let actions = "";
  if (b.ended) actions = "";
  else if (b.chosen || req.kind === "wait") actions = `<div class="muted">Waiting for ${b.waitingFor.length ? esc(b.waitingFor.join(", ")) : "the opponent"}&hellip;</div>`;
  else {
    const legalMoves = new Map(req.actions.filter((a) => a.kind === "move").map((a) => [a.index, a]));
    const legalSwitch = new Set(req.actions.filter((a) => a.kind === "switch").map((a) => a.index));
    const recharge = req.actions.find((a) => a.kind === "recharge");
    let moves = "";
    if (req.kind === "move") {
      moves = `<div class="moves">` + myActive.moves.map((m, idx) => {
        const legal = legalMoves.has(idx);
        const info = S.dex.moves[m.id] || {};
        return `<button class="move-btn" data-act="move" data-index="${idx}" ${legal ? "" : "disabled"} title="${esc(info.desc || "")}">
          <span class="mname">${esc(m.name)}</span>
          <span class="mmeta">${typeBadge(m.type)} <span>${m.category}</span> <span>${m.category === "Status" ? "" : (m.basePower || "variable") + " Power"}</span> <span>${m.accuracy === true ? (NO_ACC_TARGETS.has(info.target) ? "" : "never misses") : m.accuracy + " Acc"}</span>${info.priority ? `<span>${info.priority > 0 ? "+" : ""}${info.priority} Priority</span>` : ""} <span>PP ${m.pp}/${m.maxpp}</span></span>
          ${info.summary ? `<span class="msum">${esc(info.summary)}</span>` : ""}</button>`;
      }).join("") + `</div>`;
      if (legalMoves.has(-1)) moves += `<div style="margin-top:8px"><button data-act="move" data-index="-1" class="danger">Struggle</button></div>`;
      if (recharge) moves += `<div style="margin-top:8px"><button data-act="recharge" class="primary">Recharge</button></div>`;
    }
    const switches = `<div class="switches">` + me.team.map((p) => {
      const legal = legalSwitch.has(p.position);
      return `<button data-act="switch" data-index="${p.position}" ${legal ? "" : "disabled"}>${esc(p.name)} <span class="muted">${p.hp}/${p.maxhp}</span></button>`;
    }).join("") + `</div>`;
    actions = `<h3>${req.kind === "switch" ? "Choose a replacement" : "Choose an action"}</h3>${moves}${switches}`;
  }

  const weather = b.weather ? `<span class="badge">${esc(b.weather)}${b.weatherTurns != null ? ` (${b.weatherTurns})` : ""}</span>` : "";
  return `
    ${banner}
    <div class="battle">
      <div>
        <div class="row" style="justify-content:space-between;margin-bottom:8px"><div><b>Turn ${b.turn}</b> ${weather}</div><div class="row"><span class="muted">vs ${esc(oppName)}</span><button class="small" data-act="back">Leave</button></div></div>
        <div class="card side">
          <h3>${esc(oppName)} ${conditionBadges(opp.conditions)}</h3>
          ${oppCard}
          <div class="team-row">${oppTeam}</div>
        </div>
        <div class="card side">
          <h3>${esc(S.name || "You")} ${conditionBadges(me.conditions)}${me.wish ? '<span class="badge">wish</span>' : ""}</h3>
          ${myCard}
          <div class="team-row">${myTeam}</div>
          <div class="actions">${actions}</div>
        </div>
      </div>
      <div class="card"><h3>Battle log</h3><div class="log" id="log">${S.log.map((l) => l.startsWith("--- Turn") ? `<div class="turn">${esc(l)}</div>` : `<div>${esc(l)}</div>`).join("")}</div></div>
    </div>`;
}

// ------------------------------------------------------------------ event binding
function bind() {
  const app = $("#app");
  app.onclick = async (ev) => {
    const mb = ev.target.closest("[data-modal]");
    if (mb) { openModal(mb.dataset.modal); return; }
    const el = ev.target.closest("[data-act]");
    if (!el || el.disabled || el.classList.contains("disabled")) return;
    const act = el.dataset.act;
    try {
      if (act === "bot" || act === "create-pvp") {
        S.name = ($("#name") && $("#name").value.trim()) || S.name || "Player";
        localStorage.setItem("pb.name", S.name);
        S.pendingMode = { mode: act === "bot" ? "bot" : "pvp", bot: el.dataset.bot || null };
        openRulesPage("lobby");
      }
      else if (act === "join-pvp") await joinRoom(($("#join-code").value || "").trim().toUpperCase());
      else if (act === "rules-back") {
        if (S.rulesReturn === "builder") { S.screen = "builder"; render(); }
        else { S.pendingMode = null; S.screen = "lobby"; render(); }
      }
      else if (act === "rules-reset") { applyPreset(S.rules.preset); await normalizeRules(); render(); }
      else if (act === "rules-continue") {
        await normalizeRules();
        if (S.rulesInfo && S.rulesInfo.problems && S.rulesInfo.problems.length) { toast("Fix the rule problems first"); render(); return; }
        if (S.rulesReturn === "builder" && S.room) {
          await api(`/api/room/${S.room.code}/rules`, "POST", { token: S.room.token, rules: S.rules });
          S.problems = []; S.validMsg = "";
          S.screen = "builder";
          await refresh(true);
          toast("Rules updated; teams must be validated again", true);
        } else if (S.pendingMode) {
          await createRoom(S.pendingMode.mode, S.pendingMode.bot);
          S.pendingMode = null;
        }
      }
      else if (act === "change-rules") openRulesPage("builder", !(S.view && S.view.rules && S.view.rules.canEdit));
      else if (act === "back") { stopPoll(); S.room = null; S.view = null; S.problems = []; S.screen = "lobby"; sessionStorage.removeItem("pb.room"); render(); }
      else if (act === "random-team") { const r = await api("/api/random_team", "POST", { rules: currentRules() }); S.team = r.team.map((s) => ({ ...s })); while (S.team.length < 6) S.team.push(null); saveTeam(); S.problems = []; render(); }
      else if (act === "clear-team") { S.team = [null, null, null, null, null, null]; saveTeam(); render(); }
      else if (act === "toggle-io") { S.showIO = !S.showIO; S.ioText = ""; render(); }
      else if (act === "export") { S.ioText = ""; render(); }
      else if (act === "import") importTeam($("#io").value);
      else if (act === "common") { const i = +el.dataset.slot; S.team[i] = commonSet(S.team[i].species); saveTeam(); render(); }
      else if (act === "random-slot") {
        const i = +el.dataset.slot;
        const used = new Set(S.team.filter(Boolean).map((s) => s.species));
        const cands = Object.keys(S.dex.species).filter((s) => !used.has(s) || (S.team[i] && S.team[i].species === s));
        S.team[i] = randomSet(cands[Math.floor(Math.random() * cands.length)]); saveTeam(); render();
      }
      else if (act === "clear-slot") { S.team[+el.dataset.slot] = null; saveTeam(); render(); }
      else if (act === "validate") await validateTeam();
      else if (act === "ready") await submitTeam();
      else if (act === "move") await sendAction({ kind: "move", index: +el.dataset.index });
      else if (act === "switch") await sendAction({ kind: "switch", index: +el.dataset.index });
      else if (act === "recharge") await sendAction({ kind: "recharge", index: 0 });
      else if (act === "new-battle") await newBattle();
    } catch (e) { toast(e.message); }
  };
  app.onchange = (ev) => {
    const el = ev.target;
    if (el.id === "name") { S.name = el.value.trim(); localStorage.setItem("pb.name", S.name); return; }
    if (el.id === "join-code") { S.joinCode = el.value; return; }
    if (el.id === "io") { S.ioText = el.value; return; }
    if (el.id === "rule-preset") { applyPreset(el.value); render(); normalizeRules().then(render).catch((e) => toast(e.message)); return; }
    if (el.dataset.rule) {
      const key = el.dataset.rule, t = el.dataset.vtype;
      let val;
      if (t === "boolean") val = el.checked;
      else if (t === "number") val = Number(el.value);
      else val = el.value;
      if (t === "number" && el.type === "radio") val = Number(el.value);   // numeric enum option (Spikes layers)
      S.rules.values[key] = val;
      render();
      normalizeRules().then(render).catch((e) => toast(e.message));       // server normalises dependants
      return;
    }
    const i = el.dataset.slot;
    if (i == null) return;
    const field = el.dataset.field;
    if (field === "species") {
      if (!el.value) S.team[i] = null;
      else if (!S.team[i] || S.team[i].species !== el.value) S.team[i] = commonSet(el.value);
    } else if (S.team[i]) {
      const set = S.team[i];
      if (field === "ability") set.ability = el.value;
      else if (field === "item") set.item = el.value || null;
      else if (field === "nature") set.nature = el.value;
      else if (field === "move") { set.moves[+el.dataset.k] = el.value || null; }
      else if (field === "ev") { set.evs[el.dataset.stat] = Math.max(0, Math.min(255, Number(el.value) || 0)); }
    }
    saveTeam();
    render();
  };
  const log = $("#log");
  if (log) log.scrollTop = log.scrollHeight;
}

function importTeam(text) {
  try {
    const arr = JSON.parse(text);
    if (!Array.isArray(arr)) throw new Error("expected a JSON array of sets");
    const team = arr.slice(0, 6).map((s) => ({ ...emptySet(s.species), ...s, moves: (s.moves || []).slice(0, 4), evs: { ...emptySet(null).evs, ...(s.evs || {}) } }));
    for (const s of team) if (!S.dex.species[s.species]) throw new Error(`unknown species ${s.species}`);
    while (team.length < 6) team.push(null);
    S.team = team; saveTeam(); S.problems = []; toast("Team imported", true); render();
  } catch (e) { toast("Import failed: " + e.message); }
}

// ------------------------------------------------------------------ flows
function enterRoom(r, bot) {
  S.room = { code: r.code, token: r.token, side: r.side, mode: r.mode, bot: bot || null };
  sessionStorage.setItem("pb.room", JSON.stringify(S.room));
  S.view = null; S.log = []; S.since = 0; S.problems = []; lastSig = null;
  S.screen = "builder";
  render();
  startPoll();
}
async function createRoom(mode, bot) {
  S.name = ($("#name") && $("#name").value.trim()) || S.name || "Player";
  localStorage.setItem("pb.name", S.name);
  const r = await api("/api/room", "POST", { mode, bot, name: S.name, rules: S.rules });
  enterRoom(r, bot);
}
async function joinRoom(code) {
  if (!code || code.length !== 4) throw new Error("Enter the 4-character room code");
  S.name = ($("#name") && $("#name").value.trim()) || S.name || "Player 2";
  localStorage.setItem("pb.name", S.name);
  const r = await api(`/api/room/${code}/join`, "POST", { name: S.name });
  enterRoom(r, null);
}
async function validateTeam(quiet = false) {
  const team = teamForServer();
  if (!team.length) { S.problems = ["Add at least one Pokemon"]; S.validMsg = ""; render(); return false; }
  const r = await api("/api/validate", "POST", { team, rules: currentRules() });
  S.problems = r.ok ? [] : r.problems;
  S.validMsg = r.ok && !quiet ? `Team is valid (${team.length} Pokemon).` : "";
  render();
  return r.ok;
}
async function submitTeam() {
  S.submittingTeam = true; render();
  try {
    const ok = await validateTeam(true);
    if (!ok) { toast("Team is not valid - fix the problems listed above before readying up."); return; }
    await api(`/api/room/${S.room.code}/team`, "POST", { token: S.room.token, team: teamForServer() });
    await refresh(true);
  } finally { S.submittingTeam = false; render(); }
}
async function sendAction(action) {
  await api(`/api/room/${S.room.code}/action`, "POST", { token: S.room.token, action });
  await refresh(true);
}
async function newBattle() {
  if (S.room.mode === "bot") {
    await createRoom("bot", S.room.bot || "random");   // rematch: same bot, same saved team
  } else {
    stopPoll(); S.room = null; S.view = null; S.screen = "lobby"; sessionStorage.removeItem("pb.room"); render();
    toast("Create or join a new room for a rematch", true);
  }
}

function viewSignature(v) {
  const b = v.battle;
  return JSON.stringify([v.phase, v.players, b && [b.logLength, b.chosen, b.request.kind, b.request.actions.length, b.ended, b.waitingFor, b.turn, b.phase]]);
}
let lastSig = null;
async function refresh(force = false) {
  if (!S.room) return;
  const v = await api(`/api/room/${S.room.code}/state?token=${encodeURIComponent(S.room.token)}&since=${S.since}`);
  const sig = viewSignature(v);
  S.view = v;
  let changed = force || sig !== lastSig;
  lastSig = sig;
  if (v.battle) {
    if (v.battle.log && v.battle.log.length) { S.log.push(...v.battle.log); S.since = v.battle.logLength; changed = true; }
    if (S.screen !== "battle") { S.screen = "battle"; changed = true; }
    if (v.battle.ended) stopPoll();
  }
  if (changed) render();   // don't clobber the team builder's inputs on idle polls
}
function startPoll() {
  stopPoll();
  S.poll = setInterval(() => refresh().catch((e) => { toast(e.message); stopPoll(); }), 700);
}
function stopPoll() { if (S.poll) { clearInterval(S.poll); S.poll = null; } }

// ------------------------------------------------------------------ modal: dictionary & rule book
const M = { open: null, tab: "pokemon", query: "", selected: null, rulesHtml: null };
const TABS = [["pokemon", "Pokemon"], ["moves", "Moves"], ["abilities", "Abilities"], ["items", "Items"], ["mechanics", "Mechanics"]];

function openModal(kind) { M.open = kind; renderModal(); }
function closeModal() { M.open = null; renderModal(); }
function matches(q, ...fields) { q = q.trim().toLowerCase(); return !q || fields.some((f) => String(f || "").toLowerCase().includes(q)); }

function renderModal() {
  const el = $("#modal");
  if (!M.open) { el.classList.add("hidden"); el.innerHTML = ""; return; }
  el.classList.remove("hidden");
  if (M.open === "rules") {
    el.innerHTML = `<div class="modal"><div class="modal-head"><h2>Rule book</h2><button data-mact="close">Close</button></div>
      <div class="modal-body">${M.rulesHtml || '<div class="muted">Loading&hellip;</div>'}</div></div>`;
    if (!M.rulesHtml) fetch("/static/rules.html").then((r) => r.text()).then((t) => { M.rulesHtml = t; if (M.open === "rules") renderModal(); });
    return;
  }
  el.innerHTML = `<div class="modal">
    <div class="modal-head"><h2>Dictionary</h2>
      <div class="tabs">${TABS.map(([id, l]) => `<button class="small ${M.tab === id ? "on" : ""}" data-mact="tab" data-tab="${id}">${l}</button>`).join("")}</div>
      <input id="dict-search" placeholder="Search&hellip;" value="${esc(M.query)}" style="width:200px">
      <button data-mact="close">Close</button></div>
    <div class="modal-body" id="dict-body">${renderDictBody()}</div></div>`;
  const inp = $("#dict-search");
  inp.oninput = () => { M.query = inp.value; $("#dict-body").innerHTML = renderDictBody(); };
}

function renderDictBody() {
  const d = S.dex, q = M.query;
  if (M.tab === "pokemon") {
    const list = Object.entries(d.species).filter(([id, sp]) => matches(q, sp.name, sp.types.join(" "), sp.abilities.map((a) => d.abilities[a].name).join(" ")))
      .sort((a, b) => a[1].name.localeCompare(b[1].name));
    if (!list.length) return `<div class="muted">No Pokemon match.</div>`;
    const selId = list.some(([id]) => id === M.selected) ? M.selected : list[0][0];
    const sp = d.species[selId];
    const u = sp.usage;
    const detail = `
      <div class="dict-detail">
        <h2>${esc(sp.name)} ${sp.types.map(typeBadge).join(" ")} <span class="badge">${esc(sp.tier || "")}</span>${u.usage != null ? `<span class="badge">${(u.usage * 100).toFixed(1)}% usage</span>` : ""}</h2>
        <div class="stats" style="margin:8px 0 12px">${STATS.map((s) => `<div>${STAT_NAMES[s]}<b>${sp.baseStats[s]}</b></div>`).join("")}</div>
        <h3>Abilities</h3>
        ${sp.abilities.map((a) => `<div class="term"><b>${esc(d.abilities[a].name)}${d.abilities[a].banned ? " (banned in OU)" : ""}</b> <span class="muted">${esc(d.abilities[a].desc || d.abilities[a].shortDesc)}</span></div>`).join("")}
        <h3 style="margin-top:12px">Common sets (Smogon usage)</h3>
        <div class="kv">
          <b>Moves</b><div>${u.moves.slice(0, 10).map(([m, w]) => `${esc(d.moves[m] ? d.moves[m].name : m)} <span class="muted">${Math.round(w * 100)}%</span>`).join(", ") || "-"}</div>
          <b>Items</b><div>${u.items.map(([i, w]) => `${esc(d.items[i] ? d.items[i].name : i)} <span class="muted">${Math.round(w * 100)}%</span>`).join(", ") || "-"}</div>
          <b>Spreads</b><div>${u.spreads.map((s) => `${s.nature} ${STATS.map((k) => s.evs[k]).join("/")} <span class="muted">${Math.round(s.share * 100)}%</span>`).join("<br>") || "-"}</div>
        </div>
        <h3 style="margin-top:12px">Legal moves in the pool (${sp.learnset.length})</h3>
        <div class="row" style="gap:4px">${sp.learnset.slice().sort((a, b) => d.moves[a].name.localeCompare(d.moves[b].name)).map((m) => `<span class="badge" title="${esc(moveLabel(m))}">${esc(d.moves[m].name)}</span>`).join("")}</div>
      </div>`;
    return `<div class="dict-layout">
      <div class="dict-list">${list.map(([id, s]) => `<button class="${id === selId ? "on" : ""}" data-mact="select" data-id="${id}">${esc(s.name)} <span class="muted">${s.types.join("/")}</span></button>`).join("")}</div>
      ${detail}</div>`;
  }
  if (M.tab === "moves") {
    const rows = Object.entries(d.moves).filter(([id, m]) => matches(q, m.name, m.type, m.category, m.summary, m.desc))
      .sort((a, b) => a[1].name.localeCompare(b[1].name));
    return `<table class="dict"><thead><tr><th>Move</th><th>Type</th><th>Category</th><th>Power</th><th>Acc</th><th>PP</th><th>Priority</th><th>Effect</th></tr></thead><tbody>
      ${rows.map(([id, m]) => `<tr><td><b>${esc(m.name)}</b><div class="muted" style="font-size:12px">${esc(m.desc)}</div></td><td>${typeBadge(m.type)}</td><td>${m.category}</td><td>${m.category === "Status" ? "-" : m.basePower || "-"}</td><td>${m.accuracy === true ? "never misses" : m.accuracy + "%"}</td><td>${m.pp}</td><td>${m.priority > 0 ? "+" + m.priority : m.priority || 0}</td><td>${esc(m.summary)}</td></tr>`).join("")}
      </tbody></table>${rows.length ? "" : '<div class="muted">No moves match.</div>'}`;
  }
  if (M.tab === "abilities") {
    const rows = Object.entries(d.abilities).filter(([id, a]) => matches(q, a.name, a.desc, (a.species || []).join(" ")))
      .sort((a, b) => a[1].name.localeCompare(b[1].name));
    return `<table class="dict"><thead><tr><th>Ability</th><th>Effect</th><th>Pokemon</th></tr></thead><tbody>
      ${rows.map(([id, a]) => `<tr><td><b>${esc(a.name)}</b>${a.banned ? '<div class="muted" style="font-size:12px">banned in OU</div>' : ""}</td><td>${esc(a.desc || a.shortDesc)}</td><td class="muted">${esc((a.species || []).join(", "))}</td></tr>`).join("")}
      </tbody></table>`;
  }
  if (M.tab === "items") {
    const rows = Object.entries(d.items).filter(([id, it]) => matches(q, it.name, it.desc)).sort((a, b) => a[1].name.localeCompare(b[1].name));
    return `<table class="dict"><thead><tr><th>Item</th><th>Effect</th></tr></thead><tbody>
      ${rows.map(([id, it]) => `<tr><td><b>${esc(it.name)}</b></td><td>${esc(it.desc || it.shortDesc)}</td></tr>`).join("")}
      </tbody></table>`;
  }
  // mechanics glossary
  const groups = new Map();
  if (!d.mechanics) return `<div class="problems">The server is running an older version. Restart it with <code>python -m web.server</code> and reload.</div>`;
  for (const m of d.mechanics) {
    if (!matches(q, m.group, m.term, m.text)) continue;
    if (!groups.has(m.group)) groups.set(m.group, []);
    groups.get(m.group).push(m);
  }
  if (!groups.size) return `<div class="muted">Nothing matches.</div>`;
  return `<div class="glossary">${[...groups].map(([g, terms]) => `<h3>${esc(g)}</h3>${terms.map((t) => `<div class="term"><b>${esc(t.term)}</b><span>${esc(t.text)}</span></div>`).join("")}`).join("")}</div>`;
}

function bindModal() {
  const el = $("#modal");
  el.onclick = (ev) => {
    if (ev.target === el) { closeModal(); return; }
    const b = ev.target.closest("[data-mact]");
    if (!b) return;
    const act = b.dataset.mact;
    if (act === "close") closeModal();
    else if (act === "tab") { M.tab = b.dataset.tab; M.selected = null; renderModal(); }
    else if (act === "select") { M.selected = b.dataset.id; $("#dict-body").innerHTML = renderDictBody(); }
  };
  document.querySelectorAll("[data-modal]").forEach((b) => { b.onclick = () => openModal(b.dataset.modal); });
  document.addEventListener("keydown", (ev) => { if (ev.key === "Escape" && M.open) closeModal(); });
}

// ------------------------------------------------------------------ init
(async function init() {
  render();
  bindModal();
  try {
    [S.dex, S.info, S.schema] = await Promise.all([api("/api/dex"), api("/api/info").catch(() => null), api("/api/rules/schema")]);
    if (S.rules && !S.schema.presets[S.rules.preset]) S.rules = null;   // stale saved rules
  } catch (e) { $("#app").innerHTML = `<div class="card problems">Failed to load data: ${esc(e.message)}</div>`; return; }
  if (!S.dex.mechanics) toast("The server is running an older version - restart 'python -m web.server' and reload.");
  // resume a room from this tab if the page was reloaded
  try {
    const saved = JSON.parse(sessionStorage.getItem("pb.room") || "null");
    if (saved) { S.room = saved; S.screen = "builder"; await refresh(true); startPoll(); }
  } catch (e) { S.room = null; sessionStorage.removeItem("pb.room"); S.screen = "lobby"; }
  render();
})();
