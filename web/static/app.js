/* Gen 3 battle web client: lobby -> team builder -> battle.  Vanilla JS, talks to web/server.py.
   Note: this file is intentionally ASCII-only; use HTML entities for special characters. */
"use strict";

const S = {
  screen: "lobby",
  dex: null,
  info: null,
  name: localStorage.getItem("pb.name") || "",
  room: null,                       // {code, token, side, mode, bot}
  team: [null, null, null, null, null, null],   // loaded per generation by ensureDex()
  dexGen: null,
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
  selector: localStorage.getItem("pb.selector") || "random",   // team builder in use
  analyzer: localStorage.getItem("pb.analyzer") || "",         // "" = opponent analysis off
  predictor: localStorage.getItem("pb.predictor") || "",
  verifier: localStorage.getItem("pb.verifier") || "",
  rating: Number(localStorage.getItem("pb.rating") || 1500),
  metaInfo: null,
  metaKey: "",
  checkedRules: "",                 // ruleset the last team validation ran against
};

function loadRules() {
  try {
    const r = JSON.parse(localStorage.getItem("pb.rules") || "null");
    if (r && r.preset && r.values) return r;
  } catch (e) { /* ignore */ }
  return null;
}
function saveRules() { if (S.rules) localStorage.setItem("pb.rules", JSON.stringify(S.rules)); }
const BAN_CATS = ["bannedSpecies", "bannedMoves", "bannedItems", "bannedAbilities"];
/* rules object as sent to the server: preset, values and the custom ban lists */
function rulesFrom(r) {
  const values = { ...(r.values || {}) };
  for (const [k, v] of Object.entries(values)) {
    if (Array.isArray(v)) values[k] = v.slice();
    else if (v && typeof v === "object") values[k] = { ...v };
  }
  const out = { preset: r.preset, values };
  for (const c of BAN_CATS) out[c] = Array.isArray(r[c]) ? r[c].slice() : [];
  return out;
}
/* Fit saved rules to the current schema: unknown preset -> drop; unknown fields removed, missing ones from the preset. */
function reconcileRules(r) {
  if (!r || !S.schema || !S.schema.presets[r.preset]) return null;
  const known = new Set(S.schema.fields.map((f) => f.key));
  const values = { ...S.schema.presets[r.preset].values };
  for (const [k, v] of Object.entries(r.values || {})) if (known.has(k)) values[k] = v;
  const out = rulesFrom({ ...r, values });
  localStorage.setItem("pb.rules", JSON.stringify(out));
  return out;
}
/* rules currently governing the room (from the server view) or being edited */
function currentRules() {
  if (S.view && S.view.rules) return rulesFrom(S.view.rules);
  return S.rules || { preset: "gen3_ou", values: S.schema ? S.schema.presets.gen3_ou.values : {} };
}
function rv(key) { const r = currentRules(); return r.values ? r.values[key] : undefined; }

const STATS = ["hp", "atk", "def", "spa", "spd", "spe"];
const STAT_NAMES = { hp: "HP", atk: "Atk", def: "Def", spa: "SpA", spd: "SpD", spe: "Spe" };
const STATUS_NAMES = { brn: "BRN", par: "PAR", psn: "PSN", tox: "TOX", slp: "SLP", frz: "FRZ" };
const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// ------------------------------------------------------------------ persistence / api
/* {gen, chart} of the pool in force: the room's rules if in a room, else the rules being edited */
function currentPool() {
  if (S.view && S.view.rules && S.view.rules.gen) return { gen: S.view.rules.gen, chart: S.view.rules.chart || null };
  const v = (S.rules && S.rules.values) || {};
  return { gen: Number(String(v.species_pool || "gen3").slice(3)) || 3, chart: v.type_chart || null };
}
function currentGen() { return currentPool().gen; }
const poolKey = (gen, chart) => `${gen}/${chart || "default"}`;
function loadTeam(gen) {
  gen = gen || 3;
  try {
    const t = JSON.parse(localStorage.getItem(`pb.team.gen${gen}`) || "null");
    if (Array.isArray(t) && t.length === 6) return t;
  } catch (e) { /* ignore */ }
  return [null, null, null, null, null, null];
}
function teamSize() { return Math.max(1, Math.min(6, Number(rv("team_size")) || 6)); }
/* Filled slots first (a saved team can have holes, e.g. slot 4 empty but slot 5 filled), always 6 entries stored */
/* A team saved under other rules (e.g. a gen 1-2 usage spread of 252 everywhere) is brought within the EV caps
   of the current stat formula. Returns true when anything changed. */
function legalizeTeam() {
  if (!S.dex || rv("stat_formula") !== "iv_ev_nature") return false;
  let changed = false;
  for (const set of S.team || []) {
    if (!set || !S.dex.species[set.species]) continue;
    const evs = set.evs || {};
    const over = STATS.some((k) => Number(evs[k] || 0) > 255) || STATS.reduce((a, k) => a + Number(evs[k] || 0), 0) > 510;
    if (!over) continue;
    const ls = legalSpread(S.dex.species[set.species], set.nature || "hardy", evs);
    set.evs = ls.evs; changed = true;
  }
  return changed;
}
function compactTeam() {
  const filled = (S.team || []).filter(Boolean);
  S.team = filled.concat(Array(Math.max(0, 6 - filled.length)).fill(null)).slice(0, Math.max(6, filled.length));
}
function saveTeam() {
  compactTeam();
  localStorage.setItem(`pb.team.gen${currentGen()}`, JSON.stringify(S.team));
  S.problems = []; S.validMsg = ""; S.checkedRules = "";   // validation results are stale once the team changes
}
const DEXES = {};                        // "gen/chart" -> /api/dex payload
async function fetchDex(gen, chart) {
  const key = poolKey(gen, chart);
  if (!DEXES[key]) DEXES[key] = await api(`/api/dex?gen=${gen}${chart ? `&chart=${encodeURIComponent(chart)}` : ""}`);
  return DEXES[key];
}
async function ensureDex(gen, chart) {
  gen = gen || 3;
  const key = poolKey(gen, chart);
  const d = await fetchDex(gen, chart);
  if (S.dexKey !== key) {
    const genChanged = S.dexGen !== gen;
    S.dex = d;
    S.dexKey = key;
    S.dexGen = gen;
    if (genChanged) { S.team = loadTeam(gen); compactTeam(); }
    S.problems = []; S.validMsg = "";
  }
  return S.dex;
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
function toast(msg, ok = false, ms = 3500) {
  const el = $("#toast");
  el.textContent = msg;
  el.className = "toast" + (ok ? " ok" : "");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), ms);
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
/* Usage spreads of the gen 1-2 pools report maxed stat experience as 252 in every stat; under the IV/EV formula
   that would break the 510 cap, so fall back to a standard legal spread (same rule as engine/team.py) */
function legalSpread(sp, nature, evs) {
  const out = {};
  for (const k of STATS) out[k] = Math.max(0, Math.min(255, Number(evs[k] || 0)));
  const total = STATS.reduce((a, k) => a + out[k], 0);
  if (rv("stat_formula") !== "iv_ev_nature" || total <= 510) return { nature, evs: out };
  const atk = sp.baseStats.atk >= sp.baseStats.spa ? "atk" : "spa";
  return { nature, evs: { hp: 252, atk: 0, def: 0, spa: 0, spd: 0, spe: 4, [atk]: 252 } };
}
function commonSet(speciesId) {
  const sp = S.dex.species[speciesId];
  const u = sp.usage;
  const set = emptySet(speciesId);
  const abilities = u.abilities.filter(([a]) => sp.abilities.includes(a) && !S.dex.abilities[a].banned);
  set.ability = !sp.abilities.length ? "" : abilities.length ? abilities[0][0] : sp.abilities.find((a) => !S.dex.abilities[a].banned) || sp.abilities[0];
  set.item = !Object.keys(S.dex.items).length ? null : u.items.length ? u.items[0][0] : (S.dex.items.leftovers ? "leftovers" : null);
  set.moves = pickMoves(u.moves, sp.learnset, () => 0);
  if (u.spreads.length) { const ls = legalSpread(sp, u.spreads[0].nature.toLowerCase(), u.spreads[0].evs); set.nature = ls.nature; set.evs = ls.evs; }
  return set;
}
function randomSet(speciesId) {
  const sp = S.dex.species[speciesId];
  const u = sp.usage;
  const set = emptySet(speciesId);
  const abilities = u.abilities.filter(([a]) => sp.abilities.includes(a) && !S.dex.abilities[a].banned);
  set.ability = !sp.abilities.length ? "" : abilities.length ? abilities[weightedIndex(abilities)][0] : sp.abilities[0];
  const usableItems = u.items.filter(([i]) => S.dex.items[i]);
  set.item = !Object.keys(S.dex.items).length ? null : usableItems.length ? usableItems[weightedIndex(usableItems)][0] : (S.dex.items.leftovers ? "leftovers" : null);
  set.moves = pickMoves(u.moves, sp.learnset, weightedIndex);
  if (u.spreads.length) {
    const sp2 = u.spreads[weightedIndex(u.spreads.map((s) => [s, s.share]))];
    const ls = legalSpread(sp, sp2.nature.toLowerCase(), sp2.evs); set.nature = ls.nature; set.evs = ls.evs;
  }
  return set;
}
// Showdown's standard IVs (gen 3+) / DVs (gen 2) for a typed Hidden Power, as engine/hidden_power.py applies them
const HP_IVS = { Bug: { atk: 30, def: 30, spd: 30 }, Dark: {}, Dragon: { atk: 30 }, Electric: { spa: 30 },
  Fighting: { def: 30, spa: 30, spd: 30, spe: 30 }, Fire: { atk: 30, spa: 30, spe: 30 },
  Flying: { hp: 30, atk: 30, def: 30, spa: 30, spd: 30 }, Ghost: { def: 30, spd: 30 }, Grass: { atk: 30, spa: 30 },
  Ground: { spa: 30, spd: 30 }, Ice: { atk: 30, def: 30 }, Poison: { def: 30, spa: 30, spd: 30 },
  Psychic: { atk: 30, spe: 30 }, Rock: { def: 30, spd: 30, spe: 30 }, Steel: { spd: 30 }, Water: { atk: 30, def: 30, spa: 30 } };
const HP_DVS = { Bug: { atk: 13, def: 13 }, Dark: {}, Dragon: { def: 14 }, Electric: { atk: 14 }, Fighting: { atk: 12, def: 12 },
  Fire: { atk: 14, def: 12 }, Flying: { atk: 12, def: 13 }, Ghost: { atk: 13, def: 14 }, Grass: { atk: 14, def: 14 },
  Ground: { atk: 12 }, Ice: { def: 13 }, Poison: { atk: 12, def: 14 }, Psychic: { def: 12 }, Rock: { atk: 13, def: 12 },
  Steel: { atk: 13 }, Water: { atk: 14, def: 13 } };
function battleIvs(set, dvs) {
  // IVs the battle will use: all 31 (DV 15), or a typed Hidden Power's standard spread
  const id = (set.moves || []).find((m) => m && m !== "hiddenpower" && /^hiddenpower/.test(m) && S.dex.moves[m]);
  if (!id) return null;
  const hp = S.dex.moves[id];
  if (!dvs) return { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31, ...HP_IVS[hp.type] };
  const d = { atk: 15, def: 15, spe: 15, spa: 15, ...HP_DVS[hp.type] };
  const hpDv = ((d.atk & 1) << 3) | ((d.def & 1) << 2) | ((d.spe & 1) << 1) | (d.spa & 1);
  return { hp: 2 * hpDv, atk: 2 * d.atk, def: 2 * d.def, spa: 2 * d.spa, spd: 2 * d.spa, spe: 2 * d.spe };
}
function calcStats(set) {
  const sp = S.dex.species[set.species];
  const nat = S.dex.natures[set.nature] || {};
  const L = rv("level") || 100;
  const dvs = rv("stat_formula") === "dv_statexp";
  const ivs = battleIvs(set, dvs) || {};
  const iv = (s) => (ivs[s] !== undefined ? ivs[s] : 31);
  const out = {};
  for (const s of STATS) {
    const base = sp.baseStats[s], ev = Number(set.evs[s] || 0);
    if (dvs) {
      const raw = Math.floor(((base + Math.floor(iv(s) / 2)) * 2 + 63) * L / 100);   // maxed stat experience: +63
      out[s] = s === "hp" ? raw + L + 10 : raw + 5;
    } else if (s === "hp") out[s] = Math.floor((2 * base + iv(s) + Math.floor(ev / 4)) * L / 100) + L + 10;
    else {
      let v = Math.floor((2 * base + iv(s) + Math.floor(ev / 4)) * L / 100) + 5;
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
function moveLabel(id, dex) {
  const m = (dex || S.dex).moves[id];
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
  const brandRules = S.view && S.view.rules ? S.view.rules.summary : (S.rules && S.schema && S.schema.presets[S.rules.preset] ? S.schema.presets[S.rules.preset].label : "");
  $("#brand").textContent = brandRules ? `${brandRules} Battle` : "Pokemon Battle";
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
        <div class="field welcome-name">
          <label>Your name</label>
          <div class="row welcome-name-row">
            <input id="name" value="${esc(S.name)}" placeholder="Player" maxlength="24">
            <div class="muted">Your team is saved in this browser. Build it after picking a mode.</div>
          </div>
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
      </div>
    </div>`;
}

// ------------------------------------------------------------------ rules page
function requirementsMet(field, values) {
  return Object.entries(field.requires || {}).every(([dep, allowed]) => allowed.includes(values[dep]));
}
function optionRequirementsMet(opt, values) {
  return Object.entries(opt.requires || {}).every(([dep, allowed]) => allowed.includes(values[dep]));
}
function requirementText(field) {
  return Object.entries(field.requires || {}).map(([dep, allowed]) => {
    const f = S.schema.fields.find((x) => x.key === dep);
    const labels = allowed.map((v) => { const o = (f.options || []).find((x) => x.value === v); return o ? o.label : String(v); });
    return `${f.label}: ${labels.join(" or ")}`;
  }).join("; ");
}
function optionRequirementText(opt) {
  return Object.entries(opt.requires || {}).map(([dep, allowed]) => {
    const f = S.schema.fields.find((x) => x.key === dep);
    const labels = allowed.map((v) => { const o = (f.options || []).find((x) => x.value === v); return o ? o.label : String(v); });
    return `${f.label}: ${labels.join(" or ")}`;
  }).join("; ");
}

/* "Modified pool" note: what the type chart removed or retyped relative to the pool's native data */
function modificationsNote(dex) {
  const m = dex && dex.modifications;
  if (!m) return "";
  const parts = [];
  const retS = Object.entries(m.retypedSpecies || {}), retM = Object.entries(m.retypedMoves || {});
  if (m.removedSpecies.length) parts.push(`<b>removed Pokemon:</b> ${esc(m.removedSpecies.join(", "))}`);
  if (retS.length) parts.push(`<b>retyped Pokemon:</b> ${retS.map(([n, t]) => esc(`${n} (${t.from.join("/")} -> ${t.to.join("/")})`)).join(", ")}`);
  if (m.removedMoves.length) parts.push(`<b>removed moves:</b> ${esc(m.removedMoves.join(", "))}`);
  if (retM.length) parts.push(`<b>retyped moves:</b> ${retM.map(([n, t]) => esc(`${n} (${t.from} -> ${t.to})`)).join(", ")}`);
  if (!parts.length) return "";
  return `<div class="card sub muted" style="font-size:12px">Modified pool &mdash; the ${dex.typeNames.length}-type chart lacks types the gen ${dex.gen} pool uses: ${parts.join("; ")}.</div>`;
}

/* Custom tier: pick individual Pokemon / moves / held items / abilities to ban from the selected pool. */
const BAN_DEFS = [
  ["bannedSpecies", "Pokemon", "species"], ["bannedMoves", "Moves", "moves"],
  ["bannedItems", "Held items", "items"], ["bannedAbilities", "Abilities", "abilities"],
];
function renderCustomBans(r, ro) {
  const gen = Number(String(r.values.species_pool || "gen3").slice(3)) || 3, chart = r.values.type_chart || null;
  const key = poolKey(gen, chart), d = DEXES[key];
  if (!d) {
    fetchDex(gen, chart).then(() => { if (S.screen === "rules") render(); }).catch((e) => toast(e.message));
    return `<div class="rule-row wide"><div class="rule-label"><b>Custom bans</b><div class="muted">Loading the pool&hellip;</div></div></div>`;
  }
  const rows = BAN_DEFS.map(([cat, label, coll]) => {
    const pool = d[coll] || {};
    const ids = Object.keys(pool);
    if (!ids.length) return "";
    const banned = r[cat] || [];
    const chips = banned.map((id) => `<span class="chip">${esc(pool[id] ? pool[id].name : id)}${ro ? "" : ` <button class="x" data-act="unban" data-cat="${cat}" data-id="${esc(id)}" title="Remove">&times;</button>`}</span>`).join("");
    const listId = `ban-list-${coll}`;
    const options = ids.filter((id) => !banned.includes(id)).sort((a, b) => pool[a].name.localeCompare(pool[b].name)).map((id) => `<option value="${esc(pool[id].name)}"></option>`).join("");
    return `<div class="ban-row"><b>${label}</b>
      <div class="ban-body"><div class="chips">${chips || '<span class="muted">none banned</span>'}</div>
      ${ro ? "" : `<input list="${listId}" data-ban="${cat}" data-coll="${coll}" placeholder="Type a name to ban&hellip;" style="width:220px"><datalist id="${listId}">${options}</datalist>`}</div></div>`;
  }).join("");
  return `<div class="rule-row wide"><div class="rule-label"><b>Custom bans</b>
      <div class="muted" style="font-size:12px">Ban individual Pokemon, moves, held items or abilities from the gen ${gen} pool. These apply on top of the generation's standard combination bans; species tiers are ignored in the custom tier.</div></div>
      <div class="rule-control bans">${rows}</div></div>`;
}

const RULE_COLUMNS = [
  ["Core mechanics", "Status conditions", "Weather and hazards", "Format and team building", "Bag items (consumables)"],
  ["Damage and accuracy", "Move behaviour", "Clauses"],
];

function renderRules() {
  const sc = S.schema;
  if (!sc) return `<div class="card">Loading rules&hellip;</div>`;
  if (!S.rules) S.rules = rulesFrom({ preset: "gen3_ou", values: sc.presets.gen3_ou.values });
  const r = S.rules, ro = S.rulesReadOnly;
  const info = S.rulesInfo || {};
  const presetOpts = Object.entries(sc.presets).map(([k, p]) => `<option value="${k}" ${r.preset === k ? "selected" : ""}>${esc(p.label)}</option>`).join("");
  const note = sc.presets[r.preset] && sc.presets[r.preset].note;
  const derived = new Set(info.derived || []);
  const renderGroup = (g) => {
    const fields = sc.fields.filter((f) => f.group === g);
    const rows = fields.map((f) => {
      const v = r.values[f.key];
      const met = requirementsMet(f, r.values);
      const isDerived = derived.has(f.key);
      const dis = ro || !met || (!f.engine && f.type !== "enum");
      let control = "";
      if (f.type === "enum") {
        control = f.options.map((o) => {
          const unavailable = (!f.engine && o.value !== f.default) || o.available === false;
          const optDis = ro || unavailable || (!met && o.value !== f.default);
          return `<label class="opt ${optDis ? "off" : ""}" title="${esc(o.desc)}">
            <input type="radio" name="rule-${f.key}" value="${esc(String(o.value))}" data-rule="${f.key}" data-vtype="${typeof o.value}" ${String(v) === String(o.value) ? "checked" : ""} ${optDis ? "disabled" : ""}>
            ${esc(o.label)}${unavailable ? ' <span class="muted">(not available yet)</span>' : ""}${o.desc ? `<div class="opt-desc">${esc(o.desc)}</div>` : ""}</label>`;
        }).join("");
      } else if (f.type === "bool") {
        control = `<label class="opt ${dis ? "off" : ""}"><input type="checkbox" data-rule="${f.key}" data-vtype="boolean" ${v ? "checked" : ""} ${dis ? "disabled" : ""}> ${v ? "On" : "Off"}</label>`;
      } else if (f.type === "flags") {
        const selected = new Set(v || []);
        control = f.options.map((o) => {
          const unavailable = o.available === false || !optionRequirementsMet(o, r.values);
          const optDis = ro || unavailable || !met;
          const need = o.requires && Object.keys(o.requires).length && unavailable ? ` <span class="muted">(requires ${esc(optionRequirementText(o))})</span>` : "";
          return `<label class="opt ${optDis ? "off" : ""}" title="${esc(o.desc)}">
            <input type="checkbox" data-rule="${f.key}" data-vtype="flags" value="${esc(String(o.value))}" ${selected.has(o.value) ? "checked" : ""} ${optDis ? "disabled" : ""}>
            ${esc(o.label)}${need}${o.desc ? `<div class="opt-desc">${esc(o.desc)}</div>` : ""}</label>`;
        }).join("");
      } else if (f.type === "counts") {
        const counts = v || {};
        const total = Object.values(counts).reduce((a, n) => a + n, 0);
        const groups = [...new Set(f.options.map((o) => o.group || ""))];
        control = `<div class="counts ${dis ? "off" : ""}">${groups.map((g) => `<div class="count-group"><h4>${esc(g || "Items")}</h4>${
          f.options.filter((o) => (o.group || "") === g).map((o) => `<label class="count">
            <input type="number" data-rule="${f.key}" data-vtype="count" data-item="${esc(String(o.value))}" value="${counts[o.value] || 0}" min="0" max="${f.max}" ${dis ? "disabled" : ""}>
            <span><b>${esc(o.label)}</b><small>${esc(o.desc)}</small></span></label>`).join("")}</div>`).join("")}</div>
          <div class="muted" style="font-size:12px;margin-top:6px">${met ? `${total} item${total === 1 ? "" : "s"} per player (0 = not allowed, at most ${f.max} of each).` : "Turn on consumable items above to choose the bag."}</div>`;
      } else {
        control = `<input type="number" data-rule="${f.key}" data-vtype="number" value="${v}" min="${f.min}" max="${f.max}" ${dis ? "disabled" : ""} style="width:110px">`;
      }
      const req = f.requires && Object.keys(f.requires).length ? `<div class="muted" style="font-size:11px">Requires ${esc(requirementText(f))}${met ? "" : " &mdash; currently unavailable"}</div>` : "";
      const der = isDerived ? `<div class="derived">Set automatically because a prerequisite is off.</div>` : "";
      const wide = f.type === "counts" || f.type === "flags";
      return `<div class="rule-row ${met ? "" : "unmet"} ${wide ? "wide" : ""}"><div class="rule-label"><b>${esc(f.label)}</b><div class="muted" style="font-size:12px">${esc(f.desc)}</div>${req}${der}</div><div class="rule-control">${control}</div></div>`;
    }).join("");
    const extra = g === "Format and team building" && r.values.tier === "custom" ? renderCustomBans(r, ro) : "";
    return `<div class="card"><h3>${esc(g)}</h3>${rows}${extra}</div>`;
  };
  // two explicit columns, ordered so their heights roughly match (clauses is by far the longest group)
  const layout = RULE_COLUMNS.map((col) => col.filter((g) => sc.groups.includes(g)));
  const leftover = sc.groups.filter((g) => !RULE_COLUMNS.flat().includes(g));
  layout[0].push(...leftover);
  const groups = layout.map((col) => `<div class="col">${col.map(renderGroup).join("")}</div>`).join("");
  const chartOpt = (sc.fields.find((f) => f.key === "type_chart") || { options: [] }).options.find((o) => o.value === r.values.type_chart);
  const chartBadge = chartOpt ? `<span class="badge">${esc(chartOpt.label.split(",")[0])} chart</span>` : "";
  const backLabel = S.rulesReturn === "builder" ? "&larr; Team builder" : "&larr; Lobby";
  const cont = ro ? "" : `<button class="primary" data-act="rules-continue">${S.rulesReturn === "builder" ? "Apply rules" : "Continue to team builder"}</button>`;
  return `
    <div class="col">
      <div class="row" style="justify-content:space-between">
        <h2 style="margin:0">Battle rules${ro ? ' <span class="muted">(read-only, set by the room creator)</span>' : ""}</h2>
        <div class="row"><button data-act="rules-back">${backLabel}</button>
          <button data-act="rules-random" ${ro ? "disabled" : ""} title="Draw a uniformly random legal value for every implemented rule">Random rules</button>
          <button data-act="rules-reset" ${ro ? "disabled" : ""}>Reset to preset</button>${cont}</div>
      </div>
      <div class="card sub">
        <div class="rules-head"><span class="muted">Preset</span><select id="rule-preset" ${ro ? "disabled" : ""}>${presetOpts}</select>
          <span>Effective: <b>${esc(info.summary || sc.presets[r.preset].label)}</b></span>${info.mechanics ? `<span class="badge">${esc(info.mechanics)} mechanics</span>` : ""}<span class="badge">gen ${esc(String(r.values.species_pool || "").slice(3) || "3")} pool</span>${chartBadge}</div>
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
    S.rules = rulesFrom(r.rules);
    S.rulesInfo = { summary: r.summary, derived: r.derived, mechanics: r.mechanics, problems: [] };
  } else {
    S.rulesInfo = { ...(S.rulesInfo || {}), problems: r.problems };
  }
  saveRules();
}
function openRulesPage(returnTo, readOnly = false) {
  S.rulesReturn = returnTo;
  S.rulesReadOnly = readOnly;
  if (readOnly && S.view && S.view.rules) S.rules = rulesFrom(S.view.rules);
  if (!S.rules) S.rules = rulesFrom({ preset: "gen3_ou", values: S.schema.presets.gen3_ou.values });
  S.screen = "rules";
  render();
  normalizeRules().then(render).catch((e) => toast(e.message));
}
function applyPreset(preset) {
  S.rules = rulesFrom({ preset, values: S.schema.presets[preset].values });
  S.rulesInfo = null;
}

/* Random ruleset: each implemented field is drawn independently, then
   normalised so contradictory combinations cannot be submitted. */
async function randomRules() {
  const r = await api("/api/rules/random", "POST", {});
  S.rules = rulesFrom(r.rules);
  S.rulesInfo = { summary: r.summary, derived: r.derived, mechanics: r.mechanics, problems: [] };
  saveRules();
  const p = currentPool();
  await ensureDex(p.gen, p.chart);        // the pool may have changed with the preset
  render();
  toast(`Random rules: ${r.summary}`, true);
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
    roomInfo = "";   // the opponent bot is picked in the top bar (renderBotBox)
  }
  const ready = v && v.players[room.side] && v.players[room.side].ready;
  // only the rules' team size is shown; a filled slot beyond it stays visible so it can be removed
  if (legalizeTeam()) { localStorage.setItem(`pb.team.gen${currentGen()}`, JSON.stringify(S.team)); }
  const size = teamSize();
  const slots = S.team.map((set, i) => (i < size || set ? renderSlot(set, i, ready) : "")).join("");
  const rules = v && v.rules;
  const rulesBar = rules ? `<div class="card sub row" style="justify-content:space-between">
      <div>Rules: <b>${esc(rules.summary)}</b> <span class="badge">${esc(rules.mechanics)} mechanics</span>
        <span class="badge">gen ${rules.gen} pool</span><span class="badge">${S.dex.typeNames.length}-type chart</span>
        ${(() => { const n = BAN_CATS.reduce((a, c) => a + ((rules[c] || []).length), 0); return n ? `<span class="badge" title="${esc(BAN_CATS.flatMap((c) => rules[c] || []).join(", "))}">${n} custom ban${n === 1 ? "" : "s"}</span>` : ""; })()}
        ${rv("bag_items") ? '<span class="badge">bag items</span>' : ""}
        ${rv("abilities") === false ? '<span class="badge">no abilities</span>' : ""}${rv("held_items") === false ? '<span class="badge">no items</span>' : ""}
        ${rv("stat_formula") === "dv_statexp" ? '<span class="badge">DVs, no natures/EVs</span>' : ""}</div>
      <button data-act="change-rules" ${ready ? "disabled" : ""}>${rules.canEdit ? "Change rules" : "View rules"}</button>
    </div>${modificationsNote(S.dex)}` : "";
  return `
    <div class="col">
      <div class="row" style="justify-content:space-between">
        <h2 style="margin:0">Team builder</h2>
        <div class="row">
          <button data-act="back">&larr; Lobby</button>
          ${renderBotBox(ready)}
          <button data-act="clear-team" ${ready ? "disabled" : ""}>Clear</button>
          <button data-act="random-team" ${ready ? "disabled" : ""} title="Draw a whole random team that is legal under these rules (team size, bans, clauses), from usage statistics">Random team</button>
          <button data-act="fill-team" data-selector="heuristic" ${ready ? "disabled" : ""} title="Build a team with the heuristic team selector: coverage, resistances, roles and the predicted metagame under these rules">Suggested team</button>
          <button data-act="toggle-io">${S.showIO ? "Hide" : "Import / Export"}</button>
          <button data-act="validate" ${ready || S.submittingTeam ? "disabled" : ""}>Validate</button>
          <button data-act="ready" class="primary" ${ready || S.submittingTeam ? "disabled" : ""}>${ready ? "Ready &mdash; waiting&hellip;" : "Ready"}</button>
        </div>
      </div>
      ${rulesBar}
      ${roomInfo}
      ${S.showIO ? `<div class="card"><label>Team JSON (edit and click Import, or copy to save)</label><textarea class="io" id="io">${esc(S.ioText || JSON.stringify(teamForServer(), null, 1))}</textarea>
        <div class="row" style="margin-top:8px"><button data-act="import">Import</button><button data-act="export">Refresh export</button></div></div>` : ""}
      ${S.problems.length ? `<div class="card problems"><b>Team is not valid${S.checkedRules ? ` for ${esc(S.checkedRules)}` : ""}:</b>\n${esc(S.problems.join("\n"))}</div>` : ""}
      ${S.validMsg ? `<div class="card valid">${esc(S.validMsg)}</div>` : ""}
      ${renderMetaCard()}
      <div class="slots">${slots}</div>
    </div>`;
}

/* Opponent bot picker for bot rooms (top bar of the team builder): Random / Max Damage / Greedy / Trained.
   Changeable until you press Ready; the new bot builds its own team. */
function renderBotBox(locked) {
  const room = S.room, v = S.view;
  if (!room || room.mode !== "bot") return "";
  const botId = (v && v.botId) || room.bot;
  const opts = (S.dex.bots || []).map((bt) => `<button class="seg ${bt.id === botId ? "on" : ""}" data-act="set-bot" data-bot="${esc(bt.id)}"
      title="${esc(bt.description)}" ${locked || !bt.available ? "disabled" : ""}>${esc(bt.name.replace(/ Bot$/, ""))}${bt.available ? "" : " (soon)"}</button>`).join("");
  return `<span class="segmented" title="The bot you will battle; change it until you press Ready">
    <span class="seg-label">Opponent bot</span>${opts}</span>`;
}

function renderMetaCard() {
  const key = JSON.stringify(currentRules());
  if (S.metaKey !== key) {
    S.metaKey = key;
    S.metaInfo = null;
    api("/api/meta", "POST", { meta: "heuristic", rules: currentRules(), limit: 10 })
      .then((r) => { if (S.metaKey === key) { S.metaInfo = r; render(); } })
      .catch((e) => { if (S.metaKey === key) { S.metaInfo = { error: e.message }; render(); } });
  }
  const m = S.metaInfo;
  if (!m) return `<div class="card"><h3>Predicted metagame</h3><div class="muted">Estimating usage under these rules&hellip;</div></div>`;
  if (m.error) return `<div class="card"><h3>Predicted metagame</h3><div class="problems">${esc(m.error)}</div></div>`;
  const rows = (m.species || []).slice(0, 8).map((s) =>
    `<div class="pred-row"><span class="pn">${esc(s.name)}</span>${probBar(s.share)}
      <span class="pp" title="predicted share / Smogon usage">${s.share}% / ${s.usageShare}%</span></div>`).join("");
  const notes = (m.notes || []).map((n) => `<div class="muted" style="font-size:11px">${esc(n)}</div>`).join("");
  return `<div class="card analysis">
    <div class="row" style="justify-content:space-between"><h3 style="margin:0">Predicted metagame</h3>
      <span class="muted" style="font-size:11px">${esc(m.metaName || m.meta)} &middot; ${m.poolSize || 0} legal</span></div>
    ${rows || '<div class="muted">No legal species in this pool.</div>'}
    ${notes}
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
    const abilityOpts = sp.abilities.length
      ? sp.abilities.map((a) => `<option value="${a}" ${set.ability === a ? "selected" : ""}>${esc(S.dex.abilities[a].name)}${S.dex.abilities[a].banned ? " (banned)" : ""}</option>`).join("")
      : `<option value="">- none in this generation -</option>`;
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
      <label style="margin-top:6px">Final stats (level ${rv("level") || 100}${battleIvs(set, dvs) ? (dvs ? ", Hidden Power DVs, max stat exp" : ", Hidden Power IVs") : (dvs ? ", DVs 15, max stat exp" : ", 31 IVs")})</label>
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
  const req = b.request;
  const preview = req && req.kind === "preview";
  const myActive = me.team.find((p) => p.isActive) || (!preview && (me.team.find((p) => !p.fainted) || me.team[0]));
  const oppActive = opp.team.find((p) => p.revealed && p.isActive);
  const oppName = v.players[1 - v.you].name;

  let banner = "";
  if (b.ended) {
    const win = b.winner === v.you;
    banner = `<div class="banner ${b.winner == null ? "" : win ? "win" : "lose"}">${b.winner == null ? "The battle ended in a tie." : win ? "You won!" : `${esc(b.winnerName)} won.`}
      <button data-act="new-battle" class="primary" style="margin-left:12px">New battle</button><button data-act="back" style="margin-left:6px">Lobby</button></div>`;
  }

  const oppKnown = [];
  if (oppActive && oppActive.abilityName) oppKnown.push(esc(oppActive.abilityName));
  if (oppActive && oppActive.itemName) oppKnown.push(esc(oppActive.itemName));
  else if (oppActive && oppActive.lostItem) oppKnown.push("lost " + esc(oppActive.lostItem));
  const oppMoves = oppActive && oppActive.moves && oppActive.moves.length
    ? oppActive.moves.map((m) => m.name).join(", ")
    : (oppActive && oppActive.revealedMoves && oppActive.revealedMoves.length ? oppActive.revealedMoves.join(", ") : "none yet");
  const oppCard = oppActive ? `
    <div class="active-card">
      <div class="headline"><span class="name">${esc(oppActive.name)}</span><span>${oppActive.types.map(typeBadge).join(" ")} ${statusBadge(oppActive.status)}</span></div>
      <div class="hpbar ${hpClass(oppActive.hpPct)}"><div style="width:${oppActive.hpPct}%"></div></div>
      <div class="row muted" style="font-size:12px">${oppActive.hpPct}% HP ${boostBadges(oppActive.boosts)} ${volatileBadges(oppActive.volatiles)}</div>
      <div class="muted" style="font-size:12px">${oppKnown.length ? oppKnown.join(" &middot; ") + " &middot; " : ""}Moves: ${esc(oppMoves)}</div>
    </div>` : `<div class="muted">${preview ? "Waiting for leads&hellip;" : "No active Pok&eacute;mon"}</div>`;
  const oppTeam = opp.team.map((p) => p.revealed
    ? `<div class="mon-chip ${p.isActive ? "active" : ""} ${p.fainted ? "fainted" : ""}">${esc(p.name)} ${statusBadge(p.status)}<div class="hp-mini"><div style="width:${p.hpPct}%"></div></div><div class="muted">${p.hpPct}%</div></div>`
    : `<div class="mon-chip muted">???</div>`).join("");

  const myCard = myActive ? `
    <div class="active-card">
      <div class="headline"><span class="name">${esc(myActive.name)}</span><span>${myActive.types.map(typeBadge).join(" ")} ${statusBadge(myActive.status)}</span></div>
      <div class="hpbar ${hpClass(100 * myActive.hp / myActive.maxhp)}"><div style="width:${100 * myActive.hp / myActive.maxhp}%"></div></div>
      <div class="row muted" style="font-size:12px">${myActive.hp} / ${myActive.maxhp} HP ${boostBadges(myActive.boosts)} ${volatileBadges(myActive.volatiles)}</div>
      <div class="muted" style="font-size:12px">${esc(myActive.abilityName)} &middot; ${esc(myActive.itemName || "no item")} &middot; ${STATS.slice(1).map((s) => `${STAT_NAMES[s]} ${myActive.stats[s]}`).join(" / ")}</div>
    </div>` : `<div class="muted">${preview ? "Choose who to send out first." : "No active Pok&eacute;mon"}</div>`;
  const myTeam = me.team.map((p) => `<div class="mon-chip ${p.isActive ? "active" : ""} ${p.fainted ? "fainted" : ""}">${esc(p.name)} ${statusBadge(p.status)}<div class="hp-mini"><div style="width:${100 * p.hp / p.maxhp}%"></div></div><div class="muted">${p.hp}/${p.maxhp}</div></div>`).join("");

  // actions
  let actions = "";
  if (b.ended) actions = "";
  else if (b.chosen || req.kind === "wait") actions = `<div class="muted">Waiting for ${b.waitingFor.length ? esc(b.waitingFor.join(", ")) : "the opponent"}&hellip;</div>`;
  else {
    const legalMoves = new Map(req.actions.filter((a) => a.kind === "move").map((a) => [a.index, a]));
    const legalSwitch = new Set(req.actions.filter((a) => a.kind === "switch").map((a) => a.index));
    const recharge = req.actions.find((a) => a.kind === "recharge");
    const switches = `<div class="switches">` + me.team.map((p) => {
      const legal = legalSwitch.has(p.position);
      return `<button data-act="switch" data-index="${p.position}" ${legal ? "" : "disabled"}>${esc(p.name)} <span class="muted">${p.hp}/${p.maxhp}</span></button>`;
    }).join("") + `</div>`;
    if (req.kind === "preview") {
      actions = `<h3>Choose your lead</h3>${switches}`;
    } else {
      let moves = "";
      if (req.kind === "move" && myActive) {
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
      let bag = "";
      if (b.bag && req.kind === "move") {
        const itemActions = req.actions.filter((a) => a.kind === "item");
        const rows = b.bag.filter((it) => it.count > 0).map((it) => {
          const targets = itemActions.filter((a) => a.itemId === it.id);
          const opts = targets.map((a) => `<option value="${a.index}">${esc(a.target)}</option>`).join("");
          return `<div class="bag-row" title="${esc(it.desc)}"><b>${esc(it.name)}</b> <span class="muted">x${it.count}</span>
            <select id="bag-target-${it.id}" ${targets.length ? "" : "disabled"}>${opts || "<option>no valid target</option>"}</select>
            <button class="small" data-act="use-item" data-item="${it.id}" ${targets.length ? "" : "disabled"}>Use</button></div>`;
        }).join("");
        bag = `<h3 style="margin-top:12px">Bag <span class="muted" style="font-weight:400;font-size:12px">using an item is your action for the turn${b.oppBag != null ? ` &middot; opponent has ${b.oppBag} item${b.oppBag === 1 ? "" : "s"} left` : ""}</span></h3>
          <div class="bag">${rows || '<div class="muted">The bag is empty.</div>'}</div>`;
      }
      actions = `<h3>${req.kind === "switch" ? "Choose a replacement" : "Choose an action"}</h3>${moves}${switches}${bag}`;
    }
  }

  const weather = b.weather ? `<span class="badge">${esc(b.weather)}${b.weatherTurns != null ? ` (${b.weatherTurns})` : ""}</span>` : "";
  return `
    ${banner}
    <div class="battle">
      <div>
        <div class="row" style="justify-content:space-between;margin-bottom:8px"><div><b>Turn ${b.turn}</b> ${weather}</div>
          <div class="row">${renderAnalysisControls()}<span class="muted">vs ${esc(oppName)}</span><button class="small" data-act="back">Leave</button></div></div>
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
      <div class="col">
        ${renderAnalysisPanel(b)}
        ${renderPredictionPanel(b)}
        ${renderVerifyPanel(b)}
        <div class="card"><h3>Battle log</h3><div class="log" id="log">${S.log.map((l) => l.startsWith("--- Turn") ? `<div class="turn">${esc(l)}</div>` : `<div>${esc(l)}</div>`).join("")}</div></div>
      </div>
    </div>`;
}

// ------------------------------------------------------------------ opponent analysis
/* Two separate dropdowns on purpose: the analyzer infers what the opponent is
   holding, the predictor would guess what a human will do next. Different
   models, different training data, so they are never one setting. */
function renderAnalysisControls() {
  const analyzers = S.dex.analyzers || [];
  const preds = S.dex.predictors || [];
  const vers = S.dex.verifiers || [];
  const aOpts = [`<option value="" ${S.analyzer ? "" : "selected"}>Off</option>`, ...analyzers.map((a) =>
    `<option value="${esc(a.id)}" ${S.analyzer === a.id ? "selected" : ""} ${a.available ? "" : "disabled"}>${esc(a.name)}${a.available ? "" : " (soon)"}</option>`)].join("");
  const pOpts = [`<option value="" ${S.predictor ? "" : "selected"}>Off</option>`, ...preds.map((p) =>
    `<option value="${esc(p.id)}" ${S.predictor === p.id ? "selected" : ""} ${p.available ? "" : "disabled"}>${esc(p.name)}${p.available ? "" : " (soon)"}</option>`)].join("");
  const vOpts = [`<option value="" ${S.verifier ? "" : "selected"}>Off</option>`, ...vers.map((v) =>
    `<option value="${esc(v.id)}" ${S.verifier === v.id ? "selected" : ""} ${v.available ? "" : "disabled"}>${esc(v.name)}${v.available ? "" : " (soon)"}</option>`)].join("");
  return `<label class="filt" title="Infers the opponent's moves, ability, item and spread from public information">Opponent analysis
      <select id="analyzer-select">${aOpts}</select></label>
    <label class="filt" title="Separate model: predicts which action a human of this rating would pick">Human predictor
      <select id="predictor-select">${pOpts}</select></label>
    <label class="filt" title="Assumed rating for the human predictor">Rating
      <input id="rating-input" type="number" min="800" max="2200" step="50" value="${esc(String(S.rating || 1500))}" style="width:72px" ${S.predictor ? "" : "disabled"}></label>
    <label class="filt" title="Checks type-chart, speed and damage claims against public information">Verifier
      <select id="verifier-select">${vOpts}</select></label>`;
}

function probBar(pct) {
  return `<span class="pbar"><span style="width:${Math.max(2, Math.min(100, pct))}%"></span></span>`;
}
function movesList(moves, limit) {
  return (moves || []).slice(0, limit).map((m) => `<div class="pred-row ${m.known ? "known" : ""}${m.noEffect ? " noeffect" : ""}"
      title="${m.known ? (m.source === "public" ? "Shown by the open team sheet (rules), not used yet" : "Used in this battle") : "Chance that it carries this move (usage statistics), not a prediction of its next move"}">
    <span class="pn">${esc(m.name)}${m.noEffect ? ` <span class="badge" title="Your active Pokemon is immune to this move">no effect on you</span>` : ""}</span>${probBar(m.prob)}
    <span class="pp">${m.known ? (m.source === "public" ? "public" : "seen") : `${Math.round(m.prob)}%`}</span></div>`).join("");
}
function candLine(label, belief) {
  if (!belief) return "";
  const cands = belief.candidates || [];
  if (!cands.length) return `<div class="muted" style="font-size:12px">${label}: ${esc(belief.note || "unknown")}</div>`;
  const txt = cands.map((c) => `${esc(c.name)}${c.known ? "" : ` ${Math.round(c.prob)}%`}`).join(", ");
  return `<div style="font-size:12px"><span class="muted">${label}:</span> ${txt}${belief.note ? ` <span class="muted">${esc(belief.note)}</span>` : ""}</div>`;
}

function renderAnalysisPanel(b) {
  if (!S.analyzer) return "";
  const a = b.analysis;
  if (!a) return `<div class="card"><h3>Opponent analysis</h3><div class="muted">Analyzing&hellip;</div></div>`;
  if (a.error) return `<div class="card"><h3>Opponent analysis</h3><div class="problems">${esc(a.error)}</div></div>`;
  const vis = a.visibility || {};
  const visBadges = [["pokemon", "team public"], ["moves", "moves public"], ["abilities", "abilities public"], ["items", "items public"]]
    .filter(([k]) => vis[k] && !(k === "abilities" && !vis.abilitiesExist) && !(k === "items" && !vis.itemsExist))
    .map(([, l]) => `<span class="badge" title="The room's rules (Visible to the opponent) reveal this from the start">${l}</span>`).join("")
    + (vis.abilitiesExist ? "" : `<span class="badge">no abilities</span>`)
    + (vis.itemsExist ? "" : `<span class="badge">no items</span>`);
  const act = (a.team || []).find((e) => e.revealed && e.isActive);
  let activeBlock = `<div class="muted">No opponent Pokemon on the field.</div>`;
  if (act) {
    const sc = act.speedCheck || {};
    const sp = act.spread || {};
    activeBlock = `
      <div class="pred-head"><b>${esc(act.name)}</b> <span class="muted">${(act.types || []).join(" / ")}</span>
        <span class="muted">${act.hpPct != null ? `${act.hpPct}%` : ""}${act.estimatedHp ? ` of ~${act.estimatedHp} HP` : ""}</span></div>
      <div class="muted" style="font-size:11px">${(act.moves || []).length && act.moves.every((m) => m.known) ? "Its moves (all known):" : "Moves it probably carries (usage statistics, not its next move):"}</div>
      ${movesList(act.moves, 6)}
      ${candLine("Ability", act.ability)}
      ${candLine("Item", act.item)}
      ${sp.speed ? `<div style="font-size:12px"><span class="muted">Speed:</span> ${sp.speed.min}-${sp.speed.max}
        (likely ${sp.speed.likely})${sp.speed.paralysed ? " paralysed" : ""}${sc.verdict ? ` &middot; ${esc(sc.verdict)}` : ""}</div>` : ""}
      ${sp.nature ? `<div class="muted" style="font-size:11px">Likely spread: ${esc(sp.nature)} ${STATS.map((s) => (sp.evs || {})[s] || 0).join("/")}</div>` : ""}
      ${sp.note ? `<div class="muted" style="font-size:11px">${esc(sp.note)}</div>` : ""}`;
  }
  const others = (a.team || []).filter((e) => e.revealed && !e.isActive && !e.fainted);
  const othersBlock = others.length ? `<h4>Rest of their revealed team</h4>` + others.map((e) => {
    const top = (e.moves || []).slice(0, 3).map((m) => `${esc(m.name)}${m.known ? "" : ` ${Math.round(m.prob)}%`}`).join(", ");
    return `<div style="font-size:12px"><b>${esc(e.name)}</b> <span class="muted">${e.hpPct != null ? e.hpPct + "% &middot; " : ""}${esc(top || "no data")}</span></div>`;
  }).join("") : "";
  const bench = (a.benchCandidates || []).length
    ? `<h4>Unseen slots (${a.unknownSlots})</h4><div class="row" style="gap:4px">${a.benchCandidates
      .map((c) => `<span class="badge" title="${esc((c.types || []).join(" / "))}">${esc(c.name)} ${Math.round(c.prob)}%</span>`).join("")}</div>`
    : (a.unknownSlots ? `<h4>Unseen slots (${a.unknownSlots})</h4><div class="muted" style="font-size:12px">No teammate data for this pool.</div>` : "");
  const answers = (a.answers || []).slice(0, 4);
  const answersBlock = answers.length ? `<h4>Your matchups vs their active</h4>` + answers.map((r) =>
    `<div class="pred-row"><span class="pn">${esc(r.name)}${r.isActive ? " (in)" : ""}</span>
      <span class="pp" title="damage you deal / damage you take">${Math.round(r.dealPct)}% / ${Math.round(r.takePct)}%</span></div>`).join("") : "";
  return `<div class="card analysis">
    <div class="row" style="justify-content:space-between"><h3 style="margin:0">Opponent analysis</h3>
      <span class="muted" style="font-size:11px">${esc(a.analyzerName || a.analyzer)}</span></div>
    <div class="row" style="gap:4px;margin:4px 0">${visBadges || '<span class="badge">hidden information</span>'}</div>
    ${(a.advice || []).length ? `<ul class="advice">${a.advice.map((l) => `<li>${esc(l)}</li>`).join("")}</ul>` : ""}
    ${activeBlock}
    ${answersBlock}
    ${othersBlock}
    ${bench}
  </div>`;
}

function renderPredictionPanel(b) {
  if (!S.predictor) return "";
  const p = b.prediction;
  if (!p) return `<div class="card"><h3>Human predictor</h3><div class="muted">Predicting&hellip;</div></div>`;
  if (p.error) return `<div class="card"><h3>Human predictor</h3><div class="problems">${esc(p.error)}</div></div>`;
  const rows = (p.actions || []).slice(0, 6).map((a) =>
    `<div class="pred-row ${a.top ? "known" : ""}"><span class="pn">${esc(a.name)}</span>${probBar(a.prob)}
      <span class="pp">${a.prob}%</span></div>`).join("");
  const advice = (p.advice || []).map((l) => `<li>${esc(l)}</li>`).join("");
  return `<div class="card analysis">
    <div class="row" style="justify-content:space-between"><h3 style="margin:0">Human predictor</h3>
      <span class="muted" style="font-size:11px" title="Temperature: how flat the probabilities are (higher = more random). Blunder: share of uniformly random clicks.">${esc(p.predictorName || p.predictor)} &middot; rating ${p.rating}${p.temperature != null ? ` &middot; temperature ${p.temperature}` : ""}${p.blunder != null ? ` &middot; blunder ${Math.round(p.blunder * 100)}%` : ""}</span></div>
    ${advice ? `<ul class="advice">${advice}</ul>` : ""}
    ${rows || '<div class="muted">No legal actions.</div>'}
  </div>`;
}

function renderVerifyPanel(b) {
  if (!S.verifier) return "";
  const v = b.verification;
  if (!v) return `<div class="card"><h3>Verifier</h3><div class="muted">Checking claims&hellip;</div></div>`;
  if (v.error) return `<div class="card"><h3>Verifier</h3><div class="problems">${esc(v.error)}</div></div>`;
  const rows = (v.claims || []).map((c) => {
    const tag = c.verdict === true ? "true" : c.verdict === false ? "false" : "unk";
    const label = c.verdict === true ? "true" : c.verdict === false ? "false" : "unknown";
    return `<div class="claim-row"><span class="verdict ${tag}">${label}</span>
      <span>${esc(c.text || c.kind)}</span>
      ${c.reason ? `<span class="muted" style="font-size:11px">${esc(c.reason)}</span>` : ""}
      ${c.hitChanceRange ? `<span class="muted" style="font-size:11px">Chance to hit and act: ${Math.round(100 * c.hitChanceRange[0])}&ndash;${Math.round(100 * c.hitChanceRange[1])}%</span>` : ""}</div>`;
  }).join("");
  const advice = (v.advice || []).map((l) => `<li>${esc(l)}</li>`).join("");
  return `<div class="card analysis">
    <div class="row" style="justify-content:space-between"><h3 style="margin:0">Verifier</h3>
      <span class="muted" style="font-size:11px">${esc(v.verifierName || v.verifier)}</span></div>
    ${advice ? `<ul class="advice">${advice}</ul>` : ""}
    ${rows || '<div class="muted">Nothing public to check.</div>'}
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
      else if (act === "rules-random") await randomRules();
      else if (act === "rules-continue") {
        await normalizeRules();
        if (S.rulesInfo && S.rulesInfo.problems && S.rulesInfo.problems.length) { toast("Fix the rule problems first"); render(); return; }
        if (S.rulesReturn === "builder" && S.room) {
          await api(`/api/room/${S.room.code}/rules`, "POST", { token: S.room.token, rules: S.rules });
          S.problems = []; S.validMsg = ""; S.checkedRules = "";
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
      else if (act === "fill-team") await fillTeam(el.dataset.selector);
      else if (act === "clear-team") { S.team = [null, null, null, null, null, null]; saveTeam(); render(); }
      else if (act === "random-team") await fillTeam("random", true);
      else if (act === "set-bot") await setBot(el.dataset.bot);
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
      else if (act === "unban") {
        S.rules[el.dataset.cat] = (S.rules[el.dataset.cat] || []).filter((id) => id !== el.dataset.id);
        render(); normalizeRules().then(render).catch((e) => toast(e.message));
      }
      else if (act === "use-item") {
        const selEl = $(`#bag-target-${el.dataset.item}`);
        await sendAction({ kind: "item", itemId: el.dataset.item, index: Number(selEl.value) });
      }
      else if (act === "new-battle") await newBattle();
    } catch (e) { toast(e.message); }
  };
  app.onchange = (ev) => {
    const el = ev.target;
    if (el.id === "analyzer-select") {
      S.analyzer = el.value;
      localStorage.setItem("pb.analyzer", S.analyzer);
      render();
      if (S.room) refresh(true).catch((e) => toast(e.message));
      return;
    }
    if (el.id === "predictor-select") {
      S.predictor = el.value;
      localStorage.setItem("pb.predictor", S.predictor);
      render();
      if (S.room) refresh(true).catch((e) => toast(e.message));
      return;
    }
    if (el.id === "verifier-select") {
      S.verifier = el.value;
      localStorage.setItem("pb.verifier", S.verifier);
      render();
      if (S.room) refresh(true).catch((e) => toast(e.message));
      return;
    }
    if (el.id === "rating-input") {
      S.rating = Math.max(800, Math.min(2200, Number(el.value) || 1500));
      localStorage.setItem("pb.rating", String(S.rating));
      if (S.room) refresh(true).catch((e) => toast(e.message));
      return;
    }
    if (el.id === "name") { S.name = el.value.trim(); localStorage.setItem("pb.name", S.name); return; }
    if (el.id === "join-code") { S.joinCode = el.value; return; }
    if (el.id === "io") { S.ioText = el.value; return; }
    if (el.id === "rule-preset") { applyPreset(el.value); render(); normalizeRules().then(render).catch((e) => toast(e.message)); return; }
    if (el.dataset.ban) {   // custom ban added by name from the datalist
      const p = currentPool(), d = DEXES[poolKey(p.gen, p.chart)] || S.dex;
      const coll = d[el.dataset.coll] || {};
      const name = el.value.trim().toLowerCase();
      const id = Object.keys(coll).find((k) => coll[k].name.toLowerCase() === name);
      if (!id) { toast(`No ${el.dataset.coll.replace("species", "Pokemon")} named "${el.value.trim()}" in this pool`); return; }
      const list = S.rules[el.dataset.ban] || (S.rules[el.dataset.ban] = []);
      if (!list.includes(id)) list.push(id);
      normalizeRules().then(render).catch((e) => toast(e.message));
      return;
    }
    if (el.dataset.rule) {
      const key = el.dataset.rule, t = el.dataset.vtype;
      if (t === "count") {   // one entry of a per-item counts field (bag contents)
        const counts = { ...(S.rules.values[key] || {}) };
        const n = Math.max(0, Math.min(Number(el.max) || 9, Math.floor(Number(el.value) || 0)));
        if (n > 0) counts[el.dataset.item] = n; else delete counts[el.dataset.item];
        S.rules.values[key] = counts;
        normalizeRules().then(render).catch((e) => toast(e.message));   // no immediate re-render: keep focus in the input
        return;
      }
      if (t === "flags") {
        const cur = new Set(S.rules.values[key] || []);
        if (el.checked) cur.add(el.value); else cur.delete(el.value);
        S.rules.values[key] = [...cur];
        render();
        normalizeRules().then(render).catch((e) => toast(e.message));
        return;
      }
      let val;
      if (t === "boolean") val = el.checked;
      else if (t === "number") val = Number(el.value);
      else val = el.value;
      if (t === "number" && el.type === "radio") val = Number(el.value);   // numeric enum option (Spikes layers)
      S.rules.values[key] = val;
      if (key === "tier" && val !== "custom") for (const c of BAN_CATS) S.rules[c] = [];   // custom bans only exist in the custom tier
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
      else if (field === "ev") {
        // Showdown / cartridge: at most 255 in one stat and 510 in total (252 is the useful maximum: floor(255/4) = 63)
        const st = el.dataset.stat;
        const others = STATS.filter((k) => k !== st).reduce((a, k) => a + Number(set.evs[k] || 0), 0);
        const cap = rv("stat_formula") === "iv_ev_nature" ? Math.max(0, Math.min(255, 510 - others)) : 255;
        set.evs[st] = Math.max(0, Math.min(cap, Number(el.value) || 0));
        if (Number(el.value) > cap) { el.value = set.evs[st]; toast(`EVs are capped at 255 per stat and 510 in total`); }
      }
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
async function enterRoom(r, bot) {
  // every new battle starts with the opponent analyzer, human predictor and verifier switched off
  // (a reload of the same room keeps whatever was turned on)
  S.analyzer = S.predictor = S.verifier = "";
  for (const k of ["pb.analyzer", "pb.predictor", "pb.verifier"]) localStorage.setItem(k, "");
  S.room = { code: r.code, token: r.token, side: r.side, mode: r.mode, bot: bot || null };
  sessionStorage.setItem("pb.room", JSON.stringify(S.room));
  S.view = null; S.log = []; S.since = 0; S.problems = []; lastSig = null;
  if (r.rules && r.rules.gen) await ensureDex(r.rules.gen, r.rules.chart);
  compactTeam();
  S.screen = "builder";
  render();
  await refresh(true);
  startPoll();
}
async function createRoom(mode, bot) {
  S.name = ($("#name") && $("#name").value.trim()) || S.name || "Player";
  localStorage.setItem("pb.name", S.name);
  const r = await api("/api/room", "POST", { mode, bot, name: S.name, rules: S.rules });
  await enterRoom(r, bot);
}
async function joinRoom(code) {
  if (!code || code.length !== 4) throw new Error("Enter the 4-character room code");
  S.name = ($("#name") && $("#name").value.trim()) || S.name || "Player 2";
  localStorage.setItem("pb.name", S.name);
  const r = await api(`/api/room/${code}/join`, "POST", { name: S.name });
  await enterRoom(r, null);
}
/* Fill the six slots with the chosen builder. Selecting is the action, so the
   box doubles as a button; the pick is remembered for next time. */
async function setBot(bot) {
  if (!S.room) return;
  const r = await api(`/api/room/${S.room.code}/bot`, "POST", { token: S.room.token, bot });
  S.room.bot = r.bot;
  sessionStorage.setItem("pb.room", JSON.stringify(S.room));
  toast(`Opponent: ${r.name}`, true);
  await refresh(true);
}

async function fillTeam(selector, keepChoice = false) {
  const list = S.dex.selectors || [];
  const entry = list.find((s) => s.id === selector);
  if (entry && !entry.available) { toast(`${entry.name} is not available yet`); return; }
  const r = await api("/api/team/build", "POST", { rules: currentRules(), selector });
  if (!keepChoice) { S.selector = selector; localStorage.setItem("pb.selector", selector); }
  S.team = r.team.map((s) => ({ ...s }));
  while (S.team.length < 6) S.team.push(null);
  saveTeam();
  S.problems = [];
  render();
  toast(`${entry ? entry.name : selector} team built (${r.team.length} Pokemon)`, true);
}

/* Inside a room the server checks against the room's own ruleset, so Validate
   and Ready can never disagree; the result names the rules it checked. */
async function validateTeam(quiet = false) {
  const team = teamForServer();
  if (!team.length) { S.problems = ["Add at least one Pokemon"]; S.validMsg = ""; render(); return false; }
  const r = S.room
    ? await api(`/api/room/${S.room.code}/validate`, "POST", { token: S.room.token, team })
    : await api("/api/validate", "POST", { team, rules: currentRules() });
  const rulesName = r.summary || (S.view && S.view.rules ? S.view.rules.summary : "");
  S.checkedRules = rulesName;
  S.problems = r.ok ? [] : r.problems;
  S.validMsg = r.ok && !quiet ? `Team is valid for ${rulesName || "the selected rules"} (${team.length} Pokemon).` : "";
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
  return JSON.stringify([v.phase, v.players, v.rules && v.rules.summary, S.analyzer, S.predictor, S.verifier, S.rating,
    b && [b.logLength, b.chosen, b.request.kind, b.request.actions.length, b.ended, b.waitingFor, b.turn, b.phase]]);
}
let lastSig = null;
async function refresh(force = false) {
  if (!S.room) return;
  const analysis = S.analyzer ? `&analysis=${encodeURIComponent(S.analyzer)}` : "";
  const prediction = S.predictor ? `&prediction=${encodeURIComponent(S.predictor)}&rating=${encodeURIComponent(S.rating || 1500)}` : "";
  const verify = S.verifier ? `&verify=${encodeURIComponent(S.verifier)}` : "";
  const v = await api(`/api/room/${S.room.code}/state?token=${encodeURIComponent(S.room.token)}&since=${S.since}${analysis}${prediction}${verify}`);
  const sig = viewSignature(v);
  S.view = v;
  let changed = force || sig !== lastSig;
  lastSig = sig;
  if (v.rules && poolKey(v.rules.gen, v.rules.chart) !== S.dexKey) { await ensureDex(v.rules.gen, v.rules.chart); changed = true; }
  if (v.battle) {
    // Two refreshes can overlap (poll + action) and ask for the same `since`: append only the lines past what we
    // already have, so the log never shows an entry twice ("sent out ..." duplicated after Team Preview)
    if (v.battle.log && v.battle.logLength > S.since) {
      const start = v.battle.logLength - v.battle.log.length;
      S.log.push(...v.battle.log.slice(Math.max(0, S.since - start)));
      S.since = v.battle.logLength; changed = true;
    }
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
const M = {
  open: null, tab: "pokemon", query: "", selected: null, rulesHtml: null,
  gen: null, chart: null, dex: null, dexKey: null,
  f: {},                                   // dictionary filters for the current tab
  sort: { pokemon: { key: "name", dir: "asc" }, moves: { key: "name", dir: "asc" } },
  rbTab: "general", rbGen: "all", rbGroup: "",   // rule book state
};
const POKEMON_SORTS = [["name", "Name"], ["usage", "Usage in this pool"], ["total", "Base stat total"],
  ...STATS.map((s) => [s, `Base ${STAT_NAMES[s]}`])];
const MOVE_SORTS = [["name", "Name"], ["basePower", "Power"], ["accuracy", "Accuracy"], ["pp", "PP"], ["priority", "Priority"]];
function sortValue(tab, id, x) {
  if (tab === "pokemon") {
    const k = M.sort.pokemon.key;
    if (k === "name") return x.name;
    if (k === "usage") return x.usage && x.usage.usage != null ? x.usage.usage : -1;
    if (k === "total") return STATS.reduce((a, s) => a + x.baseStats[s], 0);
    return x.baseStats[k];
  }
  const k = M.sort.moves.key;
  if (k === "name") return x.name;
  if (k === "accuracy") return x.accuracy === true ? 101 : x.accuracy;   // "never misses" sorts above 100%
  if (k === "basePower") return x.category === "Status" ? -1 : x.basePower;
  return x[k];
}
function sortEntries(tab, entries) {
  const { key, dir } = M.sort[tab];
  const sign = dir === "asc" ? 1 : -1;
  return entries.sort(([ia, a], [ib, b]) => {
    const va = sortValue(tab, ia, a), vb = sortValue(tab, ib, b);
    const c = typeof va === "string" ? va.localeCompare(vb) : va - vb;
    return c !== 0 ? sign * c : a.name.localeCompare(b.name);   // ties: alphabetical
  });
}
function sortControls(tab, options) {
  const { key, dir } = M.sort[tab];
  return `<label class="filt">Sort by <select data-sort="${tab}">${options.map(([v, l]) => `<option value="${v}" ${key === v ? "selected" : ""}>${esc(l)}</option>`).join("")}</select></label>
    <button class="small" data-mact="sort-dir" data-tab="${tab}" title="Toggle ascending / descending">${dir === "asc" ? "&uarr; ascending" : "&darr; descending"}</button>`;
}
function sortedLabel(tab, x) {   // value shown next to a Pokemon's name when sorting by a number
  const k = M.sort[tab].key;
  if (k === "name") return "";
  const v = sortValue(tab, null, x);
  if (k === "usage") return v >= 0 ? `${(v * 100).toFixed(1)}%` : "-";
  return String(v);
}
const TABS = [["pokemon", "Pokemon"], ["moves", "Moves"], ["abilities", "Abilities"], ["items", "Held items"], ["bag", "Bag items"], ["mechanics", "Mechanics"]];
const RB_TABS = [["general", "How a battle works"], ["bygen", "Rules by generation"], ["team", "Team rules and bans"]];
const GEN_NAMES = { 1: "Gen 1 (RBY)", 2: "Gen 2 (GSC)", 3: "Gen 3 (RSE)" };

function openModal(kind) { M.open = kind; renderModal(); }
function closeModal() { M.open = null; renderModal(); }
function matches(q, ...fields) { q = q.trim().toLowerCase(); return !q || fields.some((f) => String(f || "").toLowerCase().includes(q)); }
const genBadge = (g) => g ? `<span class="badge gen">Gen ${g}</span>` : "";
const gensBadges = (gs) => (gs || []).map(genBadge).join("");
function sel(key, label, options, value, anyLabel = "any") {
  return `<label class="filt">${esc(label)} <select data-filter="${key}"><option value="">${esc(anyLabel)}</option>${
    options.map((o) => { const [v, l] = Array.isArray(o) ? o : [o, o]; return `<option value="${esc(String(v))}" ${String(value || "") === String(v) ? "selected" : ""}>${esc(l)}</option>`; }).join("")}</select></label>`;
}

function renderModal() {
  const el = $("#modal");
  if (!M.open) { el.classList.add("hidden"); el.innerHTML = ""; return; }
  el.classList.remove("hidden");
  if (M.open === "rules") { renderRulebook(el); return; }
  if (M.open === "models") { renderModels(el); return; }
  if (!M.gen) { const p = currentPool(); M.gen = p.gen; M.chart = p.chart || (p.gen === 1 ? "gen1" : "gen2_5"); }
  const wantKey = poolKey(M.gen, M.chart);
  if (!M.dex || M.dexKey !== wantKey) {
    M.dex = DEXES[wantKey] || null; M.dexKey = wantKey;
    if (!M.dex) fetchDex(M.gen, M.chart).then(() => { if (M.open === "dict") renderModal(); }).catch((e) => toast(e.message));
  }
  const chartOpts = ((S.schema.fields.find((f) => f.key === "type_chart") || { options: [] }).options).filter((o) => o.available !== false);
  el.innerHTML = `<div class="modal">
    <div class="modal-head"><h2>Dictionary</h2>
      <select id="dict-gen" title="Which generation's pool to browse">${[1, 2, 3].map((g) => `<option value="${g}" ${M.gen === g ? "selected" : ""}>Gen ${g} pool</option>`).join("")}</select>
      <select id="dict-chart" title="Type chart">${chartOpts.map((o) => `<option value="${o.value}" ${M.chart === o.value ? "selected" : ""}>${esc(o.label.split(",")[0])} chart</option>`).join("")}</select>
      <div class="tabs">${TABS.map(([id, l]) => `<button class="small ${M.tab === id ? "on" : ""}" data-mact="tab" data-tab="${id}">${l}</button>`).join("")}</div>
      <input id="dict-search" placeholder="Search&hellip;" value="${esc(M.query)}" style="width:180px">
      <button data-mact="close">Close</button></div>
    <div class="modal-body${M.tab === "pokemon" ? " split" : ""}" id="dict-body">${M.dex ? renderDictBody() : '<div class="muted">Loading&hellip;</div>'}</div></div>`;
  const inp = $("#dict-search");
  inp.oninput = () => { M.query = inp.value; setDictBody(); };   // new list: from the top
  $("#dict-gen").onchange = (ev) => { M.gen = Number(ev.target.value); M.selected = null; renderModal(); };
  $("#dict-chart").onchange = (ev) => { M.chart = ev.target.value; M.selected = null; renderModal(); };
}

/* filter bar for the current dictionary tab */
function dictFilters(d) {
  const f = M.f, gens = [1, 2, 3].filter((g) => g <= d.gen).map((g) => [g, `Gen ${g}`]);
  const genSel = gens.length > 1 ? sel("gen", "Introduced in", gens, f.gen) : "";
  let bar = "";
  if (M.tab === "pokemon") {
    const tiers = [...new Set(Object.values(d.species).map((s) => s.tier).filter(Boolean))].sort();
    bar = sel("type", "Type", d.typeNames, f.type) + genSel + sel("tier", "Tier", tiers, f.tier) + sortControls("pokemon", POKEMON_SORTS);
  } else if (M.tab === "moves") {
    bar = sel("type", "Type", d.typeNames, f.type) + sel("cat", "Category", ["Physical", "Special", "Status"], f.cat) + genSel + sortControls("moves", MOVE_SORTS);
  } else if (M.tab === "abilities") {
    bar = sel("cat", "Effect", d.abilityCategories || [], f.cat);
  } else if (M.tab === "items") {
    bar = sel("cat", "Effect", d.itemCategories || [], f.cat) + genSel;
  } else if (M.tab === "bag") {
    bar = sel("cat", "Effect", d.bagKinds || [], f.cat);
  } else {
    const groups = [...new Set((d.mechanics || []).map((m) => m.group))];
    bar = sel("group", "Rule type", groups, f.group) + sel("gen", "Applies in", [[1, "Gen 1"], [2, "Gen 2"], [3, "Gen 3"]], f.gen);
  }
  const active = Object.values(f).some(Boolean);
  return `<div class="filters">${bar}${active ? '<button class="small" data-mact="clear-filters">Clear filters</button>' : ""}</div>`;
}

function renderDictBody() {
  const d = M.dex || S.dex, q = M.query;
  if (!d) return "";
  const head = dictFilters(d) + ((M.tab === "pokemon" || M.tab === "moves") ? modificationsNote(d) : "");
  // the Pokemon tab is a two-pane view: list and detail scroll on their own and fill the modal's height
  if (M.tab === "pokemon") return `<div class="dict-split"><div class="dict-head">${head}</div>${renderDictTab(d, q)}</div>`;
  return head + renderDictTab(d, q);
}

function setDictBody() {
  const body = $("#dict-body");
  if (!body) return;
  body.classList.toggle("split", M.tab === "pokemon");   // two-pane layout (see style.css .modal-body.split)
  body.innerHTML = renderDictBody();
}

/* re-render the dictionary body, keeping the Pokemon list's scroll position */
function rerenderDict(keepDetailScroll = false) {
  const body = $("#dict-body");
  if (!body) return;
  const list = body.querySelector(".dict-list"), det = body.querySelector(".dict-detail");
  const ls = list ? list.scrollTop : 0, ds = det ? det.scrollTop : 0;
  setDictBody();
  const nl = body.querySelector(".dict-list"), nd = body.querySelector(".dict-detail");
  if (nl) nl.scrollTop = ls;
  if (nd && keepDetailScroll) nd.scrollTop = ds;
}

function renderDictTab(d, q) {
  const f = M.f;
  if (M.tab === "pokemon") {
    const list = sortEntries("pokemon", Object.entries(d.species)
      .filter(([id, sp]) => matches(q, sp.name, sp.types.join(" "), sp.abilities.map((a) => d.abilities[a].name).join(" ")))
      .filter(([id, sp]) => (!f.type || sp.types.includes(f.type)) && (!f.gen || String(sp.gen) === f.gen) && (!f.tier || sp.tier === f.tier)));
    if (!list.length) return `<div class="muted">No Pokemon match.</div>`;
    const selId = list.some(([id]) => id === M.selected) ? M.selected : list[0][0];
    const sp = d.species[selId];
    const u = sp.usage;
    const detail = `
      <div class="dict-detail">
        <h2>${esc(sp.name)} ${sp.types.map(typeBadge).join(" ")} ${genBadge(sp.gen)}<span class="badge">${esc(sp.tier || "")}</span>${u.usage != null ? `<span class="badge">${(u.usage * 100).toFixed(1)}% usage</span>` : ""}</h2>
        <div class="stats" style="margin:8px 0 12px">${STATS.map((s) => `<div>${STAT_NAMES[s]}<b>${sp.baseStats[s]}</b></div>`).join("")}</div>
        <h3>Abilities</h3>
        ${sp.abilities.length ? sp.abilities.map((a) => `<div class="term"><b>${esc(d.abilities[a].name)}${d.abilities[a].banned ? " (banned in OU)" : ""}</b> <span class="muted">${esc(d.abilities[a].desc || d.abilities[a].shortDesc)}</span></div>`).join("") : '<div class="muted">No abilities in this generation.</div>'}
        <h3 style="margin-top:12px">Common sets (Smogon gen ${d.gen} OU usage)</h3>
        <div class="kv">
          <b>Moves</b><div>${u.moves.slice(0, 10).map(([m, w]) => `${esc(d.moves[m] ? d.moves[m].name : m)} <span class="muted">${Math.round(w * 100)}%</span>`).join(", ") || "-"}</div>
          <b>Items</b><div>${u.items.map(([i, w]) => `${esc(d.items[i] ? d.items[i].name : i)} <span class="muted">${Math.round(w * 100)}%</span>`).join(", ") || "-"}</div>
          <b>Spreads</b><div>${u.spreads.map((s) => `${s.nature} ${STATS.map((k) => s.evs[k]).join("/")} <span class="muted">${Math.round(s.share * 100)}%</span>`).join("<br>") || "-"}</div>
        </div>
        <h3 style="margin-top:12px">Legal moves in the pool (${sp.learnset.length})</h3>
        <div class="row" style="gap:4px">${sp.learnset.slice().sort((a, b) => d.moves[a].name.localeCompare(d.moves[b].name)).map((m) => `<span class="badge" title="${esc(moveLabel(m, d))}">${esc(d.moves[m].name)}</span>`).join("")}</div>
      </div>`;
    return `<div class="dict-layout">
      <div class="dict-list">${list.map(([id, s]) => { const sv = sortedLabel("pokemon", s); return `<button class="${id === selId ? "on" : ""}" data-mact="select" data-id="${id}"><span class="nm">${esc(s.name)} <span class="muted">${s.types.join("/")}</span></span>${genBadge(s.gen)}<span class="sortval">${esc(sv)}</span></button>`; }).join("")}</div>
      ${detail}</div>`;
  }
  if (M.tab === "moves") {
    const rows = sortEntries("moves", Object.entries(d.moves).filter(([id, m]) => matches(q, m.name, m.type, m.category, m.summary, m.desc))
      .filter(([id, m]) => (!f.type || m.type === f.type) && (!f.cat || m.category === f.cat) && (!f.gen || String(m.gen) === f.gen)));
    return `<table class="dict"><thead><tr><th>Move</th><th>Gen</th><th>Type</th><th>Category</th><th>Power</th><th>Acc</th><th>PP</th><th>Priority</th><th>Effect</th></tr></thead><tbody>
      ${rows.map(([id, m]) => `<tr><td><b>${esc(m.name)}</b><div class="muted" style="font-size:12px">${esc(m.desc)}</div></td><td>${genBadge(m.gen)}</td><td>${typeBadge(m.type)}</td><td>${m.category}</td><td>${m.category === "Status" ? "-" : m.basePower || "-"}</td><td>${m.accuracy === true ? "never misses" : m.accuracy + "%"}</td><td>${m.pp}</td><td>${m.priority > 0 ? "+" + m.priority : m.priority || 0}</td><td>${esc(m.summary)}</td></tr>`).join("")}
      </tbody></table>${rows.length ? "" : '<div class="muted">No moves match.</div>'}`;
  }
  if (M.tab === "abilities") {
    if (!Object.keys(d.abilities).length) return `<div class="muted">Abilities do not exist in generation ${d.gen}. Switch the pool to Gen 3 to browse them.</div>`;
    const rows = Object.entries(d.abilities).filter(([id, a]) => matches(q, a.name, a.desc, (a.species || []).join(" ")))
      .filter(([id, a]) => !f.cat || (a.categories || []).includes(f.cat))
      .sort((a, b) => a[1].name.localeCompare(b[1].name));
    return `<table class="dict"><thead><tr><th>Ability</th><th>Gen</th><th>Effect type</th><th>Effect</th><th>Pokemon</th></tr></thead><tbody>
      ${rows.map(([id, a]) => `<tr><td><b>${esc(a.name)}</b>${a.banned ? '<div class="muted" style="font-size:12px">banned in OU</div>' : ""}</td><td>${genBadge(a.gen)}</td><td class="muted">${esc((a.categories || []).join(", "))}</td><td>${esc(a.desc || a.shortDesc)}</td><td class="muted">${esc((a.species || []).join(", "))}</td></tr>`).join("")}
      </tbody></table>${rows.length ? "" : '<div class="muted">No abilities match.</div>'}`;
  }
  if (M.tab === "items") {
    if (!Object.keys(d.items).length) return `<div class="muted">Held items do not exist in generation ${d.gen}.</div>`;
    const rows = Object.entries(d.items).filter(([id, it]) => matches(q, it.name, it.desc))
      .filter(([id, it]) => (!f.cat || (it.categories || []).includes(f.cat)) && (!f.gen || String(it.gen) === f.gen))
      .sort((a, b) => a[1].name.localeCompare(b[1].name));
    return `<table class="dict"><thead><tr><th>Item</th><th>Gen</th><th>Effect type</th><th>Effect</th></tr></thead><tbody>
      ${rows.map(([id, it]) => `<tr><td><b>${esc(it.name)}</b></td><td>${genBadge(it.gen)}</td><td class="muted">${esc((it.categories || []).join(", "))}</td><td>${esc(it.desc || it.shortDesc)}</td></tr>`).join("")}
      </tbody></table>${rows.length ? "" : '<div class="muted">No items match.</div>'}`;
  }
  if (M.tab === "bag") {
    const rows = (d.bagItems || []).filter((it) => matches(q, it.name, it.desc, it.kind)).filter((it) => !f.cat || it.kind === f.cat);
    const rv_ = rv("bag_items");
    return `<div class="muted" style="margin-bottom:8px">Consumables a trainer may use as their action for the turn. Available only when the <b>Consumable items in battle</b> rule is on
      (currently ${rv_ ? "on" : "off"} in your rules); each item's limit per player is set on the rules page. All of them exist from gen 1, so every pool can use them.</div>
      <table class="dict"><thead><tr><th>Item</th><th>Gen</th><th>Effect type</th><th>Effect</th></tr></thead><tbody>
      ${rows.map((it) => `<tr><td><b>${esc(it.name)}</b></td><td>${genBadge(it.gen)}</td><td class="muted">${esc(it.kind)}</td><td>${esc(it.desc)}</td></tr>`).join("")}
      </tbody></table>${rows.length ? "" : '<div class="muted">No items match.</div>'}`;
  }
  // mechanics glossary, grouped by rule type, each term labelled with the generations it applies to
  if (!d.mechanics) return `<div class="problems">The server is running an older version. Restart it with <code>python -m web.server</code> and reload.</div>`;
  const groups = new Map();
  for (const m of d.mechanics) {
    if (!matches(q, m.group, m.term, m.text)) continue;
    if (f.group && m.group !== f.group) continue;
    if (f.gen && !(m.gens || []).includes(Number(f.gen))) continue;
    if (!groups.has(m.group)) groups.set(m.group, []);
    groups.get(m.group).push(m);
  }
  if (!groups.size) return `<div class="muted">Nothing matches.</div>`;
  return `<div class="glossary">${[...groups].map(([g, terms]) => `<h3>${esc(g)}</h3>${terms.map((t) => `<div class="term"><b>${esc(t.term)}<div class="gens">${gensBadges(t.gens)}</div></b><span>${esc(t.text)}</span></div>`).join("")}`).join("")}</div>`;
}

// ---- rule book

// ------------------------------------------------------------------ "Models" page: what each helper does
const MD_TABS = [["overview", "Overview"], ["bots", "Battle bots"], ["predictor", "Human predictor"], ["selector", "Team selector"],
  ["meta", "Predicted metagame"], ["analyzer", "Opponent analyzer"], ["verifier", "Verifier"]];

const MD_PAGES = {
  overview: `<h2>Models and helpers</h2>
    <p>Every helper in the game fills one <b>slot</b> that a trained model will plug into later. Today each slot has a
    <b>heuristic</b> (a hand-written algorithm) and a greyed-out <b>Model</b> option. All of them only see <b>public
    information</b>: your own team in full, and of the opponent only what the rules make visible or what has happened in
    the battle. They never read the hidden state of the battle, so they cannot cheat.</p>
    <table class="dict"><thead><tr><th>Helper</th><th>Where</th><th>What it answers</th></tr></thead><tbody>
      <tr><td><b>Battle bots</b></td><td>Lobby / team builder top bar (Opponent bot)</td><td>"Which action should I take?" &mdash; your opponent's policy</td></tr>
      <tr><td><b>Human predictor</b></td><td>Battle screen</td><td>"What would a player of this rating click here?"</td></tr>
      <tr><td><b>Team selector</b></td><td>Team builder (Random team / Suggested team)</td><td>"Which six Pokemon and sets should I bring under these rules?"</td></tr>
      <tr><td><b>Predicted metagame</b></td><td>Team builder card</td><td>"What will people use under these rules?"</td></tr>
      <tr><td><b>Opponent analyzer</b></td><td>Battle screen</td><td>"What does the opponent probably have, and how dangerous is it?"</td></tr>
      <tr><td><b>Verifier</b></td><td>Battle screen</td><td>"Is this statement about the position true, false or not knowable?"</td></tr>
    </tbody></table>
    <p class="muted">The heuristics' constants were tuned with <code>scripts/tune_heuristics.py</code>; the scripts in
    <code>scripts/eval_*.py</code> measure each one.</p>`,
  bots: `<h2>Battle bots</h2>
    <p>The opponent you play against. Pick one in the lobby, or change it in the team builder's top bar
    (<b>Opponent bot</b>) until you press Ready. The list comes from the server: a bot whose model files or PyTorch are
    missing is shown as not available.</p>
    <ul>
      <li><b>Random</b> &mdash; brings a random usage-based team and clicks a uniformly random legal action. A baseline.</li>
      <li><b>Max Damage</b> &mdash; always uses the move with the highest <i>expected</i> damage (accuracy, crits and the
        rules' damage formula included), estimated from public information. It only switches when it must.</li>
      <li><b>Greedy</b> (the heuristic bot) &mdash; scores every legal action for this turn: damage dealt and taken, KO and
        death chances, the damage race over the next turns, status, set-up, healing, switching into better type matchups,
        and the cost of a switch. It picks the best score. Its weights are the <code>W_*</code> constants in
        <code>heuristics/score.py</code>.</li>
      <li><b>Search Bot</b> &mdash; plans by simulation with nothing learned: it tries Greedy's best moves a few turns ahead
        in many guesses of your hidden team and judges each outcome by remaining HP.</li>
      <li><b>Trained Search Bot</b> &mdash; the same planning, with each outcome judged by a value network trained on
        100,000 games, and a team chosen by a second network.</li>
      <li><b>Frozen Bot (final)</b> &mdash; the final research bot: the Trained Search Bot's planning plus a running guess
        of what kind of player you are and a learned model of how opponents choose moves. Measured: about 80% against
        Greedy on a real Showdown server, and about 25&ndash;32% against Kakuna.</li>
      <li><b>Kakuna (imitation)</b> &mdash; a stand-in for Kakuna, Metamon's strongest public agent. A network trained on
        Kakuna's moves picks its actions (it matches Kakuna's own choice about half the time), and it brings a team from
        Kakuna's team set. It imitates Kakuna; it is not the real agent, which only plays through a Showdown server.</li>
    </ul>
    <p>How to read them: the bots never explain themselves in the log; to see what the greedy scores look like for
    <i>your</i> position, turn on the <b>Human predictor</b> at a high rating (it is built on the same scores).</p>`,
  predictor: `<h2>Human predictor</h2>
    <p>Answers "what would a player of rating <i>R</i> do here?" &mdash; not what wins. Enter a rating; the panel shows a
    probability for each of your legal actions.</p>
    <ul>
      <li>It takes the greedy bot's score for every action and turns the scores into probabilities with a softmax. The
        <b>temperature</b> depends on the rating: around <b>1000</b> the distribution is nearly flat (random clicks, plus a
        sizeable "blunder" chance); around <b>1800</b> it collapses onto the greedy choice.</li>
      <li>Read the top entry as "the most likely click", not "the best move". A 40% / 35% split means the predictor thinks
        a player at that level is close to a coin flip between the two.</li>
      <li>The panel also shows the temperature and blunder rate used, so you can see how sure it is.</li>
    </ul>
    <p class="muted">The trained version will be a rating-conditioned clone of real players once rated replays exist.</p>`,
  selector: `<h2>Team selector</h2>
    <p>The <b>Random team</b> and <b>Suggested team</b> buttons in the team builder. Each builds your whole team, legal
    under the room's rules (team size, tier, bans, clauses).</p>
    <ul>
      <li><b>Random team</b> &mdash; samples species by usage and each set (moves, item, ability, spread) from Smogon usage
        statistics.</li>
      <li><b>Suggested team</b> (heuristic) &mdash; a greedy builder: it adds one Pokemon at a time, weighing type coverage, shared
        weaknesses, roles (attackers, walls, hazard setters, spinners...), usage and the predicted metagame.</li>
      <li><b>Model</b> &mdash; reserved for the set-completion model.</li>
    </ul>
    <p>The selector only builds <i>your</i> team; the opponent bot builds its own.</p>`,
  meta: `<h2>Predicted metagame</h2>
    <p>The card in the team builder: which species people would use under the selected rules.</p>
    <ul>
      <li>It starts from real Smogon usage of the pool in force and re-weights it for the rules: tier bans, Sleep and OHKO
        clauses, held items off, a type chart that removes a type, and so on.</li>
      <li>Each row reads <b>predicted share / Smogon usage</b>. A species above its usage gains from these rules; below, it
        loses. The notes under the list say which rules moved things.</li>
    </ul>
    <p class="muted">The trained version (a counterfactual-ladder model) will take its place.</p>`,
  analyzer: `<h2>Opponent analyzer</h2>
    <p>Turn it on in the battle screen. For each opponent Pokemon it has seen, it estimates the hidden set from usage
    statistics and narrows it with everything revealed so far.</p>
    <ul>
      <li><b>Move list</b> &mdash; the moves it probably <i>carries</i>, with the chance of each (usage statistics),
        <b>not</b> a prediction of the move it will choose. "seen" means it has used the move. Moves your active Pokemon is
        immune to are greyed out with <i>no effect on you</i>.</li>
      <li><b>Ability / Item</b> &mdash; the remaining candidates and their chances.</li>
      <li><b>Speed</b> &mdash; its possible Speed range and the verdict: you outspeed it, it outspeeds you, depends on its
        investment, or <b>speed tie</b> (equal Speed: a coin flip decides the order each turn).</li>
      <li><b>Advice</b> &mdash; its hardest hit on you (move, chance it has it, damage), which of your Pokemon matches up
        best (damage dealt vs taken), and who is probably still on its bench.</li>
    </ul>`,
  verifier: `<h2>Verifier</h2>
    <p>Grades statements about the current position &mdash; type matchups, speed order, damage, KO chances and legality
    &mdash; using only public information, and says why.</p>
    <ul>
      <li><b>true</b> / <b>false</b>: provable from what is public, for every hidden possibility.</li>
      <li><b>unknown</b>: hidden information (the opponent's stats, ability, item, a hidden timer) could make it either.
        Unknown is an honest answer, not an error.</li>
      <li><b>Damage</b> claims are a share of the target's <i>maximum</i> HP and are accepted within &plusmn;8%. The panel
        shows the possible range: if the whole range is inside the claim's tolerance it is true, if it is entirely outside
        it is false, otherwise unknown.</li>
      <li><b>KO</b> claims call a KO "likely" at 55% or more. The panel shows the KO chance range over the hidden
        possibilities; a range that straddles 55% is unknown.</li>
      <li><b>Chance to hit and act</b> includes accuracy, evasion and conditions such as paralysis, sleep or confusion.
        The estimates assume the target stays in and nothing changes before your move.</li>
    </ul>`,
};

function renderModels(el) {
  const tab = MD_PAGES[M.mdTab] ? M.mdTab : "overview";
  el.innerHTML = `<div class="modal">
    <div class="modal-head"><h2>Models</h2>
      <div class="tabs">${MD_TABS.map(([id, l]) => `<button class="small ${tab === id ? "on" : ""}" data-mact="mdtab" data-tab="${id}">${l}</button>`).join("")}</div>
      <button data-mact="close">Close</button></div>
    <div class="modal-body rules">${MD_PAGES[tab]}</div></div>`;
}

function renderRulebook(el) {
  const gens = [["all", "All generations"], [1, "Gen 1"], [2, "Gen 2"], [3, "Gen 3"]];
  const groups = S.schema ? S.schema.groups : [];
  el.innerHTML = `<div class="modal">
    <div class="modal-head"><h2>Rule book</h2>
      <div class="tabs">${RB_TABS.map(([id, l]) => `<button class="small ${M.rbTab === id ? "on" : ""}" data-mact="rbtab" data-tab="${id}">${l}</button>`).join("")}</div>
      ${M.rbTab !== "general" ? `<select id="rb-gen">${gens.map(([v, l]) => `<option value="${v}" ${String(M.rbGen) === String(v) ? "selected" : ""}>${l}</option>`).join("")}</select>` : ""}
      ${M.rbTab === "bygen" ? `<select id="rb-group"><option value="">All rule types</option>${groups.map((g) => `<option value="${esc(g)}" ${M.rbGroup === g ? "selected" : ""}>${esc(g)}</option>`).join("")}</select>` : ""}
      <button data-mact="close">Close</button></div>
    <div class="modal-body" id="rb-body">${renderRulebookBody()}</div></div>`;
  const g = $("#rb-gen"); if (g) g.onchange = (ev) => { M.rbGen = ev.target.value === "all" ? "all" : Number(ev.target.value); $("#rb-body").innerHTML = renderRulebookBody(); };
  const gr = $("#rb-group"); if (gr) gr.onchange = (ev) => { M.rbGroup = ev.target.value; $("#rb-body").innerHTML = renderRulebookBody(); };
}

function optionLabel(field, value) {
  if (field.type === "bool") return value ? "On" : "Off";
  if (field.type === "int") return String(value);
  if (field.type === "counts") {
    const entries = Object.entries(value || {}).filter(([, n]) => n > 0);
    return entries.length ? entries.map(([k, n]) => `${(field.options.find((o) => o.value === k) || { label: k }).label} x${n}`).join(", ") : "none";
  }
  if (field.type === "flags") {
    const set = new Set(value || []);
    const labels = (field.options || []).filter((o) => set.has(o.value)).map((o) => o.label);
    return labels.length ? labels.join(", ") : "none";
  }
  const o = field.options.find((x) => String(x.value) === String(value));
  return o ? o.label : String(value);
}

function renderRulebookBody() {
  const sc = S.schema;
  if (M.rbTab === "general") {
    if (!M.rulesHtml) fetch("/static/rules.html").then((r) => r.text()).then((t) => { M.rulesHtml = t; if (M.open === "rules" && M.rbTab === "general") $("#rb-body").innerHTML = renderRulebookBody(); });
    return M.rulesHtml || '<div class="muted">Loading&hellip;</div>';
  }
  if (!sc) return '<div class="muted">Loading&hellip;</div>';
  const presets = { 1: sc.presets.gen1_ou.values, 2: sc.presets.gen2_ou.values, 3: sc.presets.gen3_ou.values };
  const showGens = M.rbGen === "all" ? [1, 2, 3] : [Number(M.rbGen)];
  if (M.rbTab === "bygen") {
    const groups = sc.groups.filter((g) => !M.rbGroup || g === M.rbGroup);
    const intro = `<p class="muted">What each generation's standard (OU) preset uses for every selectable rule. Cells highlighted in the "All generations" view differ between generations.
      On the rules page any of these can be combined freely; options greyed out there depend on another rule or on data not built yet.</p>`;
    const tables = groups.map((g) => {
      const fields = sc.fields.filter((f) => f.group === g);
      return `<h3>${esc(g)}</h3><table class="dict rb"><thead><tr><th style="width:34%">Rule</th>${showGens.map((x) => `<th>${GEN_NAMES[x]}</th>`).join("")}</tr></thead><tbody>
        ${fields.map((f) => {
          const vals = [1, 2, 3].map((x) => optionLabel(f, presets[x][f.key]));
          const differs = new Set(vals).size > 1;
          return `<tr><td><b>${esc(f.label)}</b><div class="muted" style="font-size:12px">${esc(f.desc)}</div></td>${showGens.map((x) => `<td class="${differs && showGens.length > 1 ? "diff" : ""}">${esc(vals[x - 1])}</td>`).join("")}</tr>`;
        }).join("")}</tbody></table>`;
    }).join("");
    return intro + tables;
  }
  // team rules and bans per generation
  const clauseFields = sc.fields.filter((f) => f.group === "Clauses");
  const fmtFields = sc.fields.filter((f) => f.group === "Format and team building");
  const cards = showGens.map((x) => {
    const p = presets[x], bl = sc.banlists[`gen${x}`] || {};
    const on = clauseFields.filter((f) => p[f.key] === true).map((f) => `<li><b>${esc(f.label)}</b> <span class="muted">${esc(f.desc)}</span></li>`).join("");
    const off = clauseFields.filter((f) => p[f.key] !== true).map((f) => esc(f.label)).join(", ");
    const bans = [];
    if ((sc.tierBans[p.tier] || []).length) bans.push(`species in the ${sc.tierBans[p.tier].join(" / ")} tier`);
    if (bl.abilities && bl.abilities.length) bans.push(`abilities: ${bl.abilities.join(", ")}`);
    if (bl.items && bl.items.length) bans.push(`items: ${bl.items.join(", ")}`);
    if (bl.moves && bl.moves.length) bans.push(`moves: ${bl.moves.join(", ")}`);
    if (bl.combos && bl.combos.length) bans.push(`combinations on one Pokemon: ${bl.combos.map((c) => c.join(" + ")).join("; ")}`);
    return `<div class="card sub"><h3 style="margin-top:0">${GEN_NAMES[x]} &mdash; ${esc(sc.presets[`gen${x}_ou`].label)}</h3>
      <div class="kv">
        <b>Format</b><div>${fmtFields.map((f) => `${esc(f.label)}: ${esc(optionLabel(f, p[f.key]))}`).join(" &middot; ")}</div>
        <b>Pool</b><div>${esc(optionLabel(sc.fields.find((f) => f.key === "species_pool"), p.species_pool))}; ${esc(optionLabel(sc.fields.find((f) => f.key === "type_chart"), p.type_chart))}; level ${p.level}</div>
        <b>Banned</b><div>${bans.length ? esc(bans.join(". ")) : "nothing beyond the tier"}</div>
        <b>Clauses on</b><div><ul style="margin:0;padding-left:18px">${on}</ul></div>
        <b>Clauses off</b><div class="muted">${off || "-"}</div>
      </div></div>`;
  }).join("");
  return `<p class="muted">Team legality under each generation's standard preset (Smogon OU). Tiers: Ubers allows everything; OU bans Ubers; Custom uses only the lists you pick (UU / NU ladders are not offered — the shipped pools are too thin once OU is banned). Custom rule sets take the pool's generation's banlist.</p><div class="col">${cards}</div>`;
}

function bindModal() {
  const el = $("#modal");
  el.onclick = (ev) => {
    if (ev.target === el) { closeModal(); return; }
    const b = ev.target.closest("[data-mact]");
    if (!b) return;
    const act = b.dataset.mact;
    if (act === "close") closeModal();
    else if (act === "open-dict") openModal("dict");
    else if (act === "tab") { M.tab = b.dataset.tab; M.selected = null; M.f = {}; renderModal(); }
    else if (act === "rbtab") { M.rbTab = b.dataset.tab; renderModal(); }
    else if (act === "mdtab") { M.mdTab = b.dataset.tab; renderModal(); }
    else if (act === "select") { M.selected = b.dataset.id; rerenderDict(); }
    else if (act === "clear-filters") { M.f = {}; setDictBody(); }
    else if (act === "sort-dir") { const s = M.sort[b.dataset.tab]; s.dir = s.dir === "asc" ? "desc" : "asc"; setDictBody(); }
  };
  el.onchange = (ev) => {
    const so = ev.target.closest("[data-sort]");
    if (so) {   // numbers default to descending (strongest first), names to ascending; the arrow button flips it
      M.sort[so.dataset.sort] = { key: so.value, dir: so.value === "name" ? "asc" : "desc" };
      setDictBody(); return;
    }
    const s = ev.target.closest("[data-filter]");
    if (!s) return;
    M.f[s.dataset.filter] = s.value;
    M.selected = null;
    setDictBody();
  };
  document.querySelectorAll("[data-modal]").forEach((b) => { b.onclick = () => openModal(b.dataset.modal); });
  document.addEventListener("keydown", (ev) => { if (ev.key === "Escape" && M.open) closeModal(); });
}


// ------------------------------------------------------------------ init
(async function init() {
  render();
  bindModal();
  try {
    [S.info, S.schema] = await Promise.all([api("/api/info").catch(() => null), api("/api/rules/schema")]);
    S.rules = reconcileRules(S.rules);   // saved rules may predate schema changes
    { const p = currentPool(); await ensureDex(p.gen, p.chart); }
  } catch (e) { $("#app").innerHTML = `<div class="card problems">Failed to load data: ${esc(e.message)}</div>`; return; }
  if (!S.dex.abilityCategories || !S.schema.fields.some((f) => f.key === "type_chart")) {
    toast("The server is running an older version than this page - restart 'python -m web.server' and hard-reload (Ctrl+F5).", false, 12000);
  }
  // resume a room from this tab if the page was reloaded
  try {
    const saved = JSON.parse(sessionStorage.getItem("pb.room") || "null");
    if (saved) { S.room = saved; S.screen = "builder"; await refresh(true); startPoll(); }
  } catch (e) { S.room = null; sessionStorage.removeItem("pb.room"); S.screen = "lobby"; }
  // quick links: ?screen=rules[&preset=gen1_ou] opens the rule selector; ?screen=builder&preset=gen1_ou starts a bot room
  const qs = new URLSearchParams(location.search), want = qs.get("screen"), preset = qs.get("preset");
  if (want && !S.room) {
    if (preset && S.schema.presets[preset]) applyPreset(preset);
    for (const kv of (qs.get("set") || "").split(";").filter(Boolean)) {   // &set=type_chart:gen1;level:50;bag_contents:{"potion":2}
      const i = kv.indexOf(":"), k = kv.slice(0, i), val = kv.slice(i + 1);
      const f = S.schema.fields.find((x) => x.key === k);
      if (!f || !S.rules) continue;
      try { S.rules.values[k] = f.type === "bool" ? val === "true" : f.type === "int" ? Number(val) : f.type === "counts" ? JSON.parse(val) : val; } catch (e) { /* ignore bad value */ }
    }
    if (want === "rules") { S.pendingMode = "bot"; S.rulesReturn = "lobby"; S.rulesReadOnly = false; S.screen = "rules"; }
    if (qs.get("modal")) {            // &modal=dict&tab=mechanics / &modal=rules&rbtab=bygen
      M.tab = qs.get("tab") || M.tab; M.rbTab = qs.get("rbtab") || M.rbTab;
      setTimeout(() => openModal(qs.get("modal")), 0);
    }
    else if (want === "builder") {
      try {
        await createRoom("bot", "random");
        if (qs.get("random")) { const r = await api("/api/random_team", "POST", { rules: currentRules() }); S.team = r.team.map((s) => ({ ...s })); while (S.team.length < 6) S.team.push(null); saveTeam(); render(); }
        if (qs.get("ready")) await submitTeam();   // &ready=1: straight into the battle
        return;
      } catch (e) { console.error(e); toast(e.message); }
    }
  }
  render();
})();
