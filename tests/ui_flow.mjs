// Headless console test: loads the real index.html in jsdom against a live
// server.  Run:  node tests/ui_flow.mjs <base-url>
// Drives the buttons the operator would click and asserts on the rendered
// table and on the server state.

import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";
import { createRequire } from "node:module";

// jsdom is not a project dependency; install it where you run this script or
// point GSB_JSDOMPATH at a node_modules directory that contains it.
const require = createRequire(import.meta.url);
let jsdom;
try {
  jsdom = require("jsdom");
} catch {
  const fallback = process.env.GSB_JSDOMPATH;
  if (!fallback) {
    console.log("SKIP ui_flow: jsdom not installed (npm i jsdom)");
    process.exit(0);
  }
  jsdom = createRequire(path.join(fallback, "noop.js"))("jsdom");
}
const { JSDOM } = jsdom;

const BASE = process.argv[2] || "http://127.0.0.1:8765";
const htmlPath = path.resolve("app/static/index.html");

async function call(path, method = "GET", payload) {
  const res = await fetch(BASE + path, {
    method,
    headers: { "Content-Type": "application/json" },
    body: payload === undefined ? undefined : JSON.stringify(payload),
  });
  const body = await res.json();
  return { status: res.status, body };
}

async function makeConsole() {
  const dom = new JSDOM(fs.readFileSync(htmlPath, "utf8"), {
    url: BASE + "/",
    runScripts: "dangerously",
    pretendToBeVisual: true,
  });
  const { window } = dom;
  window.fetch = (input, init) => fetch(new URL(input, BASE), init);
  // let the page settle
  await new Promise((r) => setTimeout(r, 150));
  return window;
}

const runState = async (rid) => (await call(`/api/runs/${rid}`)).body;

function tableRows(window) {
  return [...window.document.querySelectorAll("#planTable tbody tr")].map((tr) =>
    tr.textContent.replace(/\s+/g, " ").trim()
  );
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

async function waitFor(fn, label, timeout = 5000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeout) {
    if (await fn()) return;
    await sleep(50);
  }
  throw new Error("timeout waiting for " + label);
}

let failures = 0;
async function check(label, fn) {
  try {
    await fn();
    console.log(`  PASS  ${label}`);
  } catch (e) {
    failures += 1;
    console.log(`  FAIL  ${label}: ${e.message}`);
  }
}

const total = 53;
const gb = 8;
console.log("== console: create run (2 processes) ==");

const window = await makeConsole();
window.document.getElementById("total").value = String(total);
window.document.getElementById("gb").value = String(gb);
window.document.getElementById("seed").value = "20261201";
window.document.getElementById("gb").dispatchEvent(new window.Event("input"));
window.document.getElementById("pc").value = "2";
window.document.getElementById("createBtn").click();

await waitFor(async () => {
  const t = window.document.getElementById("runLabel").textContent;
  const plan = window.document.getElementById("planIdentity").textContent;
  return t.includes("gen 1") && /run \w+/.test(t) && /round 0 · gen 1 · 2 进程/.test(plan);
}, "run loaded in console");
const pageRunId = window.document.getElementById("runLabel").textContent.match(/run (\w+)/)[1];
console.log(`  console is driving run ${pageRunId}`);

await check("table shows step 0 for both ranks", async () => {
  const rows = tableRows(window);
  assert.ok(rows.some((r) => r.startsWith("rank 0")), "no rank 0 row");
  assert.ok(rows.some((r) => r.startsWith("rank 1")), "no rank 1 row");
  assert.ok(!rows.some((r) => r.startsWith("rank 2")), "unexpected rank 2 row");
  const id = window.document.getElementById("planIdentity").textContent;
  assert.match(id, /round 0 · gen 1 · 2 进程/);
});

const plan0 = (await call(`/api/runs/${pageRunId}/plan?start_step=0&num_steps=1`)).body;
const oldShards = plan0.steps[0].ranks.map((r) => r.samples);

console.log("== switch to 4 processes behind the operator's back ==");
const switched = await call(`/api/runs/${pageRunId}/switch`, "POST", {
  process_count: 4,
  generation: 1,
  round_no: 0,
});
assert.equal(switched.status, 200, JSON.stringify(switched.body));

await check("stale confirm is rejected and page refreshes to the new table", async () => {
  // The page still displays the 2-rank table from before the switch.
  const before = window.document.getElementById("planIdentity").textContent;
  assert.match(before, /gen 1 · 2 进程/);
  window.document.getElementById("ackBtn").click();
  await waitFor(
    () => /gen 2 · 4 进程/.test(window.document.getElementById("planIdentity").textContent),
    "refreshed 4-process table"
  );
  const st = await runState(pageRunId);
  assert.equal(st.confirmed_steps, 0, "old shard must not be committed");
  assert.equal(st.process_count, 4);
  assert.equal(st.generation, 2);
  const rows = tableRows(window);
  assert.ok(rows.some((r) => r.startsWith("rank 3")), "new table lacks rank 3");
  const toast = window.document.getElementById("toast").textContent;
  assert.match(toast, /已失效.*重新确认/);
});

await check("operator re-confirms the refreshed 4-rank table", async () => {
  const identity = window.document.getElementById("planIdentity").textContent;
  assert.match(identity, /round 0 · gen 2 · 4 进程/);
  window.document.getElementById("ackBtn").click();
  await waitFor(async () => (await runState(pageRunId)).confirmed_steps === 1, "step 0 advanced");
  // Submitted shards must equal the 4-rank cut of step 0.
  const plan = (await call(`/api/runs/${pageRunId}/plan?start_step=0&num_steps=1`)).body;
  const flat = plan.steps[0].ranks.flatMap((r) => r.samples);
  assert.deepEqual(flat, oldShards.flat(), "global slot sequence changed");
});

console.log("== prefetch, switch, then confirm the prefetched plan ==");
await check("prefetched plan is invalidated by a switch, not committed", async () => {
  window.document.getElementById("prefetchBtn").click();
  await waitFor(
    () => /gen 2 · 4 进程/.test(window.document.getElementById("planIdentity").textContent),
    "prefetched plan shown"
  );
  const sw = await call(`/api/runs/${pageRunId}/switch`, "POST", {
    process_count: 2,
    generation: 2,
    round_no: 0,
  });
  assert.equal(sw.status, 200, JSON.stringify(sw.body));
  window.document.getElementById("ackBtn").click();
  await waitFor(
    () => /gen 3 · 2 进程/.test(window.document.getElementById("planIdentity").textContent),
    "refreshed 2-process table"
  );
  const st = await runState(pageRunId);
  assert.equal(st.confirmed_steps, 1, "prefetched old shard must not advance");
  assert.equal(st.generation, 3);
  assert.equal(st.process_count, 2);
});

console.log("== confirm the step under the new group, then switch+next-round race ==");
await check("step 1 confirms under 2 processes", async () => {
  window.document.getElementById("ackBtn").click();
  await waitFor(async () => (await runState(pageRunId)).confirmed_steps === 2, "step 1 advanced");
});

await check("switch during next-round generation keeps the assignment table", async () => {
  // Finish the round through the API using the rendered group.
  const st = await runState(pageRunId);
  for (let step = st.confirmed_steps; step < st.steps_total; step++) {
    for (let rank = 0; rank < st.process_count; rank++) {
      await call(`/api/runs/${pageRunId}/confirm`, "POST", {
        generation: st.generation,
        process_count: st.process_count,
        round_no: st.current_round,
        step,
        rank,
      });
    }
  }
  window.document.getElementById("refreshBtn").click();
  await waitFor(
    () => /已确认 7\/7 步/.test(window.document.getElementById("planIdentity").textContent),
    "completed round shown"
  );
  window.document.getElementById("nextRoundBtn").click();
  await waitFor(
    () => /round 1 · gen 4/.test(window.document.getElementById("planIdentity").textContent),
    "round 1 shown"
  );
  const after = await runState(pageRunId);
  assert.equal(after.current_round, 1);
  assert.equal(after.confirmed_steps, 0);
  const rows = tableRows(window);
  assert.ok(rows.some((r) => r.startsWith("rank 1")), "new round table missing ranks");
  assert.ok(!rows.some((r) => /已确认/.test(r) && r.startsWith("rank")), "stale confirmed rows");
});

console.log("== late prefetch response must not overwrite the newer table ==");
await check("stale in-flight plan is discarded", async () => {
  const st = await runState(pageRunId);
  const curRound = st.current_round;
  const curGen = st.generation;
  const curPc = st.process_count;

  let release;
  const gate = new Promise((r) => { release = r; });
  let held = false;
  const rawFetch = window.fetch;
  window.fetch = async (u, i) => {
    const url = new URL(u, BASE);
    const r = await rawFetch(url, i);
    if (
      !held &&
      url.pathname.endsWith("/plan") &&
      url.searchParams.get("num_steps") === "1"
    ) {
      held = true;
      const body = await r.json();
      await gate; // hold this response until the state has moved on
      return new Response(JSON.stringify(body), {
        status: r.status,
        headers: { "Content-Type": "application/json" },
      });
    }
    return r;
  };

  window.document.getElementById("prefetchBtn").click();
  await waitFor(() => held, "prefetch request in flight");

  // A switch lands while the response is still in transit.
  const newPc = curPc === 2 ? 4 : 2;
  const sw = await call(`/api/runs/${pageRunId}/switch`, "POST", {
    process_count: newPc,
    generation: curGen,
    round_no: curRound,
  });
  assert.equal(sw.status, 200, JSON.stringify(sw.body));

  // The page adopts the new state and reloads the table (as a switch would),
  // then the old prefetch response lands on top of it.
  window.eval(`current = ${JSON.stringify(sw.body)}; renderRun(); loadPlan();`);
  await waitFor(
    async () =>
      new RegExp(`gen ${sw.body.generation} · ${newPc} 进程`).test(
        window.document.getElementById("planIdentity").textContent
      ),
    "new table loaded"
  );
  release();
  await sleep(400);

  const identity = window.document.getElementById("planIdentity").textContent;
  assert.match(identity, new RegExp(`gen ${sw.body.generation} · ${newPc} 进程`));
  // The displayed plan covers up to 6 steps; every step must be cut for the
  // new group, and the old (in-flight) plan must not have replaced it.
  const stepPlans = window.document.querySelectorAll("#planTable tbody tr.step-head");
  const rankRows = tableRows(window).filter((r) => r.startsWith("rank"));
  assert.ok(stepPlans.length > 0, "no steps rendered");
  assert.equal(
    rankRows.length,
    stepPlans.length * newPc,
    `table has ${rankRows.length} rank rows for ${stepPlans.length} steps`
  );
  const ranksPerStep = [];
  for (const head of stepPlans) {
    let n = 0;
    for (let n2 = head.nextElementSibling; n2 && !n2.classList.contains("step-head"); n2 = n2.nextElementSibling) n += 1;
    ranksPerStep.push(n);
  }
  assert.deepEqual(ranksPerStep, ranksPerStep.map(() => newPc));
  window.fetch = rawFetch;
});

console.log(failures ? `\nUI FLOW FAILED (${failures})` : "\nUI FLOW OK");
process.exit(failures ? 1 : 0);
