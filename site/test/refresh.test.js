import { mock, test } from "node:test";
import assert from "node:assert/strict";

// main.js runs on import, so give it just enough of a page to run in.
const node = () => ({
  hidden: false, className: "", text: [],
  get firstElementChild() { return node(); },
  setAttribute() {}, addEventListener() {},
  append(...c) { this.text.push(...c); },
  replaceChildren(...c) { this.text = c; },
});
const doc = {
  issued_at_utc: "2026-11-07 04:00", data_as_of_utc: "2026-11-07 03:00", horizons_h: [1],
  stations: [{ station: "a", place: "Maricopa, Arizona", forecasts: [] }],
};

test("a page left open warns that its forecast is stale when every refresh fails", async () => {
  const nodes = {};
  let refresh, online = true;
  mock.timers.enable({ apis: ["Date"], now: new Date("2026-11-07T04:10:00Z") });
  globalThis.document = {
    visibilityState: "visible", addEventListener() {}, createElement: node,
    getElementById: (id) => (nodes[id] ??= node()),
  };
  globalThis.fetch = async () => {
    if (!online) throw new Error("offline");
    return { ok: true, json: async () => doc };
  };
  const realSetInterval = globalThis.setInterval;
  globalThis.setInterval = (fn) => { refresh = fn; };
  const settle = () => new Promise((r) => setImmediate(r));
  try {
    await import("../main.js");
    await settle();
    assert.equal(nodes.notice.hidden, true);

    online = false;
    mock.timers.tick(4 * 3_600_000);
    refresh();
    await settle();
    assert.equal(nodes.notice.hidden, false);
    assert.match(nodes.notice.text.join(""), /issued 4 h ago/);
  } finally {
    globalThis.setInterval = realSetInterval;
    mock.timers.reset();
  }
});
