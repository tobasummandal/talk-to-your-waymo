/* Mock D: the LIVE backend (loaded by ../mock-d-dashboard.html, after fake-backend.js).
 *
 * Active only when the page is served by integration/live_server.py (python start.py), which puts the
 * drive and `window.MOCKD_DATA.live` in place through /api/drive.js. It then replaces every key of
 * fake-backend.js with a real one, with the same signatures, so the page engine is unchanged:
 *
 *   sceneLabels    the drive's own description (conversation_memory's nuPlan scene)
 *   events         found in the drive's tracks by integration/drives.py (docs/INTEGRATION.md section 3)
 *   proactive      the event's one-line explanation, written by drives.py from the same numbers
 *   script         suggested questions around each event (drives.py); no scripted answers: every
 *                  question, suggested or typed, goes to integration.session.Session through /api/ask
 *   unscripted     the quick answer shown while the backend works: read from the drive at that moment
 *   latency*       placeholders until the reply arrives with its measured stages
 *   resolution, attribution, replyMeta   read from the backend's reply
 *
 * Opened from file:// or behind the plain emotion server, this file does nothing and the page stays
 * on fake-backend.js (labelled as scripted).
 */
(function () {
  "use strict";
  const MD = window.MOCKD_DATA || {};
  if (!MD.live || !MD.drive || !MD.fake) return;
  const fake = MD.fake, drive = MD.drive;
  const ids = drive.playlist;
  const scene = (id) => drive.scenes[id];
  const sceneOfT = (h, T) => { const s = h.segs.find((x) => T >= x.t0 && T < x.t0 + x.dur) || h.segs[h.segs.length - 1]; return s; };

  function fastPath(F, h) {
    // what the car can say at once, from the recorded drive (INTEGRATION.md 6: provisional answer)
    const parts = ["Right now we're at " + h.r1(F.ego.v) + " m/s (" + h.mph(F.ego.v) + " mph)"];
    if (F.lead) parts.push("the vehicle ahead in our lane is " + F.lead.fwd.toFixed(0) + " m away");
    else if (F.nearest) parts.push("the closest road user is " + F.nearest.dist.toFixed(0) + " m away, " + h.sideWord(F.nearest));
    if (F.ctx.events.length) parts.push(F.ctx.events.map((e) => e.title.toLowerCase()).join(", "));
    return parts.join("; ") + ".";
  }
  function chipsAt(F, h) {
    const c = [h.chip("our speed", h.r1(F.ego.v) + " m/s", F.T)];
    if (F.lead) c.push(h.agentChip(F.lead, F.T, "vehicle ahead (agent " + F.lead.id + ")"));
    else if (F.nearest) c.push(h.agentChip(F.nearest, F.T, "closest (agent " + F.nearest.id + ")"));
    return c;
  }
  function pending(F, h) {
    const wait = "Waiting for the full answer (X-CPS + " + ((MD.live.info || {}).answer_model || "the language model") + ").";
    return {
      provisional: fastPath(F, h), calm: wait, curious: wait, anxious: wait, confused: wait,
      chips: chipsAt(F, h),
      update(N) { return "Now " + h.r1(N.ego.v) + " m/s" + (N.lead ? ", vehicle ahead " + N.lead.fwd.toFixed(0) + " m" : "") + "."; },
    };
  }

  const live = {
    sceneLabels: Object.fromEntries(ids.map((id) => [id, id + ": " + (scene(id).description || "nuPlan drive")])),
    events: Object.fromEntries(ids.map((id) => [id, (scene(id).events || []).map((e) => ({ ...e }))])),
    offlineEmotionCues: fake.offlineEmotionCues, // only if the emotion routes fail (labelled stand-in)
    latencySeconds: { A: 0, fact: 0, C: 0, D: 0 },
    latencyStages() { return [["waiting for the backend (measured when it answers)", 0]]; },
    script(h) {
      const out = [];
      h.segs.forEach((s) => (scene(s.id).suggestions || []).forEach((q) => out.push({
        id: s.i + ":" + q.id, seg: s.i, from: s.t0 + q.from, to: s.t0 + q.to, at: s.t0 + q.at,
        cat: "?", sub: "live", latency: 0, text: q.text, keys: [],
        resolve() { return { trace: ["resolved by conversation memory on the backend (see the reply)"] }; },
        answer(F) { return pending(F, h); },
      })));
      return out;
    },
    unscripted(F, h) { return pending(F, h); },
    proactive: {
      text(e) { return e.text || e.title; },
      chips(e, F, h) {
        const a = e.agent != null ? F.agents.find((x) => x.id === e.agent) : null;
        const c = [h.chip("our speed", h.r1(F.ego.v) + " m/s", F.T)];
        if (a) c.unshift(h.agentChip(a, F.T, (a.type === "pedestrian" ? "pedestrian" : "agent") + " " + a.id));
        return c;
      },
    },
    resolution(t) {
      const rep = t.reply;
      if (!rep || !rep.resolution) return { agent_id: null, aboutT: t.T, agent_source: "pending", frame_source: "pending" };
      const r = rep.resolution, a = rep.about || {};
      const seconds = a.seconds != null ? a.seconds : r.frame != null ? r.frame * 0.1 : t.F.f * 0.1;
      return { agent_id: a.agent != null ? a.agent : r.agent_id, aboutT: t.F.seg.t0 + seconds, agent_source: r.agent_source, frame_source: r.frame_source };
    },
    attribution(t) { return t.reply && t.reply.evidence ? { xcps_evidence: t.reply.evidence } : { pending: "X-CPS's evidence arrives with the answer" }; },
    replyMeta(t) { const r = t.reply || {}; return { llm_calls: r.llm_calls, cost_usd: r.cost_usd }; },
    notes: { evidence: "From X-CPS (integration.answer.evidence_of): what the answer prompt was built from." },
  };
  MD.fake = Object.assign({}, fake, live);
  MD.isLive = true;
})();
