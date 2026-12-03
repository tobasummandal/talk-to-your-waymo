/* Mock D: fake backend content (loaded by ../mock-d-dashboard.html, after drive.js).
 *
 * Everything in this file is scripted or invented for the demo. Each entry says what will replace
 * it. The page keeps only the mechanics and the real parameters (the HMM transitions, the
 * classifier's confusion matrix, the style directives and the answer prompt templates).
 *
 * Functions receive `h`, helpers from the page's engine:
 *   L (latencySeconds), DT, segs, events, memory, clamp, fmtT, r1, r0, mph, sideWord, chip,
 *   agentChip, remember, entityList, relOf, ego, tOf
 * and F = facts at a moment: { T, seg, f, ego, agents, lead, nearest, light, ctx, plan }.
 */
window.MOCKD_DATA = window.MOCKD_DATA || {};
window.MOCKD_DATA.fake = {
  // Scene names shown on the timeline. Real: the scene's own description.
  sceneLabels: {
    multi_vehicle: "multi_vehicle (X-CPS study scene)",
    crossing_vehicle: "crossing_vehicle (X-CPS study scene)",
    red_light: "red_light (X-CPS study scene)",
    synthetic_cut_in: "synthetic_cut_in (SYNTHETIC, X-CPS format)",
  },

  // Events per scene (frame ranges), hand-annotated from the tracks with the rules in
  // docs/INTEGRATION.md section 3. They drive the context level (active / notable / cruising),
  // proactive offers and timeline markers. Real: an event detector over the live tracks.
  events: {
    crossing_vehicle: [
      { kind: "crossing", f0: 0, f1: 14, level: "active", agent: 2, proactive: true, title: "Vehicle crossing ahead" },
      { kind: "red", f0: 30, f1: 123, level: "notable", proactive: true, title: "Light commanded red (detector: not detected)" },
    ],
    red_light: [{ kind: "red", f0: 30, f1: 123, level: "notable", proactive: true, title: "Traffic light ahead turned red" }],
    synthetic_cut_in: [
      { kind: "cutin", f0: 38, f1: 48, level: "active", agent: 21, proactive: true, title: "Car cutting in ahead" },
      { kind: "braking", f0: 45, f1: 59, level: "active", proactive: false, title: "Hard braking" },
    ],
    multi_vehicle: [{ kind: "passing", f0: 70, f1: 90, level: "notable", agent: 3, proactive: false, title: "Car passing on the left" }],
  },

  // OFFLINE STAND-IN for the trained text classifier, used only when the page cannot reach the emotion
  // server (opened from file://, or the server is not running) and labelled "offline stand-in, not the
  // model" wherever it shows. Real: integration/emotion_server.py (python -m integration.emotion_server).
  offlineEmotionCues: {
    anxious: [[/\bhit (us|me)\b/i, "'hit us'"], [/\bcrash/i, "'crash'"], [/\b(safe|unsafe)\b/i, "'safe'"], [/\bscar(ed|y)\b/i, "'scared'"], [/\btoo close\b/i, "'too close'"], [/\bso hard\b/i, "'so hard'"], [/\b(whoa|wait|oh no)\b/i, "startle word"], [/[?!]{2,}/, "'?!' / '??'"], [/\bdanger/i, "'danger'"]],
    curious: [[/\bexactly\b/i, "'exactly'"], [/\binputs?\b/i, "asks about inputs"], [/\bhow does\b/i, "'how does'"], [/\b(planner|model|sensor|predictor|data)\b/i, "technical term"], [/\bdetails?\b/i, "'detail'"]],
    confused: [[/\b(don'?t|do not) (get|understand)\b/i, "'I don't get it'"], [/\bhuh\b/i, "'huh'"], [/\bconfus/i, "'confused'"], [/\bmakes? no sense\b|\bdoesn'?t make sense\b/i, "'makes no sense'"], [/\bagain\b/i, "'again'"], [/\bwhat do you mean\b/i, "'what do you mean'"]],
  },

  // Simulated seconds until the full answer, per question type (X-CPS: C/D pay for KernelSHAP).
  // Real: the backend's measured latency_s. The emotion estimate is not in these stages: the page
  // measures it (the Pipeline tab shows the emotion server's own timings).
  latencySeconds: { A: 6, fact: 2, C: 20, D: 20 },
  latencyStages(turn, scale, L) {
    const L0 = turn.latency * scale;
    if (turn.cat === "C" || turn.cat === "D") {
      return [["ack", 0.2], ["fast path (scene reads)", 0.8], ["classify question (1 LLM call)", 1.5 * scale], ["KernelSHAP attribution", Math.max(0, L0 - 6.5 * scale)], ["final GPT-4o call", 3.5 * scale], ["staleness check", 0.1]];
    }
    if (turn.latency === L.fact) return [["ack", 0.2], ["memory lookup", 0.3], ["fast path render", Math.max(0.1, L0 - 0.5)]];
    return [["ack", 0.2], ["fast path (scene reads)", 0.8], ["classify question", 1.5 * scale], ["final GPT-4o call", Math.max(0.5, L0 - 2.5 * scale)]];
  },

  // The scripted conversation: when each question fits, how memory resolves it, and the answer in
  // each of the four styles. Real: integration.session.Session.ask (memory + X-CPS + our prompt).
  script(h) {
    const { L, DT, segs, events, memory, fmtT, r1, r0, mph, sideWord, chip, agentChip, remember, entityList, relOf, ego, tOf } = h;
    return [
    {
      id: "t1", seg: 0, from: 1.0, to: 11.5, at: 4.0, cat: "A", sub: "EGO_ATTR / scene summary", latency: L.A,
      text: "What is the car paying attention to right now?", keys: [/paying attention|right now|around us|attention/i],
      resolve(F, T) {
        const ld = F.lead, nr = F.nearest; const trace = ["no referring expression; summarise the scene at " + fmtT(T)];
        if (ld) { remember(ld, "the car ahead in our lane", T, "t1"); trace.push("register agent " + ld.id + " as 'the car ahead in our lane' (" + ld.key + ")"); }
        if (nr && (!ld || nr.key !== ld.key)) { remember(nr, "the closest car (" + sideWord(nr) + ")", T, "t1"); trace.push("register agent " + nr.id + " as closest car"); }
        return { target: ld, trace };
      },
      answer(F, st) {
        const ld = F.lead, nr = F.nearest, n = F.agents.length, v = F.ego.v;
        const latmax = Math.max(...F.agents.filter((a) => a.fwd > 0).map((a) => Math.abs(a.vLat)), 0);
        const ldTxt = ld ? ld.fwd.toFixed(0) + " m ahead at " + r1(ld.v) + " m/s" : "not present";
        return {
          provisional: "Cruising at " + r1(v) + " m/s with " + n + " vehicles tracked" + (ld ? "; the car ahead is " + ld.fwd.toFixed(0) + " m away." : "."),
          calm: "We're cruising at " + r1(v) + " m/s (" + mph(v) + " mph) and tracking " + n + " vehicles. The one that matters most is the car ahead in our lane, " + ldTxt + ", so the gap is holding steady. The closest car is " + nr.dist.toFixed(0) + " m away, " + sideWord(nr) + ", in its own lane.",
          curious: "The planner currently sees " + n + " tracked vehicles (it can attend to up to 19) and its 0.5 s plan keeps " + r1(v) + " m/s at heading " + r1(F.ego.h) + "°. The most relevant input is the lead vehicle, agent " + (ld ? ld.id : "-") + ", " + ldTxt + " with a closing rate of " + (ld ? ld.closing.toFixed(1) : "0") + " m/s, so no reaction is needed. No tracked car ahead is moving sideways toward our lane (largest lateral speed " + latmax.toFixed(1) + " m/s).",
          anxious: "Everything is steady: the car ahead is " + (ld ? ld.fwd.toFixed(0) + " m away" : "far away") + " and we're matching its speed.",
          confused: "Think of following a car on a highway at a safe distance: the car in front of us is " + (ld ? ld.fwd.toFixed(0) + " m ahead, about " + Math.round(ld.fwd / 4.5) + " car lengths," : "far ahead,") + " and we're keeping that gap.",
          chips: [chip("ego speed", r1(v) + " m/s", F.T), ld ? agentChip(ld, F.T, "lead vehicle (agent " + ld.id + ")") : null, chip("vehicles tracked", String(n), F.T), agentChip(nr, F.T, "closest (agent " + nr.id + ")")].filter(Boolean),
          update(N) { return "Now: " + r1(N.ego.v) + " m/s" + (N.lead ? ", car ahead " + N.lead.fwd.toFixed(0) + " m" : ", no car ahead in our lane") + "."; },
        };
      },
    },
    {
      id: "t2", seg: 1, from: 12.4, to: 16.5, at: 12.9, cat: "C", sub: "WHY_ACTION (safety)", latency: L.C,
      text: "Wait, is that car going to hit us?!", keys: [/hit us|crash|collide|going to hit/i],
      resolve(F, T) {
        const ev = F.ctx.events.find((e) => e.agent != null && e.seg === F.seg.i);
        const trace = ["'that car' → candidates:"];
        const cands = [];
        if (ev) { const ag = F.seg.scene.agents.find((a) => a.id === ev.agent); const r = relOf(F.seg, F.f, ag); cands.push({ r, why: "agent in active event '" + ev.title + "'", score: 3 }); }
        for (const ent of entityList()) cands.push({ ent, why: "remembered: " + ent.labels[0] + " (" + ent.key + (ent.seg !== F.seg.i ? ", earlier scene, not tracked now" : "") + ")", score: ent.seg === F.seg.i ? 2 : 0 });
        cands.forEach((c) => trace.push("  · " + c.why + " → score " + c.score));
        const best = cands.sort((a, b) => b.score - a.score)[0];
        const target = best && best.r ? best.r : (F.nearest || null);
        if (target) { remember(target, "the car crossing ahead", T, "t2"); trace.push("resolved to agent " + target.id + " (" + target.key + ")"); }
        return { target, trace };
      },
      answer(F, st, R) {
        const t = R.target, v = F.ego.v;
        const clear = t ? Math.max(0.1, (2 - Math.abs(t.left)) / Math.max(Math.abs(t.vLat), 0.1)) : 0;
        const tta = t ? t.fwd / Math.max(v, 0.1) : 0;
        const latTxt = t ? Math.abs(t.vLat).toFixed(1) : "0";
        const leaving = t && Math.abs(t.left) > 2 ? "has already left our lane" : "is leaving our lane";
        return {
          provisional: t ? "No, it's " + t.fwd.toFixed(0) + " m ahead and moving out of our path." : "No vehicle is on a collision course.",
          anxious: "No, you're safe: that car is crossing " + t.fwd.toFixed(0) + " m ahead and " + leaving + ". It moves sideways at " + latTxt + " m/s and will be long gone before we reach that spot, about " + tta.toFixed(0) + " s away.",
          calm: "No, it's crossing " + t.fwd.toFixed(0) + " m ahead and " + leaving + " well before we arrive. We're holding " + r1(v) + " m/s because nothing stays in our path.",
          curious: "No: agent " + t.id + " is " + t.fwd.toFixed(1) + " m ahead moving across our heading at " + latTxt + " m/s, so it " + (Math.abs(t.left) > 2 ? "is already out of our lane band (±2 m)" : "leaves our lane band (±2 m) within " + clear.toFixed(1) + " s") + ", while we need " + tta.toFixed(1) + " s to get there. The planner's 0.5 s plan keeps " + r1(v) + " m/s; in X-CPS terms this is a why-not-slow-down question (category D) whose evidence is the predictor's forecast for agent " + t.id + ".",
          confused: "No, that car is " + t.fwd.toFixed(0) + " m ahead and already moving out of our way, like someone crossing a hallway far ahead of you. By the time we get there, it will be gone.",
          chips: [agentChip(t, F.T, "crossing vehicle (agent " + t.id + ")"), chip("lateral speed", latTxt + " m/s", F.T), chip("time for us to reach it", tta.toFixed(1) + " s", F.T), chip("ego speed", r1(v) + " m/s", F.T)],
          update(N) {
            const still = N.seg.i === F.seg.i && N.agents.find((a) => a.key === t.key);
            return (still ? "That car is now " + still.dist.toFixed(0) + " m away and out of our path." : "That car has fully crossed and is no longer tracked.") + (N.ctx.events.length ? " New since then: " + N.ctx.events.map((e) => e.title.toLowerCase()).join("; ") + "." : "");
          },
        };
      },
    },
    {
      id: "t3", seg: 1, from: 13.5, to: 24.7, at: 17.0, cat: "A", sub: "memory lookup (no LLM)", latency: L.fact,
      text: "Is that the same car that was in front of us before?", keys: [/same (car|one|vehicle)/i],
      resolve(F, T) {
        const ents = entityList(); const trace = [];
        const recent = ents.find((e) => e.mentions.includes("t2")) || ents[0];
        const before = ents.find((e) => e.labels.some((l) => /ahead in our lane/.test(l)) && (!recent || e.key !== recent.key));
        trace.push("'that car' → most recently discussed: " + (recent ? recent.labels[0] + " (" + recent.key + ")" : "none"));
        trace.push("'in front of us before' → " + (before ? before.labels[0] + " from " + fmtT(before.firstT) + " (" + before.key + ")" : "no earlier car in front in memory"));
        if (recent && before) trace.push("compare keys " + recent.key + " vs " + before.key + " → " + (recent.key === before.key ? "same" : "different") + "; ids are namespaced by scene, so scene-1 agent 2 ≠ scene-2 agent 2");
        return { recent, before, trace };
      },
      answer(F, st, R) {
        const { recent, before } = R;
        if (!recent || !before) {
          const msg = "I don't have an earlier car in front of us in this conversation" + (recent ? "; the car you asked about is " + recent.labels[0] + "." : ".");
          return { provisional: msg, calm: msg, curious: msg, anxious: msg, confused: msg, chips: [], update: () => "" };
        }
        const same = recent.key === before.key;
        const dup = segs[before.seg].scene.agents.some((a) => a.id === recent.id) && recent.seg !== before.seg;
        return {
          provisional: same ? "Yes, same car." : "No, a different car.",
          calm: same ? "Yes, it's the same car." : "No, it's a different car. The one in front of us earlier (" + fmtT(before.firstT) + ") was the car ahead in our lane; the one you just asked about was crossing the road. The earlier car is no longer being tracked.",
          curious: same ? "Yes, same track id." : "No. Earlier we discussed agent " + before.id + " of scene " + (before.seg + 1) + " (" + before.scene + "), the lead vehicle in our lane; this is agent " + recent.id + " of scene " + (recent.seg + 1) + " (" + recent.scene + "), crossing at heading " + r0(segs[recent.seg].scene.agents.find((a) => a.id === recent.id).track[0][2]) + "°." + (dup ? " Scene " + (before.seg + 1) + " also has an 'agent " + recent.id + "', a different vehicle, so memory keys cars by scene and id, never id alone." : ""),
          anxious: same ? "Yes, the same car, and it's not close to us." : "No, a different car, and neither one is close to us now.",
          confused: same ? "Yes, it's the same car." : "No, they're two different cars: the first one drove in front of us in our lane; this one crossed the road ahead.",
          chips: [chip("earlier: " + before.labels[0], "agent " + before.id + ", scene " + (before.seg + 1), before.firstT), chip("now: " + recent.labels[0], "agent " + recent.id + ", scene " + (recent.seg + 1), recent.firstT)],
          update: () => "",
        };
      },
    },
    {
      id: "t4", seg: 2, from: 27.8, to: 37.1, at: 29.0, cat: "D", sub: "WHY_NOT_ACTION", latency: L.D,
      text: "I don't get it, the light is red, so why aren't we slowing down?", keys: [/red|light|signal/i],
      resolve(F, T) {
        memory.lastAction = { desc: "kept " + r1(F.ego.v) + " m/s at a red light", T, turn: "t4" };
        return { target: null, trace: ["'the light' → traffic light of scene " + (F.seg.i + 1) + " (commanded " + F.light.cmd + ")", "'slowing down' → expected ego action not taken (why-not, category D)", "register last ego action: keep speed at red light"] };
      },
      answer(F, st) {
        const v = F.ego.v, p = F.light.p, pct = Math.round(p * 100);
        const ag = F.agents[0];
        const agTxt = ag ? "agent " + ag.id + ", " + ag.dist.toFixed(0) + " m " + sideWord(ag) : "no other vehicle";
        const p90 = F.seg.scene.red_probability[90];
        return {
          provisional: "Short answer: this car's planner doesn't read traffic lights. Full explanation coming.",
          confused: "Plain version: this car's driving software doesn't use the traffic light when it decides how to drive. It's like a driver who only watches the other cars and never looks up at the signal: nothing ahead of us is slowing, so it keeps " + r1(v) + " m/s. A separate light detector exists, but right now " + (pct < 5 ? "it does not detect the red light at all" : "it is only " + pct + "% sure the light is red") + ", and it isn't connected to the driving decision anyway.",
          curious: "Because the X-CPS planner has no traffic-light input: it reads 20 frames of ego history plus up to 19 agents' histories and 0.5 s forecasts, nothing from the detector (configs/system/av_stack.yaml). With no vehicle ahead in our lane (" + agTxt + "), it plans " + r1(v) + " m/s. The detector's red score is " + p.toFixed(2) + " now (threshold 0.5; it first passes 0.5 at 9.0 s of this scene, score " + p90.toFixed(2) + "), while the commanded light has been red since 3.0 s.",
          anxious: "Honest answer: this research car's planner doesn't react to traffic lights, so it is holding " + r1(v) + " m/s; there is no vehicle ahead of us in this lane. In a production car this would be a fault.",
          calm: "The planner doesn't take the traffic light as an input, so with no traffic slowing ahead it keeps " + r1(v) + " m/s. The light detector's red score is " + p.toFixed(2) + ", and the detector isn't wired to the planner.",
          chips: [chip("light (simulator command)", "red since 3.0 s of scene", tOf(F.seg.i, 30)), chip("detector red score", p.toFixed(2) + " (needs > 0.5)", F.T), chip("detector first > 0.5", "9.0 s of scene (" + p90.toFixed(2) + ")", tOf(F.seg.i, 90)), chip("ego speed", r1(v) + " m/s", F.T), chip("planner inputs", "ego + agents only (av_stack.yaml)", F.T)],
          update(N) { return N.seg.i !== F.seg.i ? "We are past that light now; " + (N.ctx.events.length ? "new: " + N.ctx.events.map((e) => e.title.toLowerCase()).join("; ") + "." : "cruising at " + r1(N.ego.v) + " m/s.") : "Still red; detector score now " + N.light.p.toFixed(2) + ", speed " + r1(N.ego.v) + " m/s."; },
        };
      },
    },
    {
      id: "t5", seg: 3, from: 41.2, to: 47.5, at: 42.0, cat: "C", sub: "WHY_ACTION", latency: L.C,
      text: "Why are we braking so hard??", keys: [/brak|slow(ing)? down so|stop(ping)?/i],
      resolve(F, T) {
        const ev = events.find((e) => e.kind === "cutin" && e.seg === F.seg.i);
        const ag = F.seg.scene.agents.find((a) => a.id === (ev ? ev.agent : 21));
        const r = relOf(F.seg, F.f, ag);
        remember(r, "the car that cut in", T, "t5");
        memory.lastAction = { desc: "hard braking", T, turn: "t5", seg: F.seg.i, f: F.f };
        return { target: r, trace: ["'braking' → ego action now: decel " + F.ego.accel.toFixed(1) + " m/s²", "cause candidate: active event '" + (ev ? ev.title : "cut-in") + "' → agent " + ag.id, "register last ego action: hard braking at " + fmtT(T)] };
      },
      answer(F, st, R) {
        const t = R.target, dec = Math.abs(Math.min(F.ego.accel, 0));
        const open = t ? (t.v - F.ego.v).toFixed(1) : "0";
        return {
          provisional: "A car cut in ahead; we're slowing to keep a safe gap.",
          anxious: "A car just cut in " + t.fwd.toFixed(0) + " m ahead, so we're braking to keep a safe gap, and the gap is already growing.",
          calm: "A car from the left lane cut in " + t.fwd.toFixed(0) + " m ahead and braked, so we're slowing at " + dec.toFixed(1) + " m/s² to rebuild the gap.",
          curious: "Agent " + t.id + " merged from the left lane into ours " + t.fwd.toFixed(1) + " m ahead and is decelerating at 3.5 m/s²; the plan responds with " + dec.toFixed(1) + " m/s² braking (speed " + r1(F.ego.v) + " m/s), and the gap is opening at " + open + " m/s.",
          confused: "A car squeezed in front of us, like someone stepping into line right ahead of you, so we're slowing down to give it room.",
          chips: [agentChip(t, F.T, "car that cut in (agent " + t.id + ", synthetic)"), chip("ego deceleration", dec.toFixed(1) + " m/s²", F.T), chip("ego speed", r1(F.ego.v) + " m/s", F.T), chip("cut-in started", fmtT(events.find((e) => e.kind === "cutin").T0), events.find((e) => e.kind === "cutin").T0)],
          update(N) { return "Braking ended; we're back to " + r1(N.ego.v) + " m/s" + (N.lead ? " with the car ahead " + N.lead.fwd.toFixed(0) + " m away" : "") + "."; },
        };
      },
    },
    {
      id: "t6", seg: 4, from: 49.7, to: 61.5, at: 51.0, cat: "C", sub: "WHY_ACTION (follow-up)", latency: L.C,
      text: "Why did it do that again? What exactly made it brake, which inputs?", keys: [/again|which inputs|exactly/i],
      resolve(F, T) {
        const la = memory.lastAction; const trace = [];
        trace.push("'it' → the ego car (subject of the previous answers)");
        trace.push("'do that' + 'again' → last explained ego action: " + (la ? la.desc + " at " + fmtT(la.T) + " (turn " + la.turn + ")" : "none in memory"));
        trace.push("question time re-anchored to " + (la ? fmtT(la.T) : "now") + "; answer explains that moment, not the current one");
        return { anchor: la, trace };
      },
      answer(F, st, R) {
        const la = R.anchor;
        if (!la || la.turn !== "t5") {
          const msg = la ? "Last thing I explained: we " + la.desc + " at " + fmtT(la.T) + ". Ask about it again after it happens to get the full replay." : "I haven't explained an action yet in this conversation, so I'm not sure what 'that' refers to.";
          return { provisional: msg, calm: msg, curious: msg, anxious: msg, confused: msg, chips: [], update: () => "" };
        }
        const seg = segs[la.seg]; const brk = events.find((e) => e.kind === "braking");
        const fB = brk.f0; const ag = seg.scene.agents.find((a) => a.id === 21);
        const rB = relOf(seg, fB, ag); const eB = ego(seg, fB);
        let minGap = 1e9, minV = 1e9; for (let f = brk.f0; f <= 80; f++) { const r = relOf(seg, f, ag); minGap = Math.min(minGap, r.fwd); minV = Math.min(minV, ego(seg, f).v); }
        const plan = seg.scene.plan[fB]; const pEnd = plan[4]; const vPlan = Math.hypot(pEnd[0] - plan[3][0], pEnd[1] - plan[3][1]) / DT;
        return {
          provisional: "That was the hard braking at " + fmtT(brk.T0) + ": a car cut in front of us. Details coming.",
          curious: "You're asking about the hard braking at " + fmtT(brk.T0) + ". At that moment agent 21 had just merged from the left lane into ours " + rB.fwd.toFixed(1) + " m ahead and was decelerating at 3.5 m/s² " + (rB.closing > 0 ? "(closing on us at " + rB.closing.toFixed(1) + " m/s)" : "(still " + Math.abs(rB.closing).toFixed(1) + " m/s faster than us, but slowing fast)") + ". In X-CPS terms, the inputs that would dominate the planner's attribution are agent 21's most recent observed positions and velocities (an 'agent_historical_passthrough' chain) and its 0.5 s forecast (an 'agent_predicted_with_xai' chain). The plan dropped speed from " + r1(eB.v) + " to " + r1(vPlan) + " m/s within 0.5 s; we braked at up to 3.8 m/s², bottomed at " + r1(minV) + " m/s, and the gap never went below " + minGap.toFixed(1) + " m. This segment is synthetic, so those attributions are scripted for the mock, not computed by X-CPS.",
          calm: "That was the hard braking at " + fmtT(brk.T0) + ": a car merged into our lane " + rB.fwd.toFixed(0) + " m ahead and braked, so the planner slowed us from " + r1(eB.v) + " to " + r1(minV) + " m/s to keep a gap of at least " + minGap.toFixed(0) + " m. Its position and speed were what the planner reacted to.",
          anxious: "We braked at " + fmtT(brk.T0) + " because a car cut in front of us; it was handled with room to spare, and the gap never got below " + minGap.toFixed(0) + " m.",
          confused: "Simple version: at " + fmtT(brk.T0) + " a car pulled into our lane in front of us and slowed down, so our car slowed down too to keep a safe space, just as you'd ease off if someone merged in front of you.",
          chips: [chip("braking onset", fmtT(brk.T0), brk.T0), agentChip(rB, brk.T0, "car that cut in (agent 21, synthetic)"), chip("min gap during braking", minGap.toFixed(1) + " m", brk.T0 + 0.5), chip("min ego speed", r1(minV) + " m/s", brk.T1), chip("plan @ onset", r1(eB.v) + " → " + r1(vPlan) + " m/s in 0.5 s", brk.T0)],
          update(N) { return "Now cruising at " + r1(N.ego.v) + " m/s."; },
        };
      },
    },
    ];
  },

  // Answer for a question that matches no script. Real: the backend's answer.
  unscripted(F, h) {
    const msg = "This question isn't scripted in the mock. In the planned system it goes to X-CPS as a free-text question (classified, grounded, answered by GPT-4o).";
    const now = "Right now: " + h.r1(F.ego.v) + " m/s, " + F.ctx.level + (F.lead ? ", car ahead " + F.lead.fwd.toFixed(0) + " m." : ".");
    return { provisional: now, calm: msg, curious: msg, anxious: msg, confused: msg, chips: [h.chip("ego speed", h.r1(F.ego.v) + " m/s", F.T)], update: () => "" };
  },

  // Messages offered without being asked, per event kind. Real: a proactive generator over events.
  proactive: {
    text(e, F, h) {
      const a = e.agent != null ? F.agents.find((x) => x.id === e.agent) : null;
      if (e.kind === "crossing") return "A car is crossing " + a.fwd.toFixed(0) + " m ahead. It will clear our lane long before we get there, so we're keeping " + h.r1(F.ego.v) + " m/s.";
      if (e.kind === "red" && F.seg.id === "red_light") return "The light ahead just turned red. Heads-up: this research car's planner does not use traffic lights, so it is holding " + h.r1(F.ego.v) + " m/s.";
      if (e.kind === "red") return "Light ahead commanded red; the detector does not see it (score " + F.light.p.toFixed(2) + ").";
      if (e.kind === "cutin") return "A car is cutting in " + a.fwd.toFixed(0) + " m ahead from the left lane. We'll slow down to keep a safe gap.";
      return e.title;
    },
    chips(e, F, h) {
      const a = e.agent != null ? F.agents.find((x) => x.id === e.agent) : null;
      const c = [h.chip("ego speed", h.r1(F.ego.v) + " m/s", F.T)];
      if (a) c.unshift(h.agentChip(a, F.T, "agent " + a.id));
      if (e.kind === "red") c.push(h.chip("detector red score", F.light.p.toFixed(2), F.T));
      return c;
    },
  },

  // What memory resolved each scripted question to (xtalk's agent_source / frame_source).
  // Real: the backend reply's `resolution` (conversation_memory resolve.py).
  resolution(t) {
    const SRC = { t1: ["none", "clock"], t2: ["described", "clock"], t3: ["memory_pronoun", "memory"], t4: ["none", "clock"], t5: ["described", "clock"], t6: ["none", "memory"] };
    const src = SRC[t.scriptId] || ["none", "clock"], R = t.resolution || {};
    let agent_id = R.target ? R.target.id : null, aboutT = t.T;
    if (t.scriptId === "t3" && R.recent) { agent_id = R.recent.id; aboutT = R.recent.firstT; }
    if (t.scriptId === "t6" && R.anchor) { aboutT = R.anchor.T; agent_id = R.anchor.turn === "t5" ? 21 : null; }
    return { agent_id, aboutT, agent_source: src[0], frame_source: src[1] };
  },

  // X-CPS attribution for why / why-not questions, with invented importance values.
  // Real: the backend reply's `evidence` (X-CPS KernelSHAP + rule checks).
  attribution(t, F, tgt) {
    if (t.cat !== "C" && t.cat !== "D") return {};
    return {
      attribution: { method: "KernelSHAP over the planner's 2,000 inputs", nsamples: 150 },
      top_features: tgt ? [
        { feature: "agent " + tgt.id + " position, last observed step", importance: 1.84, chain: "agent_historical_passthrough", rule_check: "consistent" },
        { feature: "ego heading, 2 steps back", importance: 1.12, chain: "ego_historical_passthrough", rule_check: "consistent" },
        { feature: "agent " + tgt.id + " forecast at +0.5 s", importance: 0.71, chain: "agent_predicted_with_xai", rule_check: "consistent" },
      ] : [
        { feature: "ego speed, last observed step", importance: 2.1, chain: "ego_historical_passthrough", rule_check: "consistent" },
        { feature: "ego heading, 2 steps back", importance: 1.3, chain: "ego_historical_passthrough", rule_check: "consistent" },
        { feature: "nearest agent position", importance: 0.42, chain: "agent_historical_passthrough", rule_check: "weak" },
      ],
    };
  },

  // Call count and cost in the Session.ask-shaped reply. Real: the reply's llm_calls / cost_usd.
  replyMeta(t) { return { llm_calls: t.scriptId === "t3" ? 0 : 3, cost_usd: t.scriptId === "t3" ? 0 : 0.003 }; },

  notes: {
    evidence: "Illustrative. Shape follows X-CPS evidence after integration.answer.clean_evidence; importance values are placeholders, not computed.",
  },
};
