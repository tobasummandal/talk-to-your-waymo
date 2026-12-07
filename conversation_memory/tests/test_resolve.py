"""Reference resolution: each rule of resolve.py on its own."""

from xcps.explain.query.key_info import KeyInfo, parse_key_info

from xtalk.memory import ConversationMemory, Turn, resolve


def memory_about(agent, frame, subcategory="AGENT_INFLUENCE", others=()):
    memory = ConversationMemory("scene")
    for i, other in enumerate(others):
        memory.record(Turn(i, "q", frame, frame, other, "C", subcategory, "a", "ok"), object())
    memory.record(Turn(len(others), "q", frame, frame, agent, "C", subcategory, "a", "ok"), object())
    return memory


def run(text, memory, clock=100, subcategory=None):
    return resolve(text, parse_key_info(text), subcategory, memory, clock, 124)


def test_explicit_id_and_time_win():
    r = run("How did agent 11 influence the ego at 7 seconds?", memory_about(2, 30))
    assert (r.agent_id, r.agent_source, r.frame, r.frame_source) == (11, "explicit", 70, "explicit")


def test_pronoun_takes_focus_agent_and_moment():
    r = run("What was it doing at that time?", memory_about(2, 30), subcategory="ACTION_AT_TIME")
    assert (r.agent_id, r.agent_source, r.frame, r.frame_source) == (2, "memory_pronoun", 30, "memory")


def test_a_fuzzy_reference_that_only_points_back_uses_memory():
    # GPT-6.1 Sol's key info for "What is its predicted position now?": fuzzy, reference "its"
    sol = KeyInfo(None, True, None, None, None, "its")
    r = resolve("What is its predicted position now?", sol, "AGENT_PREDICTED", memory_about(2, 70), 95, 124)
    assert (r.agent_id, r.agent_source, r.frame) == (2, "memory_pronoun", 95)
    other = KeyInfo(None, True, None, 80, None, "the other one")
    r = resolve("Did the other one affect the ego's decision at 8 seconds?", other, "AGENT_INFLUENCE",
                memory_about(11, 70, others=(2,)), 95, 124)
    assert (r.agent_id, r.agent_source) == (2, "memory_other")
    described = KeyInfo(None, True, "BEHIND", None, None, "vehicle behind")
    r = resolve("How did the vehicle behind influence it?", described, "AGENT_INFLUENCE",
                memory_about(2, 70), 95, 124)
    assert (r.agent_id, r.agent_source) == (None, "described")


def test_it_is_the_ego_for_why_questions():
    r = run("Why did it slow down?", memory_about(2, 30), subcategory="WHY_ACTION")
    assert r.agent_id is None and r.agent_source == "none"


def test_it_in_an_if_clause_is_the_road_user_even_when_the_ego_is_named():
    text = "If it was not observed from 8 seconds onwards, would the ego change its behavior?"
    r = run(text, memory_about(2, 30), subcategory="AGENT_NOT_OBSERVED")
    assert (r.agent_id, r.frame, r.frame_source) == (2, 80, "explicit")


def test_the_other_one():
    r = run("Did the other one affect the decision?", memory_about(10, 60, others=(2,)),
            subcategory="AGENT_INFLUENCE")
    assert (r.agent_id, r.agent_source) == (2, "memory_other")


def test_ellipsis_keeps_type_and_moment():
    r = run("And agent 11?", memory_about(2, 30, subcategory="ACTION_AT_TIME"))
    assert r.elliptical and (r.agent_id, r.frame, r.frame_source) == (11, 30, "memory")


def test_now_is_the_clock_and_ago_counts_back():
    memory = memory_about(2, 30)
    assert run("What is its predicted position now?", memory, clock=95,
               subcategory="AGENT_PREDICTED").frame == 95
    r = run("What was the light 2 seconds ago?", memory, clock=95)
    assert (r.frame, r.frame_source) == (75, "clock_relative")
    r = run("Why did we slow down Ten seconds ago?", memory, clock=110)
    assert (r.frame, r.frame_source) == (10, "clock_relative")


def test_a_new_question_without_references_is_about_the_present():
    r = run("What is the velocity of the ego car?", memory_about(2, 30), clock=95)
    assert (r.frame, r.frame_source) == (95, "clock")


def test_bare_that_points_back():
    r = run("How did agent 11 influence that?", memory_about(2, 84), clock=93)
    assert (r.agent_id, r.frame, r.frame_source) == (11, 84, "memory")


def test_described_road_user_is_left_to_xcps_grounding():
    info = KeyInfo(agent_is_fuzzy=True, intent_location="BEHIND")
    r = resolve("How did the vehicle behind influence that decision?", info, "AGENT_INFLUENCE",
                memory_about(None, 70), 85, 124)
    assert (r.agent_id, r.agent_source, r.frame) == (None, "described", 70)


def test_frame_is_clamped_to_the_scene():
    r = run("What happened 30 seconds ago?", memory_about(2, 30), clock=10)
    assert r.frame == 0


def test_the_car_with_nothing_after_it_is_our_car():
    # gpt-4o's key info for "Why is the car slowing down?" on the nuPlan drives
    gpt4o = KeyInfo(None, True, None, None, None, "the car")
    r = resolve("Why is the car slowing down?", gpt4o, "WHY_ACTION", memory_about(None, 70), 185, 1200)
    assert (r.agent_id, r.agent_source) == (None, "ego")
    behind = KeyInfo(None, True, "BEHIND", None, None, "the car behind")
    r = resolve("How did the car behind influence us?", behind, "AGENT_INFLUENCE",
                memory_about(None, 70), 185, 1200)
    assert r.agent_source == "described"


def test_a_numbered_road_user_the_reading_missed_is_still_explicit():
    # a user-study question: gpt-4o's key info had no id for "A114" (it had one for "A40")
    missed = KeyInfo(None, False, None, None, None, None)
    for text, agent in (("do you think A114 is under the influence?", 114),
                        ("is A40 going to hit me?", 40), ("what is agent 7 doing", 7),
                        ("Did car #12 cut us off?", 12)):
        r = resolve(text, missed, "ACTION_AT_TIME", ConversationMemory("scene"), 95, 124)
        assert (r.agent_id, r.agent_source) == (agent, "explicit"), text


def test_numbers_that_are_not_road_users_stay_unresolved():
    missed = KeyInfo(None, False, None, None, None, None)
    for text in ("what did the car do at 6 seconds", "is a 5 second gap safe", "was the car 8 m away",
                 "why did we stop at A street"):
        r = resolve(text, missed, "ACTION_AT_TIME", ConversationMemory("scene"), 95, 124)
        assert r.agent_source != "explicit", text
