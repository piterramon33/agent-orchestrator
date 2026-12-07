from conftest import plan, reflect

from orchestrator.llm import ScriptedLLM


def test_plan_act_reflect_loop(llm, make_orchestrator, store, memory):
    llm.push(
        plan("compute the total", "report it"),
        ScriptedLLM.tool_call("calculator", {"expression": "19 * 3"}, "tu_1"),
        reflect("continue", complete=True, note="calculator handles integer math"),
        ScriptedLLM.say("The total is 57."),
        reflect("finish", answer="57"),
    )
    orch = make_orchestrator()
    run = store.create_run("What is 19 * 3?")
    outcome = orch.start(run.id)

    assert outcome.status == "completed"
    assert outcome.final_answer == "57"
    assert store.get_run(run.id).status == "completed"

    nodes = [s.node for s in store.list_steps(run.id)]
    assert nodes == ["plan", "act", "execute", "reflect", "act", "reflect"]
    assert all(s.checkpoint_id for s in store.list_steps(run.id))
    assert memory.recent_notes("default") == ["calculator handles integer math"]

    # act conversation: tool_result went back with the right id, and step 2 was announced
    act_call_2 = [c for c in llm.calls if c["tools"]][1]
    msgs = act_call_2["messages"]
    assert msgs[2]["content"][0] == {"type": "tool_result", "tool_use_id": "tu_1", "content": "57"}
    assert "step 2" in msgs[3]["content"]


def test_invalid_tool_input_goes_back_as_error(llm, make_orchestrator, store):
    llm.push(
        plan("calc"),
        ScriptedLLM.tool_call("calculator", {"expr": "1+1"}, "tu_1"),
        reflect("continue", complete=False),
        ScriptedLLM.tool_call("calculator", {"expression": "1+1"}, "tu_2"),
        reflect("finish", answer="2"),
    )
    orch = make_orchestrator()
    run = store.create_run("1+1")
    assert orch.start(run.id).status == "completed"
    execute_steps = [s for s in store.list_steps(run.id) if s.node == "execute"]
    first = execute_steps[0].output["observations"][0]
    assert first["ok"] is False and "Invalid input" in first["content"]
    assert execute_steps[1].output["observations"][0]["content"] == "2"


def test_replan(llm, make_orchestrator, store):
    llm.push(
        plan("read missing.txt"),
        ScriptedLLM.tool_call("read_file", {"path": "missing.txt"}, "tu_1"),
        reflect("replan", complete=False),
        plan("write the file instead"),
        ScriptedLLM.tool_call("write_file", {"path": "missing.txt", "content": "x"}, "tu_2"),
        reflect("finish", answer="created"),
    )
    orch = make_orchestrator()
    run = store.create_run("make sure missing.txt exists")
    assert orch.start(run.id).status == "completed"
    nodes = [s.node for s in store.list_steps(run.id)]
    assert nodes.count("plan") == 2
    replan_call = [c for c in llm.calls if c["schema"] == "Plan"][1]
    assert "Why we are replanning" in replan_call["messages"][0]["content"]


def test_max_iterations_stops_the_loop(llm, make_orchestrator, store):
    llm.push(plan("loop forever"))
    for i in range(3):
        llm.push(ScriptedLLM.say(f"try {i}"), reflect("continue", complete=False))
    orch = make_orchestrator(max_iterations=3)
    run = store.create_run("never ends")
    outcome = orch.start(run.id)
    assert outcome.status == "max_iterations"


def test_node_failure_is_logged_and_retryable(llm, make_orchestrator, store):
    llm.push(plan("do it"))  # act will find no scripted response -> LLMError
    orch = make_orchestrator()
    run = store.create_run("fail then recover")
    outcome = orch.start(run.id)
    assert outcome.status == "failed"
    failed = store.list_steps(run.id)[-1]
    assert failed.node == "act" and failed.status == "error"
    assert "ScriptedLLM ran out of responses" in failed.error

    # Fix the cause, then replay from the latest checkpoint: only `act` onwards re-runs.
    llm.push(ScriptedLLM.say("done"), reflect("finish", answer="ok"))
    assert orch.replay(run.id).status == "completed"
    nodes = [s.node for s in store.list_steps(run.id)]
    assert nodes == ["plan", "act", "replay", "act", "reflect"]
    assert [c["schema"] for c in llm.calls].count("Plan") == 1  # plan was not redone


def test_replay_from_step_forks(llm, make_orchestrator, store):
    llm.push(
        plan("calc"),
        ScriptedLLM.tool_call("calculator", {"expression": "2+2"}, "tu_1"),
        reflect("finish", answer="4"),
    )
    orch = make_orchestrator()
    run = store.create_run("2+2")
    orch.start(run.id)
    execute_seq = next(s.seq for s in store.list_steps(run.id) if s.node == "execute")

    llm.push(reflect("finish", answer="four"))  # replay re-runs only reflect
    outcome = orch.replay(run.id, from_step=execute_seq)
    assert outcome.final_answer == "four"
    assert len(orch.history(run.id)) > 0
