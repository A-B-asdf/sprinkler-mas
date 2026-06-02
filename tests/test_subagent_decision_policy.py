def test_subagent_decision_policy_is_available_to_any_agent_and_is_algorithmic():
    from agent_prompts import SUBAGENT_DECISION_POLICY

    policy = SUBAGENT_DECISION_POLICY.lower()

    assert "any agent" in policy
    assert "not a separate role" in policy
    assert "if the current task is short" in policy
    assert "do not spawn" in policy
    assert "if the delegated work would consume many tool calls" in policy
    assert "spawn" in policy
    assert "first ask a reviewer subagent" in policy
    assert "ask the user only if" in policy

    forbidden_fragments = [
        "3 of 5",
        "three of five",
        "score",
        "rationale in the task",
        "return only the final result",
    ]
    for fragment in forbidden_fragments:
        assert fragment not in policy


def test_base_prompt_includes_subagent_decision_policy():
    from agent_prompts import BASE_SYSTEM_PROMPT, SUBAGENT_DECISION_POLICY

    assert SUBAGENT_DECISION_POLICY in BASE_SYSTEM_PROMPT


def test_role_prompt_is_layered_over_parent_prompt_not_orchestrator_specific():
    from subagents import build_subagent_system_prompt

    parent_prompt = "Base parent prompt"
    reviewer_prompt = build_subagent_system_prompt(parent_prompt, "reviewer")
    file_worker_prompt = build_subagent_system_prompt(parent_prompt, "file-worker")

    assert parent_prompt in reviewer_prompt
    assert "reviewer" in reviewer_prompt.lower()
    assert "file-worker" in file_worker_prompt.lower()
    assert "orchestrator" not in reviewer_prompt.lower()
    assert "orchestrator" not in file_worker_prompt.lower()
