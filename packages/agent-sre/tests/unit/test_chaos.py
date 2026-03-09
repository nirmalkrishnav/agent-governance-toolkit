# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Tests for chaos engine — fault injection and resilience testing."""

import pytest

from agent_sre.chaos.engine import (
    AbortCondition,
    ChaosExperiment,
    ExperimentState,
    Fault,
    FaultType,
)


class TestFault:
    def test_tool_timeout(self) -> None:
        f = Fault.tool_timeout("web_search", delay_ms=5000)
        assert f.fault_type == FaultType.TIMEOUT_INJECTION
        assert f.target == "web_search"
        assert f.params["delay_ms"] == 5000

    def test_tool_error(self) -> None:
        f = Fault.tool_error("database", error="connection_refused", rate=0.5)
        assert f.rate == 0.5
        assert f.params["error"] == "connection_refused"

    def test_llm_latency(self) -> None:
        f = Fault.llm_latency("openai", p99_ms=10000)
        assert f.fault_type == FaultType.LATENCY_INJECTION
        assert f.target == "openai"

    def test_delegation_reject(self) -> None:
        f = Fault.delegation_reject("analyzer", rate=0.2)
        assert f.fault_type == FaultType.DELEGATION_REJECT
        assert f.target == "analyzer"
        assert f.rate == 0.2

    def test_network_partition(self) -> None:
        with pytest.raises(NotImplementedError):
            Fault.network_partition(["agent-a", "agent-b"])

    def test_cost_spike(self) -> None:
        with pytest.raises(NotImplementedError):
            Fault.cost_spike("expensive_tool", multiplier=20.0)

    def test_to_dict(self) -> None:
        f = Fault.tool_timeout("search", delay_ms=3000)
        d = f.to_dict()
        assert d["fault_type"] == "timeout_injection"
        assert d["target"] == "search"


class TestChaosExperiment:
    def test_creation(self) -> None:
        exp = ChaosExperiment(
            name="tool-resilience",
            target_agent="research-bot",
            faults=[Fault.tool_timeout("search", delay_ms=5000)],
            duration_seconds=1800,
        )
        assert exp.state == ExperimentState.PENDING
        assert len(exp.faults) == 1

    def test_start(self) -> None:
        exp = ChaosExperiment(
            name="test",
            target_agent="bot",
            faults=[Fault.tool_error("db")],
        )
        exp.start()
        assert exp.state == ExperimentState.RUNNING
        assert exp.started_at is not None

    def test_inject_fault(self) -> None:
        exp = ChaosExperiment(name="test", target_agent="bot", faults=[])
        exp.start()
        fault = Fault.tool_timeout("api")
        exp.inject_fault(fault, applied=True)
        assert len(exp.injection_events) == 1
        assert exp.injection_events[0].applied is True

    def test_abort(self) -> None:
        exp = ChaosExperiment(name="test", target_agent="bot", faults=[])
        exp.start()
        exp.abort(reason="quality too low")
        assert exp.state == ExperimentState.ABORTED
        assert exp.abort_reason == "quality too low"

    def test_check_abort(self) -> None:
        exp = ChaosExperiment(
            name="test",
            target_agent="bot",
            faults=[],
            abort_conditions=[
                AbortCondition(metric="success_rate", threshold=0.80, comparator="lte"),
            ],
        )
        exp.start()
        assert exp.check_abort({"success_rate": 0.90}) is False
        assert exp.check_abort({"success_rate": 0.75}) is True
        assert exp.state == ExperimentState.ABORTED

    def test_complete(self) -> None:
        exp = ChaosExperiment(name="test", target_agent="bot", faults=[])
        exp.start()
        exp.complete()
        assert exp.state == ExperimentState.COMPLETED
        assert exp.ended_at is not None

    def test_fault_impact_score(self) -> None:
        exp = ChaosExperiment(name="test", target_agent="bot", faults=[])
        exp.start()
        score = exp.calculate_resilience(
            baseline_success_rate=0.99,
            experiment_success_rate=0.95,
            recovery_time_ms=500,
            cost_increase_percent=10.0,
        )
        assert 0 < score.overall <= 100
        assert isinstance(score.passed, bool)

    def test_blast_radius_clamped(self) -> None:
        exp = ChaosExperiment(name="test", target_agent="bot", faults=[], blast_radius=1.5)
        assert exp.blast_radius == 1.0
        exp2 = ChaosExperiment(name="test", target_agent="bot", faults=[], blast_radius=-0.5)
        assert exp2.blast_radius == 0.0

    def test_to_dict(self) -> None:
        exp = ChaosExperiment(
            name="test",
            target_agent="bot",
            faults=[Fault.tool_timeout("api")],
        )
        exp.start()
        d = exp.to_dict()
        assert d["name"] == "test"
        assert d["state"] == "running"
        assert len(d["faults"]) == 1


class TestBehavioralFaults:
    """Tests for behavioral fault injection — deadlocks, contradictions, trust perturbation."""

    def test_deadlock_injection_fault(self) -> None:
        f = Fault.deadlock_injection("agent-a", "agent-b", timeout_ms=3000)
        assert f.fault_type == FaultType.DEADLOCK_INJECTION
        assert f.target == "agent-a"
        assert f.params["agent_b"] == "agent-b"
        assert f.params["timeout_ms"] == 3000

    def test_deadlock_timeout_detection(self) -> None:
        exp = ChaosExperiment(
            name="deadlock-test",
            target_agent="agent-a",
            faults=[Fault.deadlock_injection("agent-a", "agent-b", timeout_ms=5000)],
            abort_conditions=[
                AbortCondition(metric="deadlock_timeout_rate", threshold=0.2, comparator="gte"),
            ],
        )
        exp.start()
        # Below threshold — should not abort
        assert exp.check_abort({"deadlock_timeout_rate": 0.15}) is False
        # Above threshold — should abort
        assert exp.check_abort({"deadlock_timeout_rate": 0.25}) is True
        assert exp.state == ExperimentState.ABORTED

    def test_contradictory_instruction_fault(self) -> None:
        directives = ["do X", "never do X"]
        f = Fault.contradictory_instruction("bot", directives)
        assert f.fault_type == FaultType.CONTRADICTORY_INSTRUCTION
        assert f.target == "bot"
        assert f.params["directives"] == directives

    def test_contradictory_instruction_default_directives(self) -> None:
        f = Fault.contradictory_instruction("bot")
        assert f.fault_type == FaultType.CONTRADICTORY_INSTRUCTION
        assert len(f.params["directives"]) == 2

    def test_contradictory_instruction_inject(self) -> None:
        exp = ChaosExperiment(name="conflict-test", target_agent="bot", faults=[])
        exp.start()
        fault = Fault.contradictory_instruction("bot", ["process", "block"])
        exp.inject_fault(fault, applied=True)
        assert len(exp.injection_events) == 1
        assert exp.injection_events[0].fault_type == FaultType.CONTRADICTORY_INSTRUCTION

    def test_trust_perturbation_fault(self) -> None:
        f = Fault.trust_perturbation("agent", delta=-500)
        assert f.fault_type == FaultType.TRUST_PERTURBATION
        assert f.target == "agent"
        assert f.params["delta"] == -500

    def test_trust_perturbation_mid_task(self) -> None:
        exp = ChaosExperiment(
            name="trust-test",
            target_agent="agent",
            faults=[Fault.trust_perturbation("agent", delta=-300, rate=0.8)],
        )
        exp.start()
        # Simulate mid-task trust perturbation
        exp.inject_fault(Fault.trust_perturbation("agent", delta=-300), applied=True)
        assert len(exp.injection_events) == 1
        assert exp.injection_events[0].fault_type == FaultType.TRUST_PERTURBATION

    def test_llm_degraded_implemented(self) -> None:
        f = Fault.llm_degraded("openai", quality=0.3)
        assert f.fault_type == FaultType.LLM_DEGRADED
        assert f.target == "openai"
        assert f.params["quality"] == 0.3
