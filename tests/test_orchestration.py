"""Tests for orchestration: MessageHub pub/sub, OrchestrationHub routing."""

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("LLM_PROVIDER", "mock")

from src.orchestration.messaging import Message, MessageHub, MessageType


class TestMessageHub:
    def test_publish_and_drain(self):
        hub = MessageHub()
        msg = Message(
            type=MessageType.AGENT_REPORT,
            source_id="sim-1",
            target_id=None,
            payload={"findings": "test"},
        )
        hub.publish(msg)
        assert hub.get_pending_count() == 1
        drained = hub.drain_inbox()
        assert len(drained) == 1
        assert drained[0].source_id == "sim-1"
        assert hub.get_pending_count() == 0

    def test_drain_clears_inbox(self):
        hub = MessageHub()
        for i in range(3):
            hub.publish(
                Message(
                    type=MessageType.AGENT_REPORT,
                    source_id=f"sim-{i}",
                    target_id=None,
                    payload={},
                )
            )
        assert hub.get_pending_count() == 3
        hub.drain_inbox()
        assert hub.get_pending_count() == 0

    def test_subscribe_callback_called(self):
        hub = MessageHub()
        received = []
        hub.subscribe(lambda msg: received.append(msg))
        msg = Message(
            type=MessageType.CURE_FINDING,
            source_id="general",
            target_id=None,
            payload={"cure": "test"},
        )
        hub.publish(msg)
        assert len(received) == 1
        assert received[0].payload["cure"] == "test"

    def test_subscriber_exception_does_not_crash(self):
        hub = MessageHub()

        def bad_subscriber(msg):
            raise RuntimeError("boom")

        hub.subscribe(bad_subscriber)
        msg = Message(type=MessageType.AGENT_REPORT, source_id="x", target_id=None, payload={})
        hub.publish(msg)
        assert hub.get_pending_count() == 1

    def test_multiple_subscribers(self):
        hub = MessageHub()
        a, b = [], []
        hub.subscribe(lambda m: a.append(m))
        hub.subscribe(lambda m: b.append(m))
        hub.publish(Message(type=MessageType.AGENT_REPORT, source_id="s", target_id=None, payload={}))
        assert len(a) == 1
        assert len(b) == 1


class TestOrchestrationHub:
    def test_register_and_count(self):
        from src.orchestration.hub import OrchestrationHub

        general = MagicMock()
        orch = OrchestrationHub(general)

        agent = MagicMock()
        agent.agent_id = "sim-1"
        orch.register_simulation_agent(agent)

        assert orch.get_agent_count() == 1
        assert "sim-1" in orch.get_agent_ids()

    def test_unregister(self):
        from src.orchestration.hub import OrchestrationHub

        general = MagicMock()
        orch = OrchestrationHub(general)
        agent = MagicMock()
        agent.agent_id = "sim-2"
        orch.register_simulation_agent(agent)
        orch.unregister_simulation_agent("sim-2")
        assert orch.get_agent_count() == 0

    def test_routing_to_general(self):
        from src.orchestration.hub import OrchestrationHub

        general = MagicMock()
        orch = OrchestrationHub(general)
        orch.link_all_to_general()

        msg = Message(
            type=MessageType.AGENT_REPORT,
            source_id="sim-1",
            target_id=None,
            payload={"test": True},
        )
        orch.message_hub.publish(msg)
        general.receive_message.assert_called_once_with(msg)

    def test_duplicate_register_ignored(self):
        from src.orchestration.hub import OrchestrationHub

        general = MagicMock()
        orch = OrchestrationHub(general)
        agent = MagicMock()
        agent.agent_id = "sim-dup"
        orch.register_simulation_agent(agent)
        orch.register_simulation_agent(agent)
        assert orch.get_agent_count() == 1
