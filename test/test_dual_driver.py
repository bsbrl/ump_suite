"""
The dual UMP driver with UMP 2 unplugged: UMP 1 must still come up.

The Sensapex SDK is replaced by a simulated stage, and all traffic stays on an
isolated, localhost-only ROS domain, so these tests can never reach a running rig.
"""

import os

import pytest

os.environ["ROS_DOMAIN_ID"] = "88"
os.environ["ROS_LOCALHOST_ONLY"] = "1"

import rclpy  # noqa: E402

from ump_suite import ump_driver_node  # noqa: E402

from injection_sim import SimStage, SimUMP  # noqa: E402


def _sdk(listed):
    """Return a simulated SDK whose device list is `listed`."""
    class ListedUMP(SimUMP):
        def list_devices(self):
            return list(listed)

        def get_device(self, device_id):
            if device_id not in listed:
                raise ValueError(
                    f"Invalid sensapex device ID {device_id}. Options are: {list(listed)!r}")
            return SimUMP.stage

    return ListedUMP


@pytest.fixture
def ros():
    SimUMP.stage = SimStage()
    rclpy.init()
    made = []
    yield made
    for node in made:
        node.destroy_node()
    rclpy.shutdown()


def test_without_ump2_ump1_runs_alone(ros, monkeypatch):
    monkeypatch.setattr(ump_driver_node, "UMP", _sdk([1]))
    nodes = ump_driver_node.dual_driver_nodes()
    ros.extend(nodes)
    assert [node.get_name() for node in nodes] == ["ump_driver_node"]
    assert nodes[0].get_parameter("topic_prefix").value == "ump"


def test_with_both_connected_both_run(ros, monkeypatch):
    monkeypatch.setattr(ump_driver_node, "UMP", _sdk([1, 2]))
    nodes = ump_driver_node.dual_driver_nodes()
    ros.extend(nodes)
    assert [node.get_name() for node in nodes] == ["ump_driver_node", "ump2_driver_node"]
    assert nodes[1].get_parameter("topic_prefix").value == "ump2"
    assert nodes[1].get_parameter("injection_enabled").value is False


def test_ump1_is_still_required(ros, monkeypatch):
    monkeypatch.setattr(ump_driver_node, "UMP", _sdk([2]))
    with pytest.raises(ValueError, match="Invalid sensapex device ID 1"):
        ump_driver_node.dual_driver_nodes()
