"""Shared mission-mode handling so only one controller drives /cmd_vel at a time.

mission_manager publishes the current mode on /mission/mode (std_msgs/String,
reliable + transient-local, so nodes that start late still get the current mode):
    IDLE -> NAVIGATE (dstar_nav) -> SEEK (fire_seek) -> NAVIGATE -> SEEK -> RETURN (dstar_nav) -> DONE

A controller creates a MissionGate for the mode(s) in which it may drive and sends
its velocity commands through gate.publisher(...). While inactive, that publisher
drops everything, so the inactive controller never fights the active one (not even
with zero-velocity "stop" messages). When a controller loses control, one zero
Twist is sent so the robot does not keep coasting on its last command.

With enabled=False (standalone use, no mission_manager) the gate is always open.
"""
from geometry_msgs.msg import Twist
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from std_msgs.msg import String

MODE_TOPIC = '/mission/mode'
MODE_QOS = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE,
                      durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)

IDLE, NAVIGATE, SEEK, RETURN, DONE = 'IDLE', 'NAVIGATE', 'SEEK', 'RETURN', 'DONE'
MODES = (IDLE, NAVIGATE, SEEK, RETURN, DONE)


class GatedPublisher:
    """Wraps a publisher; publish() is a no-op while the gate is closed."""

    def __init__(self, gate, publisher):
        self._gate = gate
        self._pub = publisher

    def publish(self, msg):
        if self._gate.active:
            self._pub.publish(msg)

    def publish_always(self, msg):
        self._pub.publish(msg)

    def __getattr__(self, name):  # e.g. get_subscription_count()
        return getattr(self._pub, name)


class MissionGate:
    def __init__(self, node, active_modes, enabled=True, on_change=None):
        self.node = node
        self.active_modes = set(active_modes)
        self.enabled = enabled
        self.mode = None
        self.on_change = on_change
        self._cmd_pubs = []
        if enabled:
            node.create_subscription(String, MODE_TOPIC, self._mode_callback, MODE_QOS)
            node.get_logger().info('Mission-gated: drives only in mode(s) %s of %s'
                                   % ('/'.join(sorted(self.active_modes)), MODE_TOPIC))

    @property
    def active(self):
        return (not self.enabled) or self.mode in self.active_modes

    def publisher(self, msg_type, topic, qos):
        pub = GatedPublisher(self, self.node.create_publisher(msg_type, topic, qos))
        if msg_type is Twist:
            self._cmd_pubs.append(pub)
        return pub

    def _mode_callback(self, msg):
        old_active = self.active
        old_mode, self.mode = self.mode, msg.data
        if old_mode == self.mode:
            return
        self.node.get_logger().info('Mission mode %s -> %s (%s)'
                                    % (old_mode, self.mode, 'ACTIVE' if self.active else 'inactive'))
        if old_active and not self.active:
            for pub in self._cmd_pubs:  # hand over with the robot stopped
                pub.publish_always(Twist())
        if self.on_change is not None:
            self.on_change(old_mode, self.mode, old_active, self.active)
