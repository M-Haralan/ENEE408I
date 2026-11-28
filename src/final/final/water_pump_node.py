#!/usr/bin/env python3
"""
Water pump control node (Jetson GPIO + low-side N-MOSFET).

Subscribes to /water (std_msgs/Bool):
  True  -> drive the pump pin HIGH for `on_duration` seconds (default 2.0), then LOW.
           A new True while the pump is running restarts the 2 s window.
  False -> drive the pin LOW immediately and cancel any running window.

The pin is forced LOW at startup and on shutdown.

Parameters:
  pin          board pin number on the 40-pin header (BOARD numbering)
  on_duration  seconds to run after a True (default 2.0)

Run:
  python3 water_pump_node.py --ros-args -p pin:=12
Test:
  ros2 topic pub --once /water std_msgs/msg/Bool "{data: true}"
  ros2 topic pub --once /water std_msgs/msg/Bool "{data: false}"
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool

import Jetson.GPIO as GPIO


class WaterPump(Node):
    def __init__(self):
        super().__init__("water_pump")
        self.pin = int(self.declare_parameter("pin", 12).value)
        self.duration = float(self.declare_parameter("on_duration", 2.0).value)

        GPIO.setwarnings(False)
        GPIO.setmode(GPIO.BOARD)
        GPIO.setup(self.pin, GPIO.OUT, initial=GPIO.LOW)

        self.off_timer = None
        self.create_subscription(Bool, "water", self.on_water, 10)
        self.get_logger().info(
            f"Pump on board pin {self.pin}, {self.duration:.1f}s per True on /water")

    def on_water(self, msg: Bool):
        if msg.data:
            self._cancel_timer()                      # restart the window if already running
            GPIO.output(self.pin, GPIO.HIGH)
            self.off_timer = self.create_timer(self.duration, self._timeout)
            self.get_logger().info(f"Pump ON for {self.duration:.1f}s")
        else:
            self._cancel_timer()
            GPIO.output(self.pin, GPIO.LOW)
            self.get_logger().info("Pump OFF (stopped by False)")

    def _timeout(self):
        # rclpy timers repeat, so make this one fire only once
        self._cancel_timer()
        GPIO.output(self.pin, GPIO.LOW)
        self.get_logger().info("Pump OFF (time up)")

    def _cancel_timer(self):
        if self.off_timer is not None:
            self.off_timer.cancel()
            self.destroy_timer(self.off_timer)
            self.off_timer = None

    def shutdown(self):
        self._cancel_timer()
        try:
            GPIO.output(self.pin, GPIO.LOW)
        finally:
            GPIO.cleanup(self.pin)


def main():
    rclpy.init()
    node = WaterPump()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
