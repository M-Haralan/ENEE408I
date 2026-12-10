### How to do it:

ssh pw: jet
enee408i pw: enee408i

1. ssh to the robot: enee408i@10.0.0.234 (at jaime's house) (do this in 2 windows)
2. on the robot: run ./ros_container.sh in home directory
3. in the other window do source `~/yolo-env/bin/activate`, then go to yolo folder and run `python3 fire_detector --stream 8081`
4. Now back in the container, source install/setup.bash and do `ros2 launch final jetson.launch.py`

On the PC



0. on EVERY terminal you use do export ROS_DOMAIN_ID=30
1. go into `~/turtlebot3_ws/src/final/scripts` Start the towers. (do this for each tower, and obv fill in the different params for each tower. change the tower ID) this is an example (pitch is like below horizontal, the logitech c270 maxes out at 30 degrees and try and set them to be about the same): `./start_tower.sh -p tower_id:=tower1 -p camera:=/dev/video2 -p tower_x:=2.286 -p tower_y:=.61 -p tower_z:=0.71 -p tower_yaw_deg:=180.0 -p tower_pitch_deg:=30.0 -p hfov_deg:=60.0`
2. then the `~/turtlebot3_ws` (in a different window), source install/setup.bash again, and then do `ros2 launch final jetson.launch.py`
3. and to skip the microphone part: `ros2 topic pub --once /alarm_heard std_msgs/msg/Bool "{data: true}"`

