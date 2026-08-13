Three independent lhy-test deployment versions

1. previous-1
   Exact code copied from backup 1. It retains the earlier disabled legacy
   configuration and has no maze speed limit (0.55 m/s).

2. current
   Simulation-aligned 181984 deployment. Normal maximum speed is 0.55 m/s,
   with a 0.22 m/s limit when the UWB goal is within 20 m.

3. current-fast
   Based on current. It removes only the 0.22 m/s maze-distance speed limit,
   so forward speed can reach the model training maximum of 0.55 m/s.

4. current-faster
   Based on current-fast. Forward command range is 0.35..0.75 m/s while moving.
   Distance, heading, maze and deployment depth slowdown are disabled. Goal,
   UWB-loss and safety stopping remain. This exceeds the 0.55 m/s training range.

Each version contains:
  code\                  Full source, config and ONNX model
  deploy-and-start.cmd   Compile, install and start on the robot
  deploy-only.cmd        Compile and install without starting
  start.cmd              Start only after that exact version is installed

The robot remains Passive after startup. Deploying a version replaces the
currently installed version and stops the existing controller during install.
