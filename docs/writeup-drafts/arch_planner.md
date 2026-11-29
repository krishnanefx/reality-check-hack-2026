# How the policy plans and acts

`images + proprioception + instruction -> scene -> goals -> expert moves -> safety filter -> /act response`

**Goals.** At a new episode, the policy estimates the scene from camera images and proprioception. The rule-based parser matches instruction phrases to visible parts by type, size or relative position and produces ordered placement goals, including destinations and requested poses. (`policy/scripted_policy.py:RCScriptedPolicy._start`, `RCScriptedPolicy._plan_scene`; `policy/planner/instructions.py:parse`, `_select`)

**Motion.** The scripted expert picks, carries and places parts. It can topple a part first to make it graspable or press a bolt head after placement to seat it. Inverse kinematics turns tool poses into joint targets; the motion streamer uses joint-step and flange-speed limits to pace the path. (`datagen/expert.py:Expert._script`, `Expert._pick`, `Expert._tray_carry`, `Expert._place`, `Expert._press_head`, `IK.solve`, `Expert._stream`)

**Actions and recovery.** Before emitting a move, the policy filters the delta against the commanded joint target. The filter clamps joint steps, bounds shoulder pan and elbow motion, and scales steps for flange speed and workspace clearance. The `/act` action is one `joint_delta` (six joint changes plus a gripper command) or an `action_chunk` containing those moves. On a retry, the expert opens the gripper and returns home; the policy takes a fresh look and replans unmet goals. (`policy/safety.py:SafetyLimits.safe_step`; `policy/scripted_policy.py:RCScriptedPolicy.act`; `datagen/expert.py:Expert._recover`)

**Simulation only.** The policy records the task ID and enables the simulation flag only when perception classifies the scene as non-real. Speed-up gates check task scope, that flag, and enabled options, so these shortcuts do not run on the real-arm path. (`policy/scripted_policy.py:RCScriptedPolicy._start`, `RCScriptedPolicy._plan_scene`; `datagen/expert.py:_hidden_sim_here`, `_speedups_here`, `_public_sim_here`, `_fix_sim`)
