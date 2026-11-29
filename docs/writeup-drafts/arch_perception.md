# Camera perception

`RGB frames + joint angles -> domain vote + keypoint net -> camera fit + 3D parts -> planner` (`policy/perception/estimator.py:estimate`; `policy/scripted_policy.py:_plan_scene`)

**Keypoint network.** A configurable backbone (ConvNeXt-Tiny in the v6 weights) and feature pyramid process 640x360 RGB frames padded to 640x384. The 160x96 outputs are heatmaps for part-class centers, bolt heads and tips, and fixture landmarks, plus regressions for subpixel offsets, height, bolt endpoint offsets, orientation and part state. (`policy/perception/model.py:KeypointNet.forward`; `policy/perception/estimator.py:load,_infer,_decode`)

**Localisation.** In simulation, the wrist camera pose comes from joint kinematics. Robust least squares fits fixture XY and yaw and corrects the side-camera poses using fixture keypoint reprojection. Detections are matched across views; weighted least squares combines viewing rays and predicted heights. Bolt endpoints give the axis. Close wrist views refine parts and the fixture, rejecting estimates far from the prior. (`policy/perception/estimator.py:cameras,_fit_fixture,_associate,_fuse_point,_part_from_cluster,refine_part,refine_fixture`)

**Real mode.** MobileNetV3-Small takes 224x128 RGB and returns a probability of real per view. By default, the classifier runs once per episode and requires two nonblank views with P(sim) > 0.95 to select simulation; the wrist only votes near HOME. Real mode fixes the fixture at its nominal pose, calibrates the side cameras against it, and uses only those views for parts. Wrist refinement is disabled. (`perception/modal_domain.py:train`; `policy/perception/estimator.py:real_probs,_detect_real,estimate,_estimate_real,refine_part,refine_fixture`)

**Weights.** The Hugging Face bundle `Stanleyhoo1/rc-scripted` is read locally from `RC_WEIGHTS_DIR` (default `/weights`). The loader reads `perception/config.json` and `model.pt`, plus optional `domain.json` and `domain.pt`; planner assets live under `planner/`. (`policy/scripted_policy.py:weights_dir,RCScriptedPolicy.load`; `policy/perception/estimator.py:SceneEstimator.load`)
