# Speaker script: Anticipating Pain Before Contact (CESN-Vision and CESN-MM)

About 35–40 minutes at roughly 50 seconds per slide. Numbers match deck version d6247b5+ (43 slides).

---

## Opening and background

**1. Title.**
Today I will show how a robot can anticipate a painful contact from the first part of its own motion, using contextual echo state networks. There are two studies: CESN-Vision, with one knife and a camera, and CESN-MM, with three objects, camera plus joints, and approach speed.

**2. A CESN is an echo state network driven by a context.**
An echo state network is a recurrent network whose recurrent and input weights are random and never trained; only a linear readout is learned, with a single ridge regression. "Contextual" means a context vector enters the reservoir at every step. The prediction is fed back: if there is an observation we feed the observation, otherwise the network's own prediction. That feedback is what turns a predictor into a generator.

**3. The context decides which behaviour the same network produces.**
The context has three parts. The hypothesis, SAFE or PAIN in Vision, object and speed in MM, is the only part we infer. The scene latent and the object position are measured from the first image. Because the context is a constant input, one trained network contains one behaviour per context. Here the same scene and the same 23 observed steps: only the hypothesis changes, and the network generates two different grasps.

**4. Forward.**
Running forward means fixing a context and letting the network produce the interaction. Training feeds the true observation every step. At inference the camera arrives every five control steps and the network fills the gaps with its own predictions. In a forecast it observes a prefix and then generates the rest.

**5. Inverse.**
Inference runs the model backwards. Every hypothesis runs in parallel with its own reservoir state, all driven by the same observations. The hypothesis whose predictions match best explains the motion. Pain is not learned: it follows from a declared rule, so changing the rule needs no retraining. The robot stops after K consecutive confident pain decisions. Vision has 2 hypotheses; MM has 6, three objects times two speeds.

**6. Timing.**
Every hypothesis starts from a zero state at the first frame and advances one step per control step. Between camera frames it feeds back its own prediction, so its clock never drifts from the camera. A new frame costs one reservoir update per hypothesis, 4.6 ms in CESN-Vision. We do not warm the reservoir up: in MM a warm-up was tried and reduced early accuracy from 75 to 59 percent.

## Part A · CESN-Vision

**7. Divider.** One cleaver, camera only, SAFE versus PAIN grasp.

**8. Task.**
A Franka Panda grasps a cleaver either by the handle or across the blade. Nine knife positions times nine robot starts give 81 pairs, 162 trajectories of 222 frames. The test uses two grid positions never seen in training and four off-grid positions. Nothing was tuned on either test set.

**9. Architecture.**
A static encoder turns the first image into a scene latent that goes into the context, together with SAFE/PAIN and the goal position: 132 numbers. A dynamic encoder turns each later frame, as a difference from the first, into the latent the CESN predicts and receives as feedback. The decoder is only used to train the autoencoder.

**10. The autoencoder.**
The reconstruction is the first image plus a motion mask times a candidate change. The mask finds where the arm moved; outside it the background is copied as is. So the dynamic latent only has to describe the arm.

**11. Decoded predictions.**
To check that the CESN really works, we decode its latents. With the camera every five steps the prediction follows the real arm. In free run after 23 steps, under the true hypothesis it draws the grasp that actually happens; under the wrong one it draws the other grasp. Latent errors: 0.24 versus 1.31 for PAIN.

**12. Counterfactual.**
Starting from a SAFE scene at an unseen position, we run the CESN under PAIN. It generates the grasp across the blade it never saw for that scene, with error 0.24, slightly better than copying the most similar training grasp, 0.26, and much better than the mean. It does not even need to observe the motion: scene and context are enough. The generated action lands at the new position in 100% of grid cases.

**13. Inference.**
On the held-out positions the CESN identifies the outcome after 15 steps with the camera every step and 23 with a frame every five steps; across five reservoir seeds, 14 on average. Reusing the reservoir state makes each decision cost 4.6 ms.

**14. Closed loop.**
In ManiSkill every hazardous grasp was stopped with no false stop, on grid and off-grid, for all five seeds. The reference frame already differs by a few pixels within a pair, but the CESN ignores that cue: with a shared reference or camera noise it decides at the same step, once motion is seen. And it generates the rest of the interaction better than copying the most similar training scene.

**15. By position.**
Holding out each of 13 positions: detection holds everywhere. Generation beats retrieval at every position inside the hull of the training positions and degrades outside it. It interpolates; it does not extrapolate.

**16. What CESN-Vision left open.**
One object per scene, a binary label, early divergence, and test positions on the training grid. CESN-MM was designed to remove each of these.

## Part B · CESN-MM

**17. Divider.** Three objects, camera and joints, approach speed, one shared latent.

**18. Task.**
Three objects are always on the table. The cleaver always hurts, the brick only when touched fast, the cube never. The rule is backed by contact physics: fast touches hit two to three times harder. 216 training episodes; the test moves one object to a position never seen.

**19. Dataset.**
Same layout, same start, a fast reach to each object. The reach profile is the same, so the target can only be inferred from where the arm is heading, and for the brick the speed decides.

**20. Architecture.**
Camera frames and joint readings are encoded into one 128-dimensional shared latent. The CESN receives the context, object, speed, position and scene, and that shared latent as feedback. Its prediction is decoded into an image and into joint angles.

**21. The model.**
When both sensors are present their encodings are averaged; when one is missing, the other is used alone, and between frames the CESN feeds back its own prediction. One mechanism covers everything. The autoencoder is trained with random blending, as in DMBN, plus a term that makes both encodings of the same instant coincide.

**22. Accuracy.**
Target and speed are known by step 20 and certain by step 45 in all three modes, including targets moved to unseen positions. With the camera alone, the starting-point model stayed at 85%; this one reaches 100%. Beyond the answer, the CESN generates camera and joints under every hypothesis.

**23. How many frames.**
For every episode, the first camera frame from which the answer is right and never changes. With both sensors, fast reaches are settled in 2–3 frames and every episode within 6–9 frames, about two seconds. With the camera alone every episode stabilises, where the starting point left 17 unstable. In CESN-Vision three to four frames suffice.

**24. Detector.**
Every painful reach is stopped from either sensor alone, with at most one false alarm in 54 safe episodes. The cost against the starting point: with joints the alarm comes one to three steps later, still at least 1.5 seconds before contact.

## Q1 · How the space became shared

**25. Divider.**
Q1 asks whether one ESN can hold a truly shared modality space, like CNMP and DMBN: each modality alone drives the state, seeing one improves predicting the other, in both directions.

**26. Starting point.**
Our first model had two input channels, trained by teacher forcing. Joints alone reproduce 99.9% of the state; the camera alone 0.4%. Sharing was one-sided.

**27. Starting point, generated motion.**
Decoded, the one-step prediction follows the real arm; under the wrong speed the generated arm arrives early or late, which is what the inversion exploits.

**28. Starting point, free run.**
But run freely, the joints drift up to 25 degrees after about 90 steps. That model cannot be followed by a robot.

**29. Modality dropout.**
First fix: refit the readout with one modality withheld. The camera's share of the state rises to 23%, vision alone stops every painful episode, and the free-run joint error drops from 15 to 2 degrees. Still, the camera does not improve the joint prediction beyond the context.

**30. Shared latent.**
Second fix: share the space before the reservoir. Without the alignment term the two encodings were as far apart as the whole latent; with it, 0.14. Vision alone stops 100% with at most 1.9% false alarms, and the joints generated from the camera have error 0.22–0.30 against 0.76 for the mean. Adding the per-step joint change brings the alarm from 15–16 to 8–10 steps.

**31. CNMP.**
Against a backprop CNMP with DMBN blending, under the same protocol, the starting-point CESN stopped 99% versus 45%, alarmed at step 7 versus 50, and trained in 3 seconds versus 28. The CNMP's strength is symmetric sharing, which the shared latent now also has.

**32. Answer to Q1.**
Yes: a single ESN can hold a two-way shared space, if the space is shared before the reservoir. To be transparent: we had fixed a rule that the shared latent would replace the starting point only with an alarm at or before step 8; it reached 8–10. We still adopt it as the single model, for two-way sharing, camera-only detection and replanning, at a cost of one to three steps.

**33. Observing another agent (CESN-Vision).**
The same actions seen on other agents: without adaptation it fails, even for a recoloured copy of itself, 84% false stops. Refitting only the readout restores detection. What it learned is its own body.

**34. Observing another robot.**
DMBN's mirror setting under three camera set-ups. Zero-shot never transfers. But with a camera that sees both robots symmetrically, refitting only the readout recognises the other robot at 98% with 1.9% false alarms, against 67% for an image-only autoencoder.

## Q2 · Towards a real robot

**35. Divider.**
Q2 asks whether the model can run on a real robot: seeds, sensor noise, sensor failures, and what to do after the alarm.

**36. Seeds.**
Five reservoir seeds, each re-selected without the test set: 100% stopped, 0% false alarms, in every mode.

**37. Joint noise.**
Noise on the joint angles before the encoder, with a model fitted on clean data. Up to 0.3 mrad nothing changes; the starting point had collapsed to 22% there. At 1 mrad it keeps 74%, at 3 it fails; vision alone is unaffected.

**38. Sensor failures.**
If a failed sensor is fed as if it worked, detection collapses. Switching it to the CESN's own prediction keeps 100% stopped with no false alarm under all four failures. The CESN uses its own prediction exactly as it does between camera frames. Frozen encoders need the controller's watchdog.

**39. Replanning.**
This is what the feedback is for. When the alarm fires, the safe alternative's reservoir state is already synchronised with the real motion. For the cleaver there is no safe touch, so the robot stops. For the brick, the slow hypothesis is run ahead and the arm follows its path from where it is, corrected by every new observation. From the camera alone, 89% of fast painful touches become safe slow touches; the teacher-forced starting point never reaches the brick.

**40. What remains.**
Everything so far is in simulation. Real-time timing on the robot computer, measured encoder noise, real images and a safe stop on hardware are the next step.

## Closing

**41. Summary.**
Every painful approach stopped in both studies, in MM from either sensor alone; at least 1.4 seconds of warning; and 89% of painful touches turned into safe ones, from the camera alone.

**42. Limitations.**
Simulation only; small test sets; the inversion enumerates a few hypotheses; with joints the shared latent alarms slightly later; observing another robot needs a refit and a favourable view; noise beyond 1 mrad; and a declared pain rule.

**43. Conclusions.**
Inverting a CESN over hypotheses stops painful approaches early at unseen positions; its value is generative: forecasting, counterfactuals, filling failed sensors and replanning. Next: earlier decisions for the shared latent, an embodiment-invariant encoder for observing others, and a hardware test. Thank you.
