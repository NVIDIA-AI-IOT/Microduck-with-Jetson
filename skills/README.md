# Skills

A skill is a set of written instructions that helps an agent choose tools and
respond to a request. Skills guide the existing model; the application's tools
and the robot's stock controller carry out the actions.

You can use the app without editing a skill. Start with the
[project README](../README.md) for setup, or use the table below to find the
instructions for a particular mode.

## Which skill do I need?

| I want to… | Skill | When it is used |
| --- | --- | --- |
| Control the robot directly from chat | [operate-supervised](operate-supervised/SKILL.md) | Current direct-control mode: movement, posture, head direction, sounds, status, and clarification |
| Use the browser to relay robot control and camera images | [operate](operate/SKILL.md) | Supported browser mode, including its visual tools |
| Diagnose connection, camera, or robot-status problems | [microduck-debug](microduck-debug/SKILL.md) | Developer troubleshooting only; not loaded into the robot chat agent |

## For developers: how skills reach Hermes

Edit the maintained sources in this directory. `prepare_profile()` copies the
runtime skills into the app's isolated Hermes plugin directory, preserving
operator configuration; copies under `data/` are generated files.

Both operating modes register their selected skill as `microduck:operate`:
direct control uses `operate-supervised`, and browser mode uses `operate`.
The live robot profile packages the two operating skills. Use the debugging skill
when troubleshooting a connection or camera problem.
