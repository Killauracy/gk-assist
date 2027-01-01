# gk-assist

Auto-play assist for the Roblox table tennis game **GeceKortu**, made for **Matcha**.
It sees the ball and both paddles and plays by moving your mouse. It writes no game memory.

## Load it

```lua
loadstring(game:HttpGet("https://raw.githubusercontent.com/Killauracy/gk-assist/main/assist.lua"))()
```

| Key | What it does |
|---|---|
| **Q** | Turn the assist on or off |
| **End** | Unload the script |

It starts switched off. The first time you turn it on it makes a few small paddle moves to measure your mouse, then it plays. Load it again after joining another server.

## Features

- **Full play:** returns, rallies and serves on its own.
- **Seven kinds of shots:** power, drive, push, drop, snake, hook and a quick block when there is no time.
- **Eight serves:** fast, short, side-spin and fake serves. It never repeats one of its last three.
- **Aims all over the table:** left, right, deep, and short balls just behind the net.
- **Reads the opponent:** uses their paddle swing to guess where the ball will go.
- **Human-like movement:** smooth arm motion, backswing, follow-through and a light sway instead of standing still.
- **Lets bad balls go:** does not chase a ball that is going out.
- **On-screen labels** for the special shots and serves.

## New in v3.2

- **Celebrates won points:** a loose shake, or big circles after a long rally or a trick shot. Different every time.
- **Lost points:** the paddle sinks down slowly.
- **Stays where the point ended** and keeps waving there, instead of returning to the middle.
- **Fewer short stops** after a hit.
- **Leaves your cursor alone** once the match is over, until the next serve.

## Since the last upload (v3.0 and v3.1)

- Shots, aim and serves are now chosen by a small neural network that learned by playing against itself.
- New movement, more shot variety, and a better forecast of the ball, bounces and spin.
- Fixed misses caused by uneven ball timing in real matches.

## Training

The built-in model learned in a simulator that follows the game's rules and ball physics, with many matches running at once:

| | |
|---|---|
| Real time | 30 minutes |
| Simulated play | 1,042 hours (about 43 days) |
| Matches | 42,849 |
| Ball hits | 3,994,034 |
| Decisions learned from | 7,731,077 |

In the simulator it won 94% of points on average against a mix of opponents. The untrained version won 73%.
