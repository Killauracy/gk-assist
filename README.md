# gk-assist: Vesper V2.0

Auto-play assist for the Roblox table tennis game **GeceKortu**, made for **Matcha**.
It sees the ball and both paddles and plays by moving your mouse. It writes no game memory.

## Read this first: match data is shared

After each match the script sends this to the developer:

- ball and paddle positions (yours and your opponent's)
- the score and the length of the match
- shot counts (played, missed, out, net) and which version was used
- **your opponent's name** as the scoreboard shows it

Nothing that identifies you is sent: no username and no account details. The data is used to improve the AI.
There is no off switch, so do not run the script if you do not want to share this.

The same positions are also saved on your own PC in the Matcha workspace (`gk_play_*.txt`).

## Load it

```lua
loadstring(game:HttpGet("https://raw.githubusercontent.com/Killauracy/gk-assist/main/assist.lua"))()
```

| Key | What it does |
|---|---|
| **Q** | Turn the assist on or off |
| **F1** | Newest version (loaded by default) |
| **F2** | The version before |
| **End** | Unload the script |

It starts switched off. The first time you turn it on it makes a few small paddle moves to measure your mouse, then it plays. Load it again after joining another server.

## New in V2.0

- **Stronger shot AI:** in the simulator it wins 55 to 59% of points against the previous one, with fewer balls out or into the net.
- **Moves like a real player:** copied from recorded matches, including what happens after a point, while waiting, between shots and before a serve.
- **Less repetitive:** fewer snake and hook shots, more variety in movement.
- **Fake smash:** a swing that looks like a smash and drops short.
- **Two versions in one:** switch with F1 and F2. A switch waits until the rally is over.
- **Automatic match data:** see above.
- **Fixed:** misses caused by lag and points counted too early.

## Features

- **Full play:** returns, rallies and serves on its own.
- **Shots:** power, drive, push, drop, snake, hook, fake smash and a quick block when there is no time.
- **Eight serves:** fast, short, side-spin and fake serves.
- **Aims all over the table:** left, right, deep, and short balls just behind the net.
- **Reads the opponent:** uses their paddle swing to guess where the ball will go.
- **Lets bad balls go:** does not chase a ball that is going out.

## Training

The AI learned in a simulator that follows the game's rules and ball physics, with many matches running at once.

| All training so far | |
|---|---|
| Simulated play | about 12,200 hours (about 500 days) |
| Decisions learned from | about 85 million |

These totals include experiments that did not make it into the script. Simulator results are not a promise for real matches.

## Bugs and ideas

Send a DM with what happened and when, and attach `gk_session.txt` from your Matcha workspace folder if you can.
