-- GeceKortu paddle assist v3 (place 98104790311419).
-- Q: toggle on/off. End: unload. Moves only your mouse; writes no game memory.
-- Three parts: the player (same code as in training), the trained model, and the in-game half.
--@brain-begin
-- The player: sees ball and paddles, returns where the paddle should be. No game or executor calls in
-- here, so training and the live script run exactly the same code.
-- Paddle units: u = screen right, d = toward the net (d = 11 is the net). side = +1 when you sit at +z.
local Brain = {}
local abs, sqrt, max, min, sin, tan, atan, sign = math.abs, math.sqrt, math.max, math.min, math.sin, math.tan, math.atan, math.sign

local COURT = {
    -- read from the running game
    surface = 5, radius = 0.145, back = 11, halfLength = 9, halfWidth = 5, depth = 10,
    bounceY = 0.83, bounceXZ = 0.94, pointerDepthGain = 1.22, g = 32.67,
    spinAccel = 8.47, spinKick = 1.166, spinKeep = 0.72, -- Tennis.acceleration / Tennis.rebound
}
local BOUNCE_Y = COURT.surface + COURT.radius
Brain.COURT = COURT

local function clamp(v, lo, hi)
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

local function smooth(t)
    t = clamp(t, 0, 1)
    return t * t * (3 - 2 * t)
end

---------------------------------------------------------------- ball tracking

local function fitAxis(samples, key, lo, hi)
    local n, s1, s2, s3, s4, p0, p1, p2 = 0, 0, 0, 0, 0, 0, 0, 0
    local now = samples[#samples].t
    for i = 1, #samples do
        local t, p = samples[i].t - now, samples[i][key]
        local q = 0.5 * t * t
        n, s1, s2, s3, s4 = n + 1, s1 + t, s2 + q, s3 + t * q, s4 + q * q
        p0, p1, p2 = p0 + p, p1 + p * t, p2 + p * q
    end
    local t2 = 2 * s2
    local accel
    if lo == hi then
        accel = lo
    else
        local det = n * (t2 * s4 - s3 * s3) - s1 * (s1 * s4 - s3 * s2) + s2 * (s1 * s3 - t2 * s2)
        accel = 0
        if abs(det) > 1e-14 then
            accel = (n * (t2 * p2 - p1 * s3) - s1 * (s1 * p2 - p1 * s2) + p0 * (s1 * s3 - t2 * s2)) / det
        end
        accel = clamp(accel, lo, hi)
    end
    local r0, r1 = p0 - accel * s2, p1 - accel * s3
    local det = n * t2 - s1 * s1
    if abs(det) < 1e-12 then return nil end
    return (r0 * t2 - s1 * r1) / det, (n * r1 - s1 * r0) / det, accel
end

local function advance(s, dt)
    s.x = s.x + s.vx * dt + 0.5 * s.ax * dt * dt
    s.y = s.y + s.vy * dt + 0.5 * s.ay * dt * dt
    s.z = s.z + s.vz * dt
    s.vx = s.vx + s.ax * dt
    s.vy = s.vy + s.ay * dt
    s.t = s.t + dt
end

local function rebound(s)
    local arc = max(0, -s.ay - COURT.g)
    local spinX = clamp(s.ax / COURT.spinAccel, -1.6, 1.6)
    local keep = COURT.bounceXZ - clamp((abs(s.vz) / 1.1 - 21) / 9, 0, 1) * 0.16
    s.y = BOUNCE_Y
    s.vy = -s.vy * COURT.bounceY * (COURT.g / (COURT.g + arc)) ^ 0.78
    s.vx = s.vx * keep + spinX * COURT.spinKick
    s.vz = s.vz * keep
    s.ax = s.ax * COURT.spinKeep
    s.ay = -COURT.g
end

local function onTable(x, z, margin)
    return abs(x) <= COURT.halfWidth + margin and abs(z) <= COURT.halfLength + margin
end

local function copyState(state)
    return { t = state.t, x = state.x, y = state.y, z = state.z, vx = state.vx, vy = state.vy, vz = state.vz, ax = state.ax, ay = state.ay }
end

-- seconds until a falling ball reaches table height
local function timeToTable(s)
    local h = s.y - BOUNCE_Y
    local root = s.vy * s.vy - 2 * s.ay * h
    if root < 0 then return nil end
    return (-s.vy - sqrt(root)) / s.ay
end

local function newTracker()
    return { samples = {}, prior = nil, bouncedMine = false }
end

local function fitState(tr)
    local samples = tr.samples
    local n = #samples
    if n == 0 then return nil end
    local last = samples[n]
    if tr.prior and n < 6 then
        local s = copyState(tr.prior)
        advance(s, last.t - s.t)
        -- a ball that left the table in another direction than expected (snake) is trusted over the forecast
        if n >= 3 then
            local span = last.t - samples[1].t
            if span > 0.02 then
                local seen = (last.x - samples[1].x) / span - 0.5 * s.ax * span
                if abs(seen - s.vx) > 1.5 then s.vx = seen + s.ax * span end
            end
        end
        s.x, s.y, s.z, s.t = last.x, last.y, last.z, last.t
        return s
    end
    if n < 4 or last.t - samples[1].t < 0.035 then return nil end
    local z, vz = fitAxis(samples, "z", 0, 0)
    if not z then return nil end
    local clean = samples
    if abs(vz) > 4 then
        -- Positions arrive in even steps but are noticed unevenly (12 or 18 ms apart in the real game).
        -- Forward speed is constant in the air, so the distance covered tells the true time of each one.
        clean = {}
        for i = 1, n do
            local p = samples[i]
            clean[i] = { t = last.t + clamp((p.z - z) / vz - (p.t - last.t), -0.012, 0.012) + (p.t - last.t), x = p.x, y = p.y }
        end
        z = last.z
    end
    local x, vx, ax = fitAxis(clean, "x", -13.5, 13.5)
    local lo, hi = -75, -30
    if n < 7 then lo, hi = -COURT.g, -COURT.g end
    local y, vy, ay = fitAxis(clean, "y", lo, hi)
    if not (x and y) then return nil end
    return { t = clean[n].t, x = x, y = y, z = z, vx = vx, vy = vy, vz = vz, ax = ax, ay = ay }
end

-- After a lag gap: is this the same flight further along? Returns its motion there (nil for a new ball)
-- and whether it bounced on your side meanwhile.
local function resumes(state, t, x, y, z, side)
    if (z - state.z) * state.vz <= 0 then return nil, false end
    local s, best, bounced, bouncedAtBest, motion = copyState(state), 1.5, false, false, nil
    for _ = 1, 192 do
        advance(s, 1 / 120)
        if s.vy < 0 and s.y <= BOUNCE_Y and onTable(s.x, s.z, 0.1) then
            rebound(s)
            if side * s.z > 0 then bounced = true end
        end
        local gap = sqrt((s.x - x) ^ 2 + (s.y - y) ^ 2 + (s.z - z) ^ 2)
        if gap < best then
            best, bouncedAtBest = gap, bounced
            motion = { t = t, x = x, y = y, z = z, vx = s.vx, vy = s.vy, vz = s.vz, ax = s.ax, ay = s.ay }
        end
    end
    return motion, bouncedAtBest
end

-- Feed one ball position. Returns "bounce", "turn", "jump" (a new ball), "gap" (same ball after lag) or nil.
-- In the air the vertical speed only ever falls, so a jump upwards near the table is a bounce,
-- even when the heights just before and after it look the same.
local function bouncedBetween(a, b, t, y, z)
    if min(a.y, b.y, y) > BOUNCE_Y + 0.6 or b.t <= a.t or t <= b.t then return false end
    local before, after = b.z - a.z, z - b.z
    if before * after > 0 and min(abs(before), abs(after)) > 0.06 then
        -- clock the ball by its own way forward: the time stamps are too uneven for two short steps
        local speed = abs(z - a.z) / (t - a.t)
        return ((y - b.y) / abs(after) - (b.y - a.y) / abs(before)) * speed > 2.5
    end
    return b.y < a.y - 0.005 and y > b.y + 0.005
end

local function track(tr, t, x, y, z, side)
    local samples = tr.samples
    local last = samples[#samples]
    local point = { t = t, x = x, y = y, z = z }
    if not last then samples[1] = point return nil end
    if last.x == x and last.y == y and last.z == z then
        if t - last.t > 0.12 then
            if #samples > 1 then tr.held = fitState(tr) end
            tr.samples, tr.prior = { point }, nil
        end
        return nil
    end
    local previous = samples[#samples - 1]
    if previous and abs(last.z - previous.z) < 0.01 and abs(z - last.z) > 0.01 then
        -- the serve just left: positions from while the ball was waiting would spoil its speed
        samples = { last }
        tr.samples, tr.prior, previous, tr.bouncedMine = samples, nil, nil, false
    end
    local event = nil
    if tr.held or abs(x - last.x) + abs(z - last.z) > 5 or t - last.t > 0.12 then
        local before, motion, bounced = tr.held or fitState(tr), nil, false
        if before then motion, bounced = resumes(before, t, x, y, z, side) end
        event = motion and "gap" or "jump"
        tr.samples, tr.prior, tr.held = { point }, motion, nil
        tr.bouncedMine = motion ~= nil and (tr.bouncedMine or bounced)
    elseif previous and (last.z - previous.z) * (z - last.z) < 0 then
        event = "turn"
        tr.samples, tr.prior, tr.bouncedMine = { last, point }, nil, false
    elseif previous and bouncedBetween(previous, last, t, y, z) then
        event = "bounce"
        local before = fitState(tr)
        local prior = nil
        if before then
            prior = before
            local wait = timeToTable(prior)
            if wait and wait > 0 and wait < 0.1 then advance(prior, wait) end
            rebound(prior)
        end
        if side * z > 0 and side * (z - last.z) > 0 then tr.bouncedMine = true end
        tr.samples, tr.prior = { point }, prior
        return event
    end
    local list = tr.samples
    list[#list + 1] = point
    if #list > 24 then table.remove(list, 1) end
    return event
end

-- Where to meet an incoming ball. deep = take it late, near your table edge (snakes need that).
-- out = where it comes down when it misses the table.
local function planContact(state, side, alreadyBounced, deep)
    if side * state.vz <= 1 then return nil end
    local s = copyState(state)
    local bounced, out = alreadyBounced, nil
    for _ = 1, 3 do
        if bounced then break end
        local wait = timeToTable(s)
        if not wait or wait < -0.03 then
            out = { x = s.x, z = s.z, t = s.t, miss = 9 }
            break
        end
        advance(s, max(0, wait))
        if not onTable(s.x, s.z, 0.025) then
            out = { x = s.x, z = s.z, t = s.t, miss = max(abs(s.x) - COURT.halfWidth, abs(s.z) - COURT.halfLength) }
            -- a close call is played as if it touches
            if side * s.z < 0 then break end
        end
        rebound(s)
        if side * s.z > 0 then bounced = true end
    end
    if not bounced then return { t = s.t, x = s.x, y = s.y, z = s.z, out = out } end
    -- near the top of the bounce, but not behind the reachable zone
    local depth, speed = side * s.z, max(1, side * s.vz)
    local reach = (10.3 - depth) / speed
    local wait
    if deep then
        wait = (8.9 - depth) / speed
    else
        wait = (0.5 - s.vy) / s.ay
        if depth + speed * wait < 2.5 then wait = (2.5 - depth) / speed end
    end
    wait = max(alreadyBounced and 0 or 0.05, min(wait, reach))
    advance(s, wait)
    return { t = s.t, x = s.x, y = s.y, z = s.z, out = out, speed = speed }
end

---------------------------------------------------------------- strokes

-- peak = paddle speed at contact, time = length of the forward swing, windup = backswing time.
-- tempo: 1 fast, -1 slow.
local STYLES = {
    { name = "power", peak = 128, time = 0.1, windup = 0.17, tempo = 1 },
    { name = "drive", peak = 62, time = 0.11, windup = 0.16, tempo = 0.4 },
    { name = "push", peak = 21, time = 0.14, windup = 0.15, tempo = -0.5 },
    { name = "drop", peak = 5.2, time = 0.16, windup = 0.12, tempo = -1 },
    { name = "snake", gesture = true, tempo = -0.4 },
    { name = "hook", gesture = true, tempo = -0.3 },
    -- looks like a smash, then brakes just before the ball: lands short
    { name = "fake smash", peak = 5.2, time = 0.13, windup = 0.16, rush = 0.1, back = 3.4, tempo = -1 },
    { name = "block", peak = 34, time = 0.07, windup = 0.03, tempo = 0.2 }, -- automatic, when there is no time
}
Brain.STYLES = STYLES
Brain.POWER, Brain.DRIVE, Brain.PUSH, Brain.DROP, Brain.SNAKE, Brain.HOOK, Brain.FAKE, Brain.BLOCK = 1, 2, 3, 4, 5, 6, 7, 8
-- lanes across the opponent's half, left to right from where you sit
local LANES = { -4.25, -2.2, 0, 2.2, 4.25 }
Brain.LANES = LANES

-- The game's own trick gestures as time, sideways, forward around the contact point (sideways flips with direction).
-- snake: pull back, then whip diagonally. hook: push forward, then sweep across the ball.
local GESTURES = {
    snake = { { -0.27, -0.8, 0.05 }, { -0.125, -0.85, -1.05 }, { 0.035, 0.5, -0.2 } },
    hook = { { -0.25, -1.5, -1.5 }, { -0.125, -1.35, -0.45 }, { 0.035, 0.45, -0.2 } },
}
Brain.GESTURES = GESTURES

-- Paddle direction for a landing spot: inverts the aiming formula in Tennis.shot.
local function aimRatio(fromU, toU)
    local turn = toU - fromU
    local room = max(1.7, COURT.halfWidth - 0.28 - sign(turn) * fromU)
    return tan(clamp(turn / room, -1.2, 1.2) * math.pi / 4)
end

local function newStroke(style, contact, side, lane, offU, now, turn)
    local spec = STYLES[style]
    local stroke = { style = style, name = spec.name, lane = lane, at = contact.t, u = side * contact.x, d = COURT.back - side * contact.z, missU = offU or 0 }
    local target = LANES[lane]
    if spec.gesture then
        stroke.gesture = GESTURES[spec.name]
        stroke.turn = target ~= 0 and sign(target) or (stroke.u > 0 and -1 or 1)
        -- the game adds up to 1.2 units sideways to a snake: turn inward when that would leave the table
        if spec.name == "snake" and abs(stroke.u * 0.9 + stroke.turn * 1.2) > 4.7 then stroke.turn = -sign(stroke.u) end
        stroke.turn = turn or stroke.turn -- a gesture under way never changes direction
        stroke.lead, stroke.swing, stroke.follow = -stroke.gesture[1][1], -stroke.gesture[2][1], stroke.gesture[3][1]
        return stroke
    end
    -- from out wide the edges of the table are not worth the risk
    local edge = 4.5
    if abs(stroke.u) > 4 and target * stroke.u > 0 then edge = 2.6
    elseif abs(stroke.u) > 5.8 then edge = spec.peak > 30 and 2.8 or 1.6
    elseif abs(stroke.u) > 4.4 then edge = 3.6 end
    local ratio = aimRatio(stroke.u, clamp(target + (offU or 0), -edge, edge))
    -- slow swings turn the ball more per unit of sideways speed
    local peak = spec.peak
    local forward = peak
    for _ = 1, 3 do
        local wide = clamp((forward - 3) / 4, 0, 1)
        stroke.vu = ratio * (2.7 + (max(4, forward / COURT.pointerDepthGain) - 2.7) * wide)
        stroke.vd = forward
        -- keep the total swing speed: a sharp angle costs forward speed
        if peak > 30 then forward = peak * peak / sqrt(peak * peak + stroke.vu * stroke.vu) end
    end
    stroke.d = stroke.d - 0.35
    stroke.half = spec.time / 2
    stroke.size = spec.time / 1.5
    stroke.windup = spec.windup
    stroke.rush, stroke.back = spec.rush or 0, spec.back
    local left = contact.t - now - stroke.half - stroke.rush
    if left < stroke.windup then stroke.windup = max(0.03, left) end
    stroke.lead, stroke.swing, stroke.follow = stroke.half + stroke.rush + stroke.windup, stroke.half, stroke.half
    return stroke
end

-- Offset of the stroke from its contact point, t seconds from contact.
local function strokeOffset(stroke, t)
    if stroke.gesture then
        local a, b, c = stroke.gesture[1], stroke.gesture[2], stroke.gesture[3]
        if t > b[1] then a, b = b, c end
        local f = smooth((t - a[1]) / (b[1] - a[1]))
        return stroke.turn * (a[2] + (b[2] - a[2]) * f), a[3] + (b[3] - a[3]) * f
    end
    local f
    if stroke.back and t < -stroke.half then
        local su, sd = -0.5 * stroke.vu * stroke.size, -0.5 * stroke.vd * stroke.size
        local ready = t + stroke.half + stroke.rush
        if ready < 0 then return su, -stroke.back * smooth((ready + stroke.windup) / stroke.windup) end
        return su, -stroke.back + (sd + stroke.back) * smooth(ready / stroke.rush)
    elseif t < -stroke.half then
        f = -0.5 * smooth((t + stroke.lead) / stroke.windup)
    else
        f = smooth((t + stroke.half) / (2 * stroke.half)) - 0.5
    end
    return stroke.vu * stroke.size * f, stroke.vd * stroke.size * f
end

-- Minimum-jerk reach: the bell-shaped speed profile of a human arm. Re-solved every frame, so the goal may move.
local function reach(h, goalU, goalD, time, dt, speed, timeD)
    time = max(0.07, time)
    timeD = max(0.07, timeD or time)
    local steps = math.ceil(dt / 0.0045)
    local s = dt / steps
    local a, b, c = 60 / time ^ 3, 36 / time ^ 2, 9 / time
    local e, f, g = 60 / timeD ^ 3, 36 / timeD ^ 2, 9 / timeD
    for _ = 1, steps do
        h.au = h.au + ((goalU - h.u) * a - h.vu * b - h.au * c) * s
        h.ad = h.ad + ((goalD - h.d) * e - h.vd * f - h.ad * g) * s
        h.vu, h.vd = h.vu + h.au * s, h.vd + h.ad * s
        local v = sqrt(h.vu * h.vu + h.vd * h.vd)
        if v > speed then
            local k = speed / v
            h.vu, h.vd, h.au, h.ad = h.vu * k, h.vd * k, h.au * k, h.ad * k
        end
        h.u, h.d = h.u + h.vu * s, h.d + h.vd * s
    end
end

---------------------------------------------------------------- serves

-- The ball waits in front of you and follows the paddle sideways until the paddle passes d = 1.8.
-- spot: where to serve from, turn: sideways/forward speed ratio (aim and spin), peak: forward speed (length).
-- fake: slide the other way first.
-- Measured on the game's court: above about 30 units/s a serve gets no longer or faster, and sideways ratios
-- past these values miss the table, so the stronger serves win by spot, spin and disguise.
local SERVES = {
    { name = "fast body", spot = 0, turn = 0, peak = 44, time = 0.12, body = true },
    { name = "fast left", spot = 2.8, turn = -0.53, peak = 44, time = 0.12 },
    { name = "fast right", spot = -2.8, turn = 0.53, peak = 44, time = 0.12 },
    { name = "short left", spot = 2, turn = -0.58, peak = 7.5, time = 0.3, trick = true },
    { name = "short right", spot = -2, turn = 0.58, peak = 7.5, time = 0.3, trick = true },
    { name = "side-spin left", spot = -2.6, turn = -0.62, peak = 22, time = 0.18, trick = true, fake = true },
    { name = "side-spin right", spot = 2.6, turn = 0.62, peak = 22, time = 0.18, trick = true, fake = true },
    { name = "fake and rush", spot = 0, turn = 0.5, peak = 44, time = 0.12, trick = true, fake = true, either = true },
}
Brain.SERVES = SERVES
local SERVE = { z = 8.5, y = 5.94, d = 2.05 }

local function isServeSpot(side, y, z)
    return abs(side * z - SERVE.z) < 0.15 and abs(y - SERVE.y) < 0.15
end
Brain.isServeSpot = isServeSpot

---------------------------------------------------------------- decision network

Brain.INPUTS, Brain.HIDDEN = 22, { 32, 24 }
Brain.HEADS = { lane = 5, style = 7, recover = 3, serve = 8, relax = 4 }
Brain.HEAD_ORDER = { "lane", "style", "recover", "serve", "relax" }
-- what it does with no training at all: mild preferences, added to the network's own output
local HABITS = {
    lane = { 0.2, 0, -0.3, 0, 0.2 }, style = { 0.3, 0.6, 0, -0.5, -0.4, -0.4, -0.9 }, recover = { 0, 0.3, 0.3 },
    serve = { 0, 0.2, 0.2, 0, 0, 0, 0, 0 }, relax = { 0.3, 0, 0, -1 },
}
Brain.HABITS = HABITS

-- model = { [1] = {w = flat inputs*out, b = biases}, [2] = ..., lane = ..., style = ..., ... }
function Brain.forward(model, input)
    local signal = input
    for layer = 1, 2 do
        local w, b, out = model[layer].w, model[layer].b, {}
        local width = #signal
        for j = 1, #b do
            local sum, base = b[j], (j - 1) * width
            for i = 1, width do sum = sum + w[base + i] * signal[i] end
            out[j] = math.tanh(sum)
        end
        signal = out
    end
    return signal
end

function Brain.logits(model, head, hidden)
    local habit, out = HABITS[head], {}
    for j = 1, #habit do out[j] = habit[j] end
    if model then
        local w, b, width = model[head].w, model[head].b, #hidden
        for j = 1, #out do
            local sum, base = out[j] + b[j], (j - 1) * width
            for i = 1, width do sum = sum + w[base + i] * hidden[i] end
            out[j] = sum
        end
    end
    return out
end

-- picks an option; blocked options (mask[i] == false) are never picked. Returns index and probabilities.
function Brain.choose(model, head, input, mask, nudge, random)
    local logits = Brain.logits(model, head, model and Brain.forward(model, input))
    local top = -math.huge
    for j = 1, #logits do
        if nudge then logits[j] = logits[j] + nudge[j] end
        if not (mask and mask[j] == false) then top = max(top, logits[j]) end
    end
    local total = 0
    for j = 1, #logits do
        logits[j] = (mask and mask[j] == false) and 0 or math.exp(logits[j] - top)
        total = total + logits[j]
    end
    local mark, pick = random() * total, nil
    for j = 1, #logits do
        if logits[j] > 0 then
            pick = j
            mark = mark - logits[j]
            if mark <= 0 then break end
        end
    end
    for j = 1, #logits do logits[j] = logits[j] / total end
    return pick, logits
end

---------------------------------------------------------------- the player

local Player = {}
Player.__index = Player

-- options: model, random, decide(head, input, mask, nudge), event(name, data), and the body limits:
-- reaction / reactionSpread (s), aim (units of landing error), timing (s of swing error), speed (units/s)
function Brain.new(options)
    options = options or {}
    local random = options.random or math.random
    local self = setmetatable({
        model = options.model, random = random, event = options.event or function() end,
        reaction = options.reaction or 0.15, reactionSpread = options.reactionSpread or 0.03,
        aim = options.aim or 0.15, timing = options.timing or 0.002, speed = options.speed or 62,
        lead = 0, -- seconds a command needs to arrive beyond the next frame; the live script sets it
        tracker = newTracker(), phase = "idle", since = 0, hand = nil,
        rival = {}, guessError = 0, guesses = 0, habitU = 0,
        lanes = {}, styles = {}, tempo = 0, repeats = 0, rally = 0, mood = 0, moodLeft = 0,
        bobA = random() * 6.28, bobB = random() * 6.28, bobC = random() * 6.28,
    }, Player)
    self.decide = options.decide or function(head, input, mask, nudge)
        return (Brain.choose(self.model, head, input, mask, nudge, random))
    end
    return self
end

function Player:gauss()
    local r = self.random
    return (r() + r() + r() + r() - 2) * 1.73
end

function Player:setPhase(phase, now)
    self.phase, self.since = phase, now
    self.goalU, self.goalD, self.goalTime, self.nextMoveAt, self.holdU, self.holdD = nil, nil, nil, nil, nil, nil
end

-- slow breathing sway plus a quicker ripple, as small loops: sideways and depth never stop at the same moment
function Player:bob(now, size)
    local energy = (0.85 + 0.15 * sin(now * 0.31 + self.bobC)) * size
    local slow, quick = now * 1.13 + self.bobA, now * 2.87 + self.bobB
    local u = sin(slow) * 0.22 + sin(quick) * 0.18 + sin(now * 5.3 + self.bobC) * 0.03
    local d = math.cos(slow) * 0.1 + math.cos(quick) * 0.15
    return u * energy, d * energy
end

function Player:inputs(contact, side, now)
    local r, hand = self.rival, self.hand
    local lanes, styles = self.lanes, self.styles
    local input = {
        clamp(contact and side * contact.x / 5 or hand.u / 5, -2, 2), contact and contact.y - 6 or 0,
        contact and side * contact.z / 10 or 0, contact and clamp(contact.t - now, 0, 1.5) or 0,
        contact and (contact.speed or 0) / 30 or 0, clamp((r.u or 0) / 5, -2, 2), clamp((r.vu or 0) / 20, -2, 2), clamp((r.d or 0.5) / 4, -2, 2),
        self.mood, lanes[1] and (lanes[1] - 3) / 2 or 0, lanes[2] and (lanes[2] - 3) / 2 or 0, lanes[3] and (lanes[3] - 3) / 2 or 0,
        styles[1] and STYLES[styles[1]].tempo or 0, styles[2] and STYLES[styles[2]].tempo or 0, self.tempo,
        min(self.repeats, 4) / 2, min(self.rally, 16) / 8, clamp(self.habitU / 4, -1.5, 1.5),
        styles[1] == 5 and 1 or 0, styles[1] == 6 and 1 or 0, clamp(hand.u / 5, -2, 2), contact and 1 or 0,
    }
    return input
end

-- fast and slow spells of a few shots each
function Player:tickMood()
    if self.moodLeft <= 0 then
        local roll = self.random()
        self.mood = roll < 0.4 and 1 or roll < 0.75 and -1 or 0
        self.moodLeft = 2 + math.floor(self.random() * 5)
    end
    self.moodLeft = self.moodLeft - 1
end

function Player:remember(lane, style)
    table.insert(self.lanes, 1, lane)
    table.insert(self.styles, 1, style)
    self.lanes[4], self.styles[4] = nil, nil
    self.repeats = (self.lanes[2] == lane and self.styles[2] == style) and self.repeats + 1 or 0
    self.tempo = self.tempo * 0.7 + STYLES[style].tempo * 0.3
end

function Player:pickShot(contact, side, now, tracked)
    self:tickMood()
    local left = contact.t - now
    local u, high = side * contact.x, contact.y
    local late = planContact(tracked, side, self.tracker.bouncedMine, true)
    local mask = { left > 0.24 and (abs(u) < 4 or high > 6.3), left > 0.13, left > 0.2, left > 0.22 and abs(u) < 4.5, false, false, left > 0.4 and abs(u) < 4.2 }
    if late and late.y < 6.7 and late.y > 5.35 and side * late.z > 8.4 and late.t - now > 0.34 and abs(u) < 5.2 and self.rally >= 1 then mask[5] = true end
    if high < 6.7 and high > 5.35 and side * contact.z > 4.3 and left > 0.32 and abs(u) < 5.2 and self.rally >= 1 then mask[6] = true end
    if left < 0.13 then
        local lane = u > 1.5 and 2 or u < -1.5 and 4 or 3
        return Brain.BLOCK, lane
    end
    local m = self.mood * 0.6
    local nudge = { m, m * 0.5, -m * 0.6, -m, -m * 0.3, -m * 0.3, 0 }
    local input = self:inputs(contact, side, now)
    local style = self.decide("style", input, mask, nudge)
    local lane = self.decide("lane", input, nil, nil)
    return style, lane
end

-- Rival paddle as it looks from your chair, with its current swing speed.
function Player:watchRival(now, view)
    local r = self.rival
    local u, d = view.side * view.rivalX, COURT.back + view.side * view.rivalZ
    local list = r.list or {}
    r.list = list
    list[#list + 1] = { t = now, u = u, d = d }
    while #list > 2 and now - list[1].t > 0.05 do table.remove(list, 1) end
    local span = now - list[1].t
    r.u, r.d = u, d
    if span > 0.01 then r.vu, r.vd = (u - list[1].u) / span, (d - list[1].d) / span else r.vu, r.vd = 0, 0 end
end

-- Where the rival's swing says the ball will go (your u at the depth you stand), and how sure that is.
-- Same aiming rule the game applies to their paddle, read from paddle direction and swing speed.
function Player:guess(ballX, ballZ, side)
    local r = self.rival
    local sure = clamp(((r.vd or 0) - 4) / 22, 0, 0.85)
    local from = side * ballX
    local aim = self.habitU
    if sure > 0 then
        local turn = atan(r.vu / max(4, abs(r.vd) / COURT.pointerDepthGain)) / (math.pi / 4)
        local room = max(1.7, COURT.halfWidth - 0.28 - sign(turn) * from)
        aim = aim + (clamp(from + turn * room, -5, 5) - aim) * sure
    end
    local away = abs(ballZ)
    return clamp(from + (aim - from) * (away + 9.8) / (away + 6), -7.5, 7.5), sure
end

function Player:endPoint(now, why)
    if self.phase == "over" then return end
    self:setPhase("over", now)
    self.stroke = nil
    self.why = why
    self.cheer = (why == "winner" or why == "rival out") and self:newCheer(why) or nil
    self.relaxAt = now + 0.14 + self.random() * 0.24
    self.event("over", { why = why, at = now })
end

-- A won point is celebrated by how big it was: a loose shake after a normal one, rolling circles after a long
-- rally or a trick. Size, speed, direction and shape are drawn anew, so no two look alike.
function Player:newCheer(why)
    local r, sent = self.random, self.sent
    local trick = why == "winner" and sent and (sent.style == Brain.SNAKE or sent.style == Brain.HOOK or sent.style == Brain.FAKE or sent.style == Brain.DROP)
    local size = clamp(0.25 + min(self.rally, 16) * 0.03 + (trick and 0.3 or 0) + (r() - 0.5) * 0.3, 0.15, 1)
    return {
        size = size, circles = r() < size, turn = r() < 0.5 and -1 or 1, start = r() * 6.28,
        wide = (0.45 + 1.15 * size) * (0.85 + 0.3 * r()), deep = (0.25 + 0.6 * size) * (0.8 + 0.4 * r()),
        pace = 7.5 + 3.5 * r() - 1.5 * size, lasts = 0.7 + 1.1 * size + 0.3 * r(), drift = self:gauss() * 0.7,
    }
end

-- offset of the celebration, age seconds after it began; grows in, wobbles in size and dies down
local function cheerOffset(c, age)
    local fade = smooth(age / 0.22) * (1 - smooth((age - c.lasts * 0.55) / (c.lasts * 0.6)))
    local wobble = 0.8 + 0.2 * sin(age * 2.3 + c.start * 2)
    local turn = age * c.pace + 0.5 * sin(age * 3.1 + c.start)
    if c.circles then
        return c.turn * c.wide * 0.8 * fade * wobble * sin(turn), c.deep * fade * wobble * (1 - math.cos(turn)) * 0.8
    end
    return c.turn * c.wide * fade * wobble * sin(turn * 1.25), c.deep * 0.5 * fade * sin(turn * 0.8 + c.start)
end

-- One of your shots came down (or not): looks at the last three ball positions.
local function judge(side, a, b, c)
    if c.y < COURT.surface - 0.2 then return "out" end
    if b.y < BOUNCE_Y + 0.5 and b.y <= a.y and b.y < c.y then
        if side * b.z >= 0 then return "mine" end
        return onTable(b.x, b.z, 0.15) and "landed" or "out"
    end
    return nil
end

function Player:watchOwnShot(now, side, event, toward)
    local list = self.flight
    local s = self.tracker.samples
    local p = s[#s]
    local n = #list
    if n == 0 or list[n].t ~= p.t then list[n + 1] = p n = n + 1 end
    if n < 3 then return end
    local verdict = judge(side, list[n - 2], list[n - 1], list[n])
    if verdict == "mine" then
        if self.serving and not self.ownBounce then self.ownBounce = true self.flight = { p } return end
        self:endPoint(now, "net")
    elseif verdict == "landed" then
        if self.landed then self:endPoint(now, "winner") return end
        self.landed = { x = list[n - 1].x, z = list[n - 1].z }
        self.event("landed", { x = list[n - 1].x, z = list[n - 1].z, stroke = self.sent, serving = self.serving })
        self.flight = { p }
    elseif verdict == "out" then
        self:endPoint(now, self.landed and "winner" or abs(p.z) < 1 and "net" or "out")
    elseif toward and abs(p.z) < 1.5 and p.y < COURT.surface + 1.3 then
        self:endPoint(now, "net")
    elseif -side * p.z > 14 then
        self:endPoint(now, self.landed and "winner" or "out")
    end
end

-- Serving: shuffle with the ball, settle, sometimes fake, then swing.
function Player:serveStep(now, side)
    local hand, s = self.hand, self.serve
    if not s then
        self:tickMood()
        -- never one of the last three serves again, whatever the model likes best
        local recent = self.recentServes or {}
        self.recentServes = recent
        local mask = {}
        -- and now and then it goes without a favourite, so there is no pattern to read
        for i = 1, #SERVES do mask[i] = self.random() > 0.4 end
        mask[1 + math.floor(self.random() * 4)], mask[5 + math.floor(self.random() * 4)] = true, true
        local free = 0
        for i = 1, #SERVES do
            for j = 1, #recent do if recent[j] == i then mask[i] = false end end
            if mask[i] then free = free + 1 end
        end
        if free == 0 then
            for i = 1, #SERVES do mask[i] = i ~= recent[1] and i ~= recent[2] and i ~= recent[3] end
        end
        local pick = self.decide("serve", self:inputs(nil, side, now), mask, nil)
        table.insert(recent, 1, pick)
        recent[4] = nil
        local spec = SERVES[pick]
        local flip = spec.either and self.random() < 0.5 and -1 or 1
        local turn = spec.turn * flip
        if spec.body then turn = clamp((self.rival.u or 0) / 8, -0.5, 0.5) end
        s = {
            pick = pick, spec = spec, turn = turn + self:gauss() * 0.02, spot = spec.spot * flip + self:gauss() * 0.5,
            goAt = now + 0.55 + self.random() * (self.mood > 0 and 0.5 or 1.1), tries = 0, stage = "settle",
            peak = spec.peak * (1 + self:gauss() * 0.04),
        }
        if spec.fake then s.fakeU = s.spot + sign(turn) * (1.5 + self.random()) end
        self.serve = s
        self.event("serve", { pick = pick, name = spec.name, trick = spec.trick })
    end
    if s.stage == "settle" then
        local bu, bd = self:bob(now, 0.8)
        local u, time = s.spot, max(0.28, s.goAt - now)
        if s.fakeU and s.goAt - now > 0.34 then u, time = s.fakeU, max(0.25, s.goAt - 0.34 - now) end
        if s.goAt - now < 0.15 then bu, bd = 0, 0 end
        self.goalU, self.goalD, self.goalTime = u + bu, 0.45 + bd, min(time, 0.5)
        if now >= s.goAt and abs(hand.u - s.spot) < 0.7 and abs(hand.vu) < 9 then
            s.stage, s.at = "swing", now + 0.16 + s.spec.time / 2
            s.stroke = {
                name = "serve", u = hand.u, d = SERVE.d, at = s.at, half = s.spec.time / 2, size = s.spec.time / 1.5, windup = 0.16,
                lead = 0.16 + s.spec.time / 2, swing = s.spec.time / 2, follow = s.spec.time / 2, vu = s.turn * s.peak, vd = s.peak,
            }
            s.tries = s.tries + 1
            self:startStroke(s.stroke, now)
        end
    elseif now > s.at + 0.5 then
        -- the ball did not leave: settle and try again
        s.stage, s.goAt = "settle", now + 0.5
        s.fakeU = nil
        self.event("serveRetry", { tries = s.tries })
    end
end

function Player:startStroke(stroke, now)
    local hand = self.hand
    local ou, od = strokeOffset(stroke, now - stroke.at)
    self.stroke = stroke
    -- whatever is left between hand and stroke path fades out during the backswing
    self.rest = { u = hand.u - stroke.u - ou, d = hand.d - stroke.d - od, vu = hand.vu, vd = hand.vd, au = 0, ad = 0 }
end

-- the game ignores the trick gestures on balls above about 6.95
local TRICK_TOP = 6.8
-- Sliding sideways during the backswing looks like a snake to the game, so the sideways part of the
-- movement finishes early: this share of the time before the backswing, and this long before contact.
local APPROACH, SETTLED = 0.7, 0.13

function Player:incomingStep(now, side, view)
    local hand, tr = self.hand, self.tracker
    local state = fitState(tr)
    local contact = state and planContact(state, side, tr.bouncedMine, self.style == Brain.SNAKE)
    -- early frames lean on the read of the swing, later ones on the ball itself
    local seen = smooth((now - self.hitAt - 0.05) / max(0.02, self.reactAt - self.hitAt - 0.05))
    if contact and contact.out and contact.out.miss > 0.3 then
        -- going out: keep moving with the ball, slow down when it becomes obvious, then let it go
        self.outSeen = self.outSeen or now
        if not self.noticeAt then self.noticeAt = max(now + 0.1, contact.out.t - 0.12 - self.random() * 0.1) end
        if not (self.stroke and now - self.stroke.at > -self.stroke.swing) then
            self.stroke = nil
            if now < self.noticeAt then
                local travel = (contact.out.t - now) + 0.12
                local followX = state.x + state.vx * travel
                self.goalU, self.goalD, self.goalTime = clamp(side * followX * 0.85 + hand.u * 0.15, -7, 7), 0.5, max(0.3, contact.out.t - now)
            else
                self.goalU, self.goalD, self.goalTime = hand.u + hand.vu * 0.08, hand.d - 0.15, 0.3
            end
        end
        return
    end
    self.outSeen, self.noticeAt = nil, nil
    if contact and now >= self.reactAt and not self.picked then
        self.picked = true
        self.style, self.lane = self:pickShot(contact, side, now, state)
        self.aimOff = self:gauss() * self.aim
        self.timeOff = self:gauss() * self.timing
        if self.style == Brain.SNAKE then contact = planContact(state, side, tr.bouncedMine, true) end
        -- paddle speed it takes to get there in time
        self.need = 1.9 * sqrt((side * contact.x - hand.u) ^ 2 + (COURT.back - side * contact.z - hand.d) ^ 2) / max(0.05, contact.t - now - 0.07)
        if self.guessU then
            self.event("read", { guess = self.guessU, sure = self.guessSure, actual = side * contact.x })
            self.guessU = nil
        end
    end
    if not self.picked then
        local u = self.guessU or hand.u
        if contact then u = u + (side * contact.x - u) * seen end
        self.goalU, self.goalD, self.goalTime = u, 0.6, 0.34
        return
    end
    if not contact then return end
    local shift = self.timeOff - self.lead
    contact.t = contact.t + shift
    local stroke = self.stroke
    if stroke and not stroke.committed then
        -- the ball is still being read: shift the swing, keep the hand where it is
        local fresh = newStroke(self.style, contact, side, self.lane, self.aimOff, now, self.turn)
        local ou, od = strokeOffset(stroke, now - stroke.at)
        local atU, atD = stroke.u + ou, stroke.d + od
        if stroke.gesture and (abs(fresh.u - stroke.u) > 0.6 or contact.y > TRICK_TOP + 0.05) then
            -- the ball kicked sideways or sits too high: a trick would fall apart, so play a plain controlled shot
            self.style = contact.t - now > 0.16 and Brain.PUSH or Brain.BLOCK
            local plain = planContact(state, side, tr.bouncedMine, false)
            if plain then plain.t = plain.t + shift contact = plain end
            fresh = newStroke(self.style, contact, side, self.lane, self.aimOff, now)
            self.event("changed", {})
        elseif not stroke.gesture then
            fresh.windup, fresh.lead = stroke.windup, stroke.lead
        end
        local nu, nd = strokeOffset(fresh, now - fresh.at)
        self.rest.u, self.rest.d = self.rest.u + atU - fresh.u - nu, self.rest.d + atD - fresh.d - nd
        self.stroke = fresh
        if now - fresh.at > -fresh.swing then fresh.committed = true end
        return
    elseif stroke then
        return
    end
    if self.swung then return end
    if STYLES[self.style].gesture and contact.y > TRICK_TOP then
        self.style = contact.t - now > 0.24 and Brain.DRIVE or Brain.PUSH
        local plain = planContact(state, side, tr.bouncedMine, false)
        if plain then plain.t = plain.t + shift contact = plain end
        self.event("changed", {})
    end
    local plan = newStroke(self.style, contact, side, self.lane, self.aimOff, now, self.turn)
    self.turn = plan.turn
    local startU, startD = strokeOffset(plan, -plan.lead)
    local left = plan.at - plan.lead - now
    local travel = sqrt((plan.u + startU - hand.u) ^ 2 + (plan.d + startD - hand.d) ^ 2)
    -- cannot get there and still swing fully: play a short block instead
    if self.style ~= Brain.BLOCK and left + plan.lead - 0.07 < 1.9 * travel / self.speed then
        self.style = Brain.BLOCK
        plan = newStroke(self.style, contact, side, self.lane, self.aimOff, now)
        startU, startD = strokeOffset(plan, -plan.lead)
        left = plan.at - plan.lead - now
        self.event("rushed", {})
    end
    if left <= 0 then
        self:startStroke(plan, now)
        return
    end
    local bu, bd = self:bob(now, smooth((left - 0.15) / 0.3))
    self.goalU, self.goalD, self.goalTime, self.goalTimeD = plan.u + startU + bu, plan.d + startD + bd, max(0.07, left * APPROACH), max(0.07, left)
    -- too far forward for a deep ball: step back early so it does not jam the paddle
    if self.goalD < hand.d - 0.5 then self.goalTimeD = max(0.12, min(left * 0.5, 0.3)) end
end

-- After your own hit: a short follow-through, then back into position without rushing.
function Player:recoverStep(now, side)
    local hand = self.hand
    if not self.nextMoveAt then
        self.nextMoveAt = now + 0.1 + self.random() * 0.13
        local pick = self.decide("recover", self:inputs(nil, side, now), nil, nil)
        local sentTo = self.sent and LANES[self.sent.lane or 3] or 0
        if pick == 1 then self.readyU = hand.u * 0.6
        elseif pick == 2 then self.readyU = clamp(-sentTo * 0.35, -1.6, 1.6) + hand.u * 0.12
        else self.readyU = clamp(self.habitU * 0.9, -3, 3) end
        self.readyU = self.readyU + self:gauss() * 0.25
        self.readyD = 0.55 + self.random() * 0.5
    end
    local bu, bd = self:bob(now, 1.6)
    if now < self.nextMoveAt then
        -- rolls out of the swing and keeps swaying: a paddle that stands still here looks like a freeze
        self.holdU, self.holdD = self.holdU or hand.u + hand.vu * 0.04 - bu, self.holdD or hand.d - bd
        self.goalU, self.goalD, self.goalTime = self.holdU + bu, self.holdD + bd, 0.3
        return
    end
    self.holdU, self.holdD = nil, nil
    local u, d = self.readyU, self.readyD
    -- lean toward where the rival is shaping to play
    local s = self.tracker.samples
    local ball = s[#s]
    if ball and -side * ball.z > 2 then
        local guess, sure = self:guess(ball.x, ball.z, side)
        u = u + (guess * 0.75 - u) * sure * 0.5
    end
    self.goalU, self.goalD, self.goalTime = u + bu, d + bd, 0.5
end

-- The point is over: finish the movement, notice it, then loosen up. No snapping back to the middle.
function Player:relaxStep(now, side)
    local hand = self.hand
    if now < self.relaxAt then
        self.goalU, self.goalD, self.goalTime = self.goalU or hand.u + hand.vu * 0.05, self.goalD or hand.d, self.goalTime and max(0.3, self.goalTime) or 0.35
        return
    end
    if not self.relax then
        self.relax = self.decide("relax", self:inputs(nil, side, now), nil, nil)
        self.relaxFrom, self.relaxStart = hand.u, now
        self.strollU = clamp(hand.u * 0.7 + self:gauss() * 1.1, -4.5, 4.5)
        self.event("relax", { pick = self.relax })
    end
    local bu, bd = self:bob(now, 1.25)
    local age = now - self.relaxStart
    local c = self.cheer
    if c and age < c.lasts * 1.15 then
        local cu, cd = cheerOffset(c, age)
        local fromU = clamp(self.relaxFrom + c.drift * smooth(age / c.lasts), -5, 5)
        self.goalU, self.goalD, self.goalTime = fromU + cu + bu, 0.1 + cd + bd, 0.2
        self.calmFrom = fromU
        return
    elseif c then
        -- calm down where the celebration ended
        self.goalU, self.goalD, self.goalTime = (self.calmFrom or hand.u) + bu, 0.1 + bd, 0.6
        return
    elseif self.relax ~= 4 then
        -- lost it: the paddle just sinks slowly
        self.goalU, self.goalD, self.goalTime = self.relaxFrom * 0.96 + (self.relax == 2 and (self.strollU - self.relaxFrom) * 0.5 or 0) + bu * 0.5, -0.9 + bd * 0.5, 1.3
        return
    end
    -- straight back to the middle: looks robotic, training penalises it
    self.goalU, self.goalD, self.goalTime = bu, 0.5 + bd, 0.4
end

-- view = { side, x, y, z (ball), u, d (your paddle now), rivalX, rivalZ, waiting (your serve, ball at rest) }
-- Returns the paddle position for this frame.
function Player:step(now, dt, view)
    local side = view.side
    dt = clamp(dt, 0.001, 0.05)
    if not self.hand then self.hand = { u = view.u, d = view.d, vu = 0, vd = 0, au = 0, ad = 0 } end
    local hand = self.hand
    local event = track(self.tracker, now, view.x, view.y, view.z, side)
    self:watchRival(now, view)
    local samples = self.tracker.samples
    local last, previous = samples[#samples], samples[#samples - 1]
    local moving = previous and now - last.t < 0.1 and abs(last.z - previous.z) > 0.01
    local toward = moving and side * (last.z - previous.z) > 0
    local resting = isServeSpot(-side, view.y, view.z) and not moving
    self.restFrames = resting and (self.restFrames or 0) + 1 or 0
    local phase = self.phase

    if view.waiting then
        if phase ~= "serve" then
            self:setPhase("serve", now)
            self.serve, self.stroke, self.relax, self.rally = nil, nil, nil, 0
        end
    elseif phase == "serve" then
        if self.serve and self.serve.stage == "swing" then
            self:setPhase("sent", now)
            self.sent = { style = Brain.DRIVE, name = "serve", serve = self.serve.pick, lane = 3 }
            self.flight, self.landed, self.serving, self.ownBounce, self.rally = {}, nil, true, false, 1
            self.event("hit", { serving = true, serve = self.serve.pick, name = self.serve.spec.name })
        else
            self:setPhase("idle", now)
        end
        self.serve = nil
    elseif self.restFrames >= 3 then
        if phase ~= "receive" then
            self:setPhase("receive", now)
            self.stroke, self.relax, self.rally = nil, nil, 0
            self.nextMoveAt = now + 0.15 + self.random() * 0.6
            -- stay and wave where the last point left you; only come in when a serve to the far side would be out of reach
            self.receiveU = clamp(hand.u, -3.2, 3.2) + self:gauss() * 0.3
        end
    elseif toward and phase ~= "incoming" then
        local speed = side * (last.z - previous.z) / max(1e-3, last.t - previous.t)
        local live = phase == "receive" or phase == "idle" or (phase == "sent" and not (abs(last.z) < 1.5 and speed < 9))
            -- called it over too early (lag): it came back off their paddle
            or (phase == "over" and now - self.since < 1 and speed > 5 and last.y > COURT.surface + 0.2 and side * last.z < -3
                and abs(side * last.z + COURT.back - (self.rival.d or 0)) < 5)
        if live and last.y > COURT.surface - 0.1 then
            self.guessU, self.guessSure = self:guess(last.x, last.z, side)
            self.rally = (phase == "receive") and 1 or self.rally + 1
            self:setPhase("incoming", now)
            self.hitAt = now
            self.reactAt = now + clamp(self.reaction + self:gauss() * self.reactionSpread, 0.08, 0.5)
            self.picked, self.style, self.lane, self.stroke, self.swung, self.relax, self.turn = false, nil, nil, nil, false, nil, nil
            self.outSeen, self.noticeAt = nil, nil
        end
    elseif phase == "incoming" and moving and not toward then
        if abs(side * view.z - (COURT.back - hand.d)) < 5 then
            self:setPhase("sent", now)
            -- with lag the swing is long over when the ball is seen coming off the paddle
            local style = self.style or Brain.BLOCK
            self.sent = self.stroke or { style = style, name = self.swung and STYLES[style].name or "touch", lane = self.lane or 3 }
            self.flight, self.landed, self.serving = {}, nil, false
            self.rally = self.rally + 1
            self:remember(self.sent.lane, self.sent.style)
            self.event("hit", { stroke = self.sent, name = self.sent.name })
        else
            self:setPhase("idle", now)
        end
    end

    phase = self.phase
    if phase == "serve" then
        self:serveStep(now, side)
    elseif phase == "incoming" then
        -- remember where this rival likes to play
        if event == "bounce" and self.tracker.bouncedMine and not self.noted then
            self.noted = true
            self.habitU = self.habitU * 0.8 + clamp(side * view.x, -5, 5) * 0.2
        end
        local past = side * view.z - (COURT.back - hand.d)
        -- mid-swing the paddle is ahead of the ball, so only judge once the swing is over
        if (past > 2.2 and not self.stroke and now - (self.swungAt or 0) > 0.12) or view.y < COURT.surface - 0.5 then
            self:endPoint(now, self.tracker.bouncedMine and "missed" or "rival out")
            self:relaxStep(now, side)
        else
            self:incomingStep(now, side, view)
        end
    elseif phase == "sent" then
        self:watchOwnShot(now, side, event, toward)
        if self.phase == "over" then self:relaxStep(now, side) else self:recoverStep(now, side) end
    elseif phase == "over" then
        if now - (last and last.t or now) > 4 then self:setPhase("idle", now) end
        self:relaxStep(now, side)
    else -- waiting for their serve, or nothing going on
        local bu, bd = self:bob(now, 1)
        if phase == "receive" and now >= (self.nextMoveAt or 0) then
            self.goalU, self.goalD, self.goalTime = (self.receiveU or 0) + bu * 1.4, 0.7 + bd * 1.3, 0.9
        else
            self.homeU = self.homeU or hand.u
            self.restU, self.restD = self.restU or hand.u, self.restD or hand.d
            if phase == "idle" then self.homeU = self.homeU + (clamp(self.homeU, -2.5, 2.5) - self.homeU) * min(1, dt) end
            self.goalU, self.goalD, self.goalTime = (phase == "idle" and self.homeU or self.restU) + bu, clamp(self.restD, -1, 1.5) + bd, 0.8
        end
    end
    if self.phase ~= "idle" then self.homeU = nil end
    if self.phase ~= "idle" and self.phase ~= "receive" then self.restU, self.restD = nil, nil end
    if self.phase ~= "incoming" then self.noted = false end
    if self.phase ~= "over" then self.relax = nil end

    local stroke = self.stroke
    if stroke then
        local t = now + dt - stroke.at
        if t > stroke.follow then
            -- swing finished: the follow-through keeps rolling into the next movement
            self.stroke, self.swung, self.swungAt = nil, true, now
            self.goalU, self.goalD = hand.u + hand.vu * 0.03, hand.d
        else
            local rest = self.rest
            local left = stroke.at - now
            reach(rest, 0, 0, max(0.07, left - (stroke.gesture and stroke.swing or max(stroke.swing, SETTLED))), dt, 400, max(0.07, left - stroke.swing))
            local ou, od = strokeOffset(stroke, t)
            local u, d = stroke.u + ou + rest.u, clamp(stroke.d + od + rest.d, -3.5, COURT.depth - 0.5)
            hand.vu, hand.vd = (u - hand.u) / dt, (d - hand.d) / dt
            hand.au, hand.ad = 0, 0
            hand.u, hand.d = u, d
            self.striking = true
            return u, d, true
        end
    end
    if self.striking then
        -- the last swing frame is fast; let the arm brake instead of stopping dead
        self.striking = false
        local v = sqrt(hand.vu * hand.vu + hand.vd * hand.vd)
        if v > 25 then hand.vu, hand.vd = hand.vu * 25 / v, hand.vd * 25 / v end
    end
    reach(hand, self.goalU or hand.u, clamp(self.goalD or hand.d, -3, 6), self.goalTime or 0.5, dt, self.speed, self.goalTimeD)
    self.goalTimeD = nil
    return hand.u, hand.d, false
end

Brain.track, Brain.fitState, Brain.planContact, Brain.newTracker, Brain.judge, Brain.clamp = track, fitState, planContact, newTracker, judge, clamp
--@brain-end

-- trained by self-play
local BUILT_IN = { inputs = 22, info = {best="round 1 s10",name="best"}, weights = {
0.27746,0.11746,0.10314,0.14478,-0.4941,0.27293,0.070982,-0.078417,-0.074073,-0.16036,-0.15173,-0.091652,-0.45048,-0.12852,-0.73783,0.29311,0.50487,-0.34088,-0.21788,-0.31585,0.17781,-0.16204,-0.080884,0.093862,
0.041499,-0.07444,0.45369,-0.83137,-0.19147,-0.13407,0.12636,-0.29118,0.18305,-0.15479,0.37006,0.0024514,-0.0024713,0.045198,0.087465,0.049997,-0.23109,-0.14203,-0.1349,0.19815,0.25437,-0.68992,-0.0083837,-0.3347,
0.23368,0.03404,0.25514,0.2906,-0.10673,-0.064568,0.024605,0.028362,-0.33674,-0.35213,-0.28289,0.11344,0.39267,0.075118,-0.46506,-0.35228,-0.20215,-0.0027959,-0.38909,0.29419,-0.14944,0.32922,-0.34185,0.21964,
0.50798,-0.051611,-0.052322,0.3733,0.029498,-0.094415,-0.10719,0.17904,-0.23514,0.33722,0.19891,0.17108,-0.10009,-0.2521,0.6908,-0.057735,-0.084421,-0.3742,0.25853,0.014494,-0.075141,-0.22183,-0.58547,-0.4158,
0.028292,-0.34141,-0.23544,-0.24005,-0.36695,0.088169,-0.49643,0.074666,0.027171,0.12335,-0.38414,-0.34678,-0.19636,0.29592,-0.24759,0.0013754,-0.054669,0.28349,-0.53046,0.098144,-0.071987,0.17708,-0.20086,-0.15281,
0.23648,-0.21234,0.44373,-0.009672,0.18231,-0.10165,0.27158,0.052944,-0.25456,0.3331,-0.2894,-0.099979,-0.41543,-0.23212,0.40552,0.072079,-0.30367,0.38983,-0.3224,-0.17179,-0.40106,-0.45504,-0.32508,-0.049875,
-0.23903,0.13815,-0.812,0.15986,0.19646,0.15894,-0.08482,-0.088324,-0.088006,-0.17508,-0.28486,0.09271,0.11831,0.034344,-0.18865,0.22884,-0.068601,-0.77919,0.1402,0.20238,-0.14495,-0.16699,-0.34211,-0.24334,
-0.63179,0.23794,0.57314,0.11145,-0.20462,-0.57634,-0.12131,0.046773,0.011168,-0.22791,-0.48441,0.32074,0.13463,0.10747,-0.13796,0.14763,-0.13494,-0.16902,-0.09069,0.21867,-0.11379,-0.19992,-0.71999,0.38729,
0.16757,0.056978,0.24902,-0.37165,0.15874,0.056663,0.12093,-0.18046,-0.1182,-0.4432,-0.13772,0.046652,-0.36743,0.18225,0.097047,0.16474,-0.4085,0.051118,0.48199,0.29583,0.64144,-0.45307,0.034845,-0.13368,
0.08188,0.40806,0.11129,0.2448,-0.11269,0.23674,-0.16664,-0.15173,-0.81907,-0.41857,-0.38019,0.32949,-0.066784,-0.14072,-0.13638,0.11636,-0.10412,0.036496,0.10013,-0.13678,0.026766,0.24569,-0.041439,0.23245,
-0.10558,-0.030413,0.77148,0.36137,-0.10364,0.31887,0.028819,-0.38487,0.30164,-0.63146,-0.077985,0.28639,-0.087459,0.22947,-0.22164,0.11784,0.48651,-0.24421,-0.11449,-0.29472,0.28065,0.26187,0.02734,-0.074388,
-0.51064,0.21625,0.29905,-0.26752,-0.22447,0.25639,-0.3874,-0.1742,0.21518,-0.010668,0.006917,0.078535,-0.22193,0.12599,-0.22304,-0.083037,-0.1304,0.02125,0.016552,-0.058315,-0.73672,0.035469,-0.1449,-0.74749,
0.047977,-0.30484,0.45099,-0.13162,0.11934,0.027942,-0.4648,0.087546,-0.10605,-0.0010768,0.59225,-0.22372,-0.42985,0.061295,0.091043,-0.35965,-0.062811,-0.28318,0.34725,-0.21358,0.2998,-0.32565,-0.35998,-0.42115,
-0.20075,0.16846,0.13742,-0.11659,0.16951,-0.040397,0.152,-0.028967,-0.46158,-0.061778,0.40486,-0.22074,0.027928,-0.33188,0.11342,-0.38904,-0.16529,-0.060371,-0.17955,0.38684,-0.10707,0.2273,-0.40081,0.040545,
-0.17769,-0.25077,0.16793,-0.080341,-0.28703,-0.10038,0.39306,-0.55418,-1.0784,-0.10949,0.44451,0.11563,0.021514,-0.25534,-0.15481,0.15914,0.13652,-0.1626,-0.34172,0.61026,0.15887,-0.12811,-0.3275,0.29653,
-0.11126,0.27482,-0.27621,-0.23698,-0.51966,-0.26829,-0.80834,-0.023513,0.11721,-0.062941,-0.21851,-0.66924,-0.050046,-0.054115,-0.27124,-0.067423,0.05304,0.064191,-0.097599,0.60602,0.076738,0.27372,0.27348,0.018555,
-0.023554,-0.13647,0.28539,-0.05415,0.92585,0.1969,-0.075618,0.087896,-0.0072823,0.54656,-0.072309,0.21491,-0.59257,-0.5511,-0.31579,0.11619,0.51,0.44221,-0.68895,0.27239,-0.12318,-0.057791,-0.13112,0.46119,
-0.1884,-0.048708,0.6149,-0.042081,0.079434,0.30456,-0.29528,-0.13041,-0.2666,0.088122,0.054806,-0.12535,-0.23427,0.29591,-0.051298,0.1911,0.21672,-0.057567,0.55718,-0.093533,-0.066791,-0.21428,-0.29737,0.20995,
-0.638,-0.16772,-0.017233,-0.030083,-0.20768,0.20602,-0.12902,0.021899,0.10833,0.078545,-0.040528,0.24834,-0.49487,0.51443,0.08864,-0.36107,-0.51285,-0.053137,-0.21026,0.16434,0.67686,-0.32086,0.4957,0.087799,
-0.38772,0.32038,0.66217,0.13071,-0.014559,0.29418,-0.22733,-0.035394,-0.10609,0.27653,-0.16336,0.087739,-0.078829,-0.14804,-0.18005,-0.037688,-0.065515,-0.01072,-0.45801,-0.013398,-0.84931,-0.18185,0.046258,-0.23153,
0.21025,-0.35629,-0.28569,0.24716,-0.33909,-0.041133,0.34168,-0.27277,0.0010545,-0.051563,-0.36786,0.30449,-0.085332,-0.028951,-0.30762,-0.11837,0.28202,-0.13257,0.52385,0.053969,-0.66418,-0.0126,0.16948,0.71405,
-0.18887,0.19007,0.17347,0.19687,-0.10445,0.32561,0.33498,-0.13327,-0.36146,0.39428,-0.13595,-0.041377,-0.4023,0.028728,-0.76976,-0.32689,-0.032723,0.027311,-0.33492,-0.081617,0.029485,-0.19649,0.22555,0.24734,
0.19211,0.43029,0.27481,0.061868,0.28567,0.42899,0.028981,0.098006,-0.045391,0.12937,-0.14655,0.046676,-0.06504,0.30705,-0.030003,0.55764,0.20934,0.2205,-0.024562,0.045019,-0.067815,0.27409,-0.22176,-0.59468,
-0.20629,0.32132,0.46807,0.23186,-0.10703,0.092612,0.28413,0.037558,0.22315,-0.024119,-0.5117,-0.11002,-0.33258,0.50969,0.030599,0.42366,-0.27852,0.1546,-0.048439,0.01958,-0.0053799,-0.072574,0.19922,0.64301,
-0.066776,-0.041156,0.087361,-0.0030388,-0.23079,0.20656,0.32349,0.13537,-0.45437,0.28562,-1.0086,-0.010572,0.19165,0.10628,-0.25208,-0.36031,0.22545,-0.33364,0.18676,-0.37894,0.14704,-0.13967,0.21369,-0.36873,
-0.02256,0.4843,-0.072629,-0.12817,0.058595,0.04153,-0.50213,-0.053931,-0.47459,0.053839,0.2963,-0.24704,-0.097258,-0.26827,-0.3469,0.089009,-0.046086,-0.40705,-0.081589,0.59618,0.45374,0.066211,0.3237,0.34891,
0.0070689,0.12206,0.19843,-0.0084389,-0.50857,-0.20146,-0.51547,0.052906,-0.64156,-0.039274,0.056319,0.19499,-0.090202,0.44256,-0.31488,0.59887,0.13596,0.41627,-0.17777,-0.076889,0.48526,-0.28594,-0.11571,0.26831,
-0.10502,0.12969,-0.28223,0.078702,-0.87042,0.023658,0.14856,-0.24259,0.21623,-0.30328,0.28609,-0.27864,0.11212,0.17214,0.25383,0.040953,0.25708,-0.27461,-0.057488,-0.37587,-0.21942,0.15129,0.19343,-0.033081,
0.31751,-0.18964,0.10012,0.11072,0.075058,-0.09163,-0.17295,0.075278,0.20696,0.046406,-0.10673,0.31665,-0.34104,0.29686,-0.27659,-0.17728,-0.80495,-0.3137,0.026776,-0.5933,0.079171,0.39421,-0.09721,-0.074914,
-0.16021,-0.012466,0.30378,0.30125,0.0067181,-0.043038,-0.28271,0.095654,-0.052895,0.23665,-0.15644,-0.12528,0.017903,-0.072531,0.076023,0.0068932,-0.0051579,-0.10114,-0.23827,0.079381,0.0052559,-0.20357,-0.51256,-0.019928,
-0.019547,-0.016342,-0.094254,0.063546,0.10692,0.17507,0.24055,0.16351,0.26373,0.057231,0.040396,-0.023273,0.1868,0.10219,0.16553,0.011442,-0.021777,-0.36759,-0.91479,0.48473,-0.19959,0.36359,0.1515,0.17728,
-0.022816,0.0045064,0.31731,0.27553,0.25232,-0.28643,-0.35581,0.35096,0.01221,0.061348,-0.14822,0.26778,0.45806,0.015236,-0.091167,-0.013985,-0.019898,-0.37596,-0.13587,-0.79689,-0.56191,0.53984,-0.013382,-0.034561,
0.14824,-0.25845,0.25042,-0.0090791,0.32852,0.16167,0.34992,0.72756,0.31372,-0.40585,-0.38278,-0.63006,0.37938,0.55756,-0.010456,0.11849,0.13284,0.22167,0.57722,0.29648,-0.094134,0.56193,-0.011811,-0.10647,
-0.080379,0.5811,0.21838,0.056837,-0.0090574,-0.066666,0.050258,-0.18949,-0.22998,-0.019439,-0.24523,0.046066,-0.28613,-0.08912,-0.050739,0.16462,-0.046803,0.0084951,-0.2991,-0.44128,0.45307,-0.27313,-0.074623,-0.3947,
-0.050239,0.61856,0.069795,-0.071651,-0.16162,0.47056,0.65353,-0.13354,0.22228,0.15405,-0.277,-0.12229,0.42627,0.045212,-0.29495,-0.29137,-0.38365,-0.31824,-0.060691,0.1053,-0.041673,0.52652,0.42582,0.14288,
-0.52037,-0.16969,-0.099541,-0.65486,0.37573,-0.33157,-0.4761,-0.070561,-0.16977,0.58076,0.8684,0.081632,0.10734,0.26729,0.57741,0.086903,0.21363,0.31042,0.014091,-0.30735,0.15198,-0.071683,0.055458,-0.13544,
-0.24867,0.21212,-0.64636,-0.16999,0.07578,-0.74385,0.058389,0.11217,-0.13814,-0.13338,-0.26805,0.26345,0.21649,-0.21077,-0.31679,-0.079708,-0.42359,0.026881,0.16229,0.30972,-0.046448,0.041968,0.33368,-0.37906,
0.093941,0.07472,-0.14069,-0.52352,0.12416,-0.26864,-0.12646,0.2413,0.11536,0.088101,-0.24733,-0.11117,-0.44273,0.25961,-0.067443,0.54421,0.19944,0.11146,0.14359,-0.17423,-0.209,-0.027011,-0.35235,0.39403,
-0.18302,0.32651,0.1631,-0.50615,-0.13485,-0.15183,-0.27922,-0.32997,0.55969,-0.36708,-0.017715,-0.11192,-0.74067,-0.081707,-0.054566,0.44883,0.32408,-0.32905,-0.20374,0.24397,-0.07437,0.24234,0.058024,0.48542,
-0.031984,0.40313,0.013064,0.21226,0.3035,-0.19808,0.37667,-0.28843,-0.17517,0.41645,0.29252,-0.0063107,0.13334,-0.20472,-0.55459,-0.57275,0.20988,-0.19529,0.25762,-0.2906,-0.29969,0.31098,-0.13437,0.24276,
-0.11468,-0.096314,0.18526,0.23992,-0.21735,-0.52264,-0.45254,-0.20487,-0.15242,0.32745,-0.34551,0.33003,-0.099851,-0.086411,0.013708,-0.51197,-0.041467,0.07685,-0.024618,-0.049425,-0.049117,-0.27425,-0.053002,-0.32378,
-0.11667,0.065575,-0.069386,0.01246,0.080033,-0.13608,0.19119,-1.2547,0.26466,-0.14909,-0.74256,0.29407,0.13109,0.2001,-0.073075,0.38861,-0.3696,-0.48957,-0.12962,0.49525,0.05717,-0.047996,-0.4453,0.58729,
-0.40278,0.085564,-0.7649,0.1188,0.26276,0.29507,-0.32046,-0.14905,-0.040403,-0.32455,0.27842,-0.53433,-0.20017,0.64863,0.38678,0.32745,0.22115,-0.18607,0.36258,-0.071105,0.59377,-0.32311,0.37972,0.79614,
0.31842,-0.10688,0.11619,0.25228,0.28208,-0.14008,0.1556,0.43451,0.39015,-0.27514,0.27843,0.078562,-0.55705,0.33196,-0.53258,0.42966,0.57054,0.43125,0.59,0.44234,0.35732,0.23766,-0.10713,0.085333,
0.87433,-0.072731,0.14918,-0.065569,-0.064446,-0.077146,-0.1444,-0.4449,0.50818,0.056995,-0.086245,0.28637,-0.65355,-0.14482,-0.29012,0.054657,0.047134,-0.34382,-0.16434,-0.079493,0.05373,0.13786,-0.43406,0.4414,
0.14701,-0.26046,0.28834,0.2875,0.03523,-0.057471,0.33635,-0.078136,-0.16938,-0.064064,0.10761,0.37169,-0.44526,0.41441,-0.60418,0.20407,-0.044478,-0.33076,-0.026974,0.41876,-0.41794,-0.072737,0.088097,0.41091,
-0.051897,-0.030749,-0.35313,-0.054215,0.040967,0.0090619,-0.69281,-0.25208,0.23898,-0.039149,0.37986,-0.17634,0.1042,0.33385,0.2236,0.233,0.00039657,0.25813,-0.1327,-0.42297,-0.10958,-0.19916,-0.22727,-0.12402,
0.11517,0.047371,-0.17053,0.31529,0.10819,-0.18613,-0.17608,0.1588,0.029084,-0.20605,-0.40039,-0.089795,-0.42238,-0.047565,0.14937,0.28929,0.12216,-0.23199,-0.56279,0.2865,0.1493,-0.23854,-0.27153,0.036765,
0.44376,-1.1868,0.24256,0.56283,0.026776,0.24378,-0.015919,-0.11576,0.3077,-0.20077,0.27777,-0.059435,-0.086182,0.50582,0.78443,-0.0010821,-0.18832,0.28527,0.0037225,0.33945,0.062661,-0.34783,-0.16463,-0.30341,
-0.40982,0.05652,-0.021053,-0.54344,-0.17662,0.021892,-0.57066,-0.43092,-0.17478,-0.29865,0.26164,-0.082768,0.2506,-0.038955,0.034026,0.094924,-0.47,-0.034913,0.78766,0.27091,0.17806,0.35128,0.34644,-0.11708,
0.10713,-0.64466,-0.017253,0.32536,-0.026761,-0.39269,0.39999,-0.26244,-0.36367,0.013288,0.013489,0.88997,-0.58036,-0.13782,-0.1178,0.13408,-0.32176,-0.049408,-0.47257,-0.23268,0.15546,0.041817,0.044354,0.47919,
-0.064913,-0.1839,-0.16606,0.50628,0.1266,-0.49145,0.10064,0.025676,-0.33539,-0.32121,-0.11514,-0.068575,0.49566,0.25742,0.50296,-0.37867,-0.25432,-0.22651,-0.54959,-0.49254,-0.44342,0.037088,0.2898,0.11431,
-0.93238,-0.13812,-0.025776,-0.21105,-0.21688,0.077537,-0.38937,-0.50299,-0.23047,0.38223,0.38207,-0.037411,-0.12185,-0.25093,-0.10951,-0.36645,-0.50487,0.16465,0.31953,0.01731,0.093386,-0.43086,0.60107,0.31848,
0.13826,0.39674,-0.11403,-0.4164,-0.10381,-0.47607,-0.03242,-0.032361,-0.093618,-0.10034,-0.15068,-0.28638,-0.046558,-0.25382,0.082139,-0.15471,-0.059297,-0.11316,-0.39529,0.098305,0.15297,-0.19851,0.00096672,-0.38771,
-0.15816,0.035469,-0.095053,-0.17704,0.31255,0.073034,0.40166,0.76138,-0.27847,-0.081225,-0.050252,-0.13767,0.39846,0.14827,-0.20749,-0.12241,0.46062,-0.1659,0.26388,0.040668,0.11879,0.11402,-0.21452,-0.036851,
0.032346,0.36977,0.21433,-0.078528,0.28343,-0.17113,0.34935,0.19379,0.16669,0.36069,-0.13322,-0.13427,0.12705,0.049548,-0.36722,-0.31987,-0.21213,0.078595,0.046416,-0.1479,-0.35692,-0.27254,-0.48718,-0.37751,
0.28471,0.25314,-0.14365,0.0063391,-0.26057,-0.3928,0.30114,0.25712,-0.1229,0.14788,-0.63552,0.27622,-0.066723,-0.11599,-0.29353,0.15637,-0.31719,0.22362,0.026271,0.16792,0.14351,0.54739,-0.03776,0.27711,
0.81693,0.093025,-0.0041056,-0.57175,0.35265,0.12765,0.89027,-0.082462,0.11956,0.18747,-0.09045,0.21482,-0.08496,0.053617,0.23409,0.2406,0.42989,0.43188,-0.063043,-0.53321,0.29083,-0.17445,0.10127,0.71475,
0.06153,0.092296,-0.0018968,0.17578,0.27711,0.066726,-0.073749,-0.10987,-0.029793,-0.14587,-0.14676,-0.29348,-0.0046717,0.027528,-0.51376,0.36007,0.66737,-0.039401,-0.0041831,0.20693,-0.044095,-0.47842,0.1799,0.49959,
0.46954,-0.19616,-0.10922,-0.095786,-0.055189,-0.39849,0.012692,0.58774,0.41831,-0.40162,-0.21401,0.26773,-0.27923,0.79352,-0.63172,0.21434,-0.31468,0.31608,0.52133,0.31828,0.11547,0.70464,-0.3867,0.084795,
0.096736,-0.069294,0.42938,0.19051,-0.35843,0.67426,0.54094,-0.014217,0.47693,-0.21839,0.045467,-0.31423,0.13716,0.3438,-0.059112,0.23705,0.19081,0.044739,0.17739,-0.3119,0.31635,0.24701,0.0096185,-0.15499,
-0.07115,-0.18866,0.25279,-0.22052,-0.022874,0.079433,0.093265,0.12306,0.33807,-0.049446,-0.10662,0.34797,0.14238,-0.22911,-0.0085839,0.18966,0.031923,-0.75575,0.082286,0.3684,0.032117,-0.66687,-0.059053,-0.11668,
0.43551,-0.095827,-0.22232,0.41104,-0.071934,0.83254,0.02382,0.7458,0.42267,0.27569,0.65096,0.07512,0.42131,0.61651,0.0054322,0.10792,0.019409,-0.096208,0.1295,0.096223,0.13542,0.082689,-0.16911,-0.11802,
0.062431,-0.03295,0.037797,-0.093986,0.2674,-0.59193,-0.4227,0.11393,-0.0025917,0.12139,-0.30145,0.46869,-0.021621,-0.059822,-0.088551,0.16923,-0.069646,-0.42553,-0.025668,-0.27963,0.0087912,0.17224,0.0075102,0.36613,
0.25616,-0.10472,0.27608,0.54839,0.22076,-0.047868,-0.18612,0.035319,-0.04553,0.035094,-0.034122,0.098332,-0.3618,0.038432,-0.10667,0.037892,-0.38826,-0.37039,-0.2604,-0.3885,0.045695,0.018364,-0.30346,0.27628,
-0.093985,-0.10139,0.26305,0.0035025,0.12873,-0.089655,0.02072,0.013266,0.042391,0.04064,-0.16186,0.064863,-0.33528,-0.25256,-0.12513,-0.22762,-0.32159,0.26021,0.061535,-0.082946,0.10758,-0.19972,-0.304,0.033023,
-0.05371,0.19655,0.080654,-0.1428,0.096927,-0.1299,-0.13926,-0.11622,-0.11061,0.22038,-0.15105,0.10084,-0.20371,0.17798,-0.10958,0.19789,0.1515,0.37949,0.27134,0.36663,0.022832,-0.052082,0.15898,0.16987,
-0.16074,-0.048104,-0.38982,-0.2792,-0.15594,-0.079783,-0.11978,-0.087389,0.2206,0.088736,-0.10167,0.07743,0.010995,-0.26581,0.13402,-0.09535,0.26638,0.21411,0.28255,0.61364,0.18426,0.30027,0.027131,-0.52983,
-0.0077267,0.077644,-0.0067976,-0.32143,0.15728,-0.12564,-0.043911,0.18697,-0.0086542,0.052722,-0.10116,0.11012,0.35666,0.020547,0.10073,0.031242,0.090707,0.099331,0.11813,0.11365,0.078428,-0.040204,0.49823,-0.46703,
-0.20744,-0.30681,0.40611,0.16134,-0.40772,0.05379,1.0963,0.20788,0.31736,-0.14814,0.016271,-0.016503,-0.32277,-0.6632,-0.29833,0.062746,-0.0037869,0.2406,1.0404,0.41127,0.77236,0.43324,-0.32364,-0.26385,
-0.27301,-0.2641,-0.33444,0.17876,-0.30518,0.30728,-0.42618,-0.20118,0.24658,-0.28769,0.2396,0.23803,0.13426,-0.032237,-0.29278,0.28724,-0.29014,0.29383,-0.054628,0.21803,-0.11816,-0.36919,-0.09677,-0.053731,
-0.056534,0.12701,0.13502,0.22804,0.4375,-0.3772,-0.12894,-0.1973,-0.14695,-0.077443,0.19749,0.29116,-0.15538,0.49123,-0.25926,0.13538,-0.16571,-0.12319,-0.50872,-0.32168,-0.79586,0.092702,-0.25911,0.52501,
0.36974,0.38594,-0.13057,-0.24841,0.066399,0.20932,-0.18037,0.27583,-0.010031,0.41903,-0.34435,-0.35553,0.22373,0.10794,0.53281,-0.32433,0.31654,-0.13774,0.02579,-0.35157,0.4591,-0.79896,0.13076,0.55252,
0.68041,0.13646,0.015707,-0.40074,0.5611,-0.86564,-0.36629,0.13443,-0.68919,0.38085,-0.28274,-0.33962,-0.37844,0.37072,0.20728,-0.31806,0.27116,-0.57468,-0.56313,-0.046416,-0.46422,0.48339,-0.079909,-0.038359,
-0.19597,0.49239,0.6508,0.15394,0.017933,1.1589,-0.3996,0.026974,0.25697,0.1188,-0.36749,-0.34228,0.83097,-0.0060957,0.10979,-0.36875,0.41416,-0.12473,-0.60461,0.019218,-0.55001,0,0,0,
0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,-0.018716,-0.28036,-0.13629,
0.3126,0.32791,0.36783,-20,0.031744,0.098511,-0.037392,0.033157,-0.15115,0.048496,-0.020597,0.0023731,-0.088617,-0.15559,0.090732,-0.10527,0.030697,0.040579,-0.11973,-0.12805,-0.014961,0.08634,0.20655,-0.10213,
-0.0026287,-0.078088,0.15552,-0.10133,-0.1223,-0.086784,0.13122,-0.1291,0.042084,0.048009,-0.06116,0.067414,0.013883,0.041982,-0.008112,-0.0105,0.17569,-0.017053,-0.13714,-0.0070845,-0.17917,-0.093596,0.13722,-0.092777,
0.28262,0.1443,0.038904,-0.11874,0.016044,0.035468,-0.13956,0.10219,0.023707,0.054263,0.048421,-0.18274,0.016975,0.193,-0.022013,0.11863,-0.065159,-0.22047,0.093356,-0.041791,0.087292,-0.080562,-0.38503,0.33078,
-0.16097,0.029057,-0.073701,0.23484,0.047766,0.021961,0.085945,-0.064475,0.16841,-0.4595,-0.31626,-0.33345,-0.0046092,0.38195,-0.062378,-0.12932,0.069015,-0.38673,0.23825,-0.81674,0.8665,1.1228,-0.038242,0.033736,
-1.1265,1.0454,-1.1059,0.46743,-0.17331,0.054272,-0.42012,0.013165,0.11903,-0.44907,-0.21428,-0.33056,-0.017243,0.38868,-0.020487,-0.12789,-0.0069014,-0.29808,0.19641,-0.74856,0.82895,0.99485,-0.089483,0.020455,
-1.0147,1.0766,-1.0807,0.43611,-0.14188,0.082313,-0.31472,-0.018706,0.12686,-0.44566,-0.24102,-0.34857,0.047737,0.47503,-0.053268,-0.14581,0.012681,-0.26132,0.18862,-0.71751,0.77831,0.87202,-0.082523,-0.011174,
-0.92786,0.92806,-0.98672,0.41803,-0.16427,0.11568,-0.31735,-0.062986,0.16235,-0.51537,-0.26001,-0.34216,-0.0572,0.45305,-0.093241,-0.12068,0.091293,-0.4036,0.22289,-0.91537,0.95831,1.12,-0.06961,0.069539,
-1.1629,1.122,-1.1971,0.38175,-0.24865,0.018426,-0.4171,-0.079739,0.147,-0.515,-0.28058,-0.32314,-0.04128,0.38185,-0.074185,-0.11342,0.094272,-0.41725,0.20015,-0.96326,0.95537,1.1361,-0.077937,0.046642,
-1.2115,1.1431,-1.2477,0.38067,-0.21798,0.026875,-0.44799,-0.035844,0.17057,-0.51727,-0.24839,-0.37343,-0.043207,0.39138,-0.055073,-0.098745,0.046718,-0.41941,0.18273,-0.90299,0.90567,1.0623,-0.071007,0.028406,
-1.1305,1.1316,-1.2044,0.3731,-0.24267,0.039371,-0.38812,-0.084335,0.16571,-0.48219,-0.30892,-0.29653,0.047814,0.40764,-0.13562,-0.11593,0.040645,-0.317,0.2263,-0.82715,0.83406,1.0347,-0.020651,0.038212,
-1.0022,1.0096,-1.1446,0.44755,-0.14255,0.086977,-0.385,0.16417,-0.23259,0.74191,0.43164,0.66161,0.064301,-0.42339,0.20261,0.315,-0.35338,0.0031578,-0.39403,0.86551,-0.91277,-0.93794,0.43157,0.38173,
1.0806,-1.147,1.0887,-0.41544,-0.16507,-0.24916,-0.01601,-1.3229,-1.2477,-1.1166,-1.4276,-1.4241,-1.404,-1.2648,1.4423,0.089861,0.04547,-0.044084,0.080936,0.097453,0.39006,0.03868,-0.098897,0.17171,
0.0058311,0.25557,0.083618,0.27214,-0.20973,-0.40999,0.10116,-0.13005,-0.12437,-0.12398,0.38232,0.17263,-0.048435,0.093274,-0.21562,0.016306,0.033134,0.0094925,0.12019,0.082901,0.4236,0.084238,-0.097302,0.22099,
-0.0046138,0.25998,0.18439,0.32401,-0.44302,-0.40361,0.060429,-0.077009,-0.29639,-0.39416,0.45919,0.12574,-0.12025,0.24053,-0.22902,0.031096,-0.063889,0.034262,0.16499,-0.0063182,0.36644,0.096424,-0.013901,0.28548,
-0.056896,0.22425,0.19723,0.25855,-0.45917,-0.33854,-0.076603,-0.15485,-0.23128,-0.33821,0.41349,0.17088,-0.15283,0.23821,-0.26581,0.15979,-0.0034982,0.071433,0.12463,0.17662,0.26055,0.11368,-0.141,0.41333,
-0.027057,0.27873,0.0888,0.35467,-0.75507,-0.73232,0.11597,-0.21127,0.14448,-0.55067,0.54039,0.17628,-0.089996,0.40025,-0.22545,0.40896,0.43864,0.4706,0.14282
} }

---------------------------------------------------------------- in the game
-- every message also goes to gk_session.txt in the Matcha workspace, so matches can be reviewed later
local LOG_FILE, consolePrint = "gk_session.txt", print
pcall(function() if not isfile(LOG_FILE) then writefile(LOG_FILE, "") end end)
local function print(...)
    consolePrint(...)
    local parts = {}
    for i = 1, select("#", ...) do parts[#parts + 1] = tostring((select(i, ...))) end
    pcall(function() appendfile(LOG_FILE, os.date("%H:%M:%S") .. " " .. table.concat(parts, " ") .. "\n") end)
end

if _G.SkidAssist then _G.SkidAssist.stop() end

local CONFIG = {
    keyToggle = 0x51, keyUnload = 0x23, calibrationPixels = 40,
    modelFile = "gk_model.lua", -- a newer checkpoint in the Matcha workspace is used instead of the built-in one
    showLabels = true,
}

local Players = game:GetService("Players")
local RunService = game:GetService("RunService")
local workspaceRef = game:GetService("Workspace")
local localPlayer = Players.LocalPlayer

local scene = { sensitivity = 100 }
local running, enabled, keyWasDown, connection = true, _G.SkidEnabled == true, false, nil
local player, model, modelName = nil, nil, "untrained"
local cursor = { u = nil, d = nil, calmAt = 0 } -- where the moves sent so far have put the paddle
local pending, remainderX, remainderY = {}, 0, 0
local stats = { hits = 0, misses = 0, rivalOut = 0, errors = 0, dumps = 0, rushed = 0, changed = 0, reads = 0, readError = 0, retries = 0, inCourt = false }
local tallies = _G.SkidTallies3 or {}
_G.SkidTallies3 = tallies
local flight = nil -- your shot currently in the air
local frames = {}
local released = { on = false, sent = 0, since = 0 } -- is the game still listening to the mouse?
local pause = { why = "starting" }
local calibration = _G.SkidCalibration3 or { x = nil, y = nil, latency = 0.02 }
local probe = { phase = 1, at = 0, u = 0, d = 0, lastU = 0, lastD = 0, steadyAt = 0, seenAt = nil, attempts = 0 }

local function newText(size, y)
    local text = Drawing.new("Text")
    text.Size, text.Center, text.Outline, text.Visible = size, true, true, false
    text.Position = Vector2.new(960, y)
    return text
end
local label, banner = newText(20, 60), newText(38, 120)

---------------------------------------------------------------- trained model

-- turns the flat list of numbers from training into the tables Brain.forward reads
local function unpackModel(data)
    if type(data) ~= "table" or data.inputs ~= Brain.INPUTS or type(data.weights) ~= "table" then return nil, "not a model file" end
    local flat, at, result, width = data.weights, 0, {}, Brain.INPUTS
    local function take(rows, cols)
        local w, b = {}, {}
        for i = 1, rows * cols do w[i] = flat[at + i] end
        at = at + rows * cols
        for i = 1, rows do b[i] = flat[at + i] end
        at = at + rows
        return { w = w, b = b }
    end
    for layer = 1, #Brain.HIDDEN do
        result[layer] = take(Brain.HIDDEN[layer], width)
        width = Brain.HIDDEN[layer]
    end
    for _, head in ipairs(Brain.HEAD_ORDER) do result[head] = take(Brain.HEADS[head], width) end
    if at ~= #flat then return nil, "model has " .. #flat .. " numbers, expected " .. at end
    for i = 1, at do
        if type(flat[i]) ~= "number" or flat[i] ~= flat[i] then return nil, "model is damaged" end
    end
    return result
end

-- "trained" = the checkpoint built into this script, "untrained" = habits only, anything else = a file name
local function chooseModel(name)
    if name == "untrained" then
        model, modelName = nil, name
    else
        local data, problem = BUILT_IN, nil
        if name ~= "trained" then
            -- Matcha drops what a loaded chunk returns, so the model is handed over through _G
            local ok, result = pcall(function()
                local text = readfile(name):gsub("return ", "_G.SkidModelData = ", 1)
                loadstring(text)()
                return _G.SkidModelData
            end)
            _G.SkidModelData = nil
            if ok then data = result else data, problem = nil, tostring(result) end
        end
        local ready, why = nil, problem
        if data then ready, why = unpackModel(data) end
        if not ready then
            print("[assist] could not use model " .. tostring(name) .. ": " .. tostring(why))
            if name ~= "trained" then return chooseModel("trained") end
            return chooseModel("untrained")
        end
        model, modelName = ready, name
    end
    player = nil
    print("[assist] playing with model: " .. modelName)
end

---------------------------------------------------------------- labels and log

local NAMES = {
    hook = { "HOOK SHOT", 255, 90, 220 }, snake = { "SNAKE SHOT", 90, 255, 140 }, power = { "POWER", 255, 140, 60 },
    drop = { "DROP SHOT", 120, 200, 255 }, ["fake smash"] = { "FAKE SMASH", 255, 205, 70 },
}

local function show(text, r, g, b)
    if not CONFIG.showLabels then return end
    banner.Text, banner.Color = text, Color3.fromRGB(r, g, b)
    stats.bannerAt = tick()
end

local function tallyOf(name)
    tallies[name] = tallies[name] or { landed = 0, out = 0, net = 0 }
    return tallies[name]
end

local function dumpMiss()
    if stats.dumps >= 30 then return end
    stats.dumps = stats.dumps + 1
    pcall(writefile, "gk_miss_" .. stats.dumps .. ".txt", "t,bx,by,bz,u,d,goalU,goalD,phase,style\n" .. table.concat(frames, "\n"))
end

-- how the last shot flew, from the positions seen on the way
local function flightReport()
    local points, curve, speed = flight.points, 0, 0
    if #points >= 6 then
        local _, _, ax = fitAxis(points, "x", -25, 25)
        curve = ax or 0
    end
    if #points >= 4 then
        local a, c = points[1], points[4]
        speed = sqrt((c.x - a.x) ^ 2 + (c.y - a.y) ^ 2 + (c.z - a.z) ^ 2) / max(0.001, c.t - a.t)
    end
    return string.format("curve=%.1f speed=%.0f", curve, speed)
end

local function closeFlight(verdict, x, z)
    if not flight then return end
    local tally = tallyOf(flight.name)
    tally[verdict] = (tally[verdict] or 0) + 1
    print(string.format("[assist] SHOT %s %s from=%.1f x=%.1f depth=%.1f %s", flight.name, verdict, flight.from, x or 0, math.abs(z or 0), flightReport()))
    flight = nil
end

local function onEvent(name, data)
    if name == "hit" then
        local shot = data.serving and "serve " .. tostring(data.name) or data.name
        flight = { name = shot, points = {}, from = cursor.u or 0 }
        if not data.serving then stats.hits = stats.hits + 1 end
        local look = NAMES[shot]
        if look and (shot ~= "power" and shot ~= "drop" or not stats.bannerAt) then show(look[1], look[2], look[3], look[4]) end
        if data.serving then
            local spec = Brain.SERVES[data.serve]
            if spec.trick then show("TRICK SERVE: " .. string.upper(spec.name), 255, 220, 80) else show("FAST SERVE", 255, 140, 60) end
        end
    elseif name == "landed" then
        closeFlight("landed", data.x, data.z)
    elseif name == "over" then
        if data.why == "out" or data.why == "net" then closeFlight(data.why)
        elseif data.why == "missed" then
            stats.misses = stats.misses + 1
            dumpMiss()
        elseif data.why == "rival out" then stats.rivalOut = stats.rivalOut + 1 end
        flight = nil
        print(string.format("[assist] POINT OVER %s | hits=%d misses=%d rival out=%d", data.why, stats.hits, stats.misses, stats.rivalOut))
    elseif name == "read" then
        stats.reads, stats.readError = stats.reads + 1, stats.readError + math.abs(data.guess - data.actual)
    elseif name == "rushed" or name == "changed" then
        stats[name] = stats[name] + 1
    elseif name == "serve" then
        print("[assist] my serve: " .. data.name)
    elseif name == "serveRetry" then
        stats.retries = stats.retries + 1
        print("[assist] serve did not leave, try " .. tostring(data.tries))
        if data.tries == 4 then notify("Paddle assist", "Serve by hand", 3) end
    end
end

-- a shot type that keeps failing in this session is rested; drive and push always stay
local function newPlayer()
    local made
    made = Brain.new({ model = model, event = onEvent, decide = function(head, input, mask, nudge)
        if head == "style" and mask then
            for i = 1, #mask do
                local tally = tallies[Brain.STYLES[i].name]
                if tally and i ~= Brain.DRIVE and i ~= Brain.PUSH then
                    local bad = tally.out + tally.net
                    if bad >= 3 and bad > 0.25 * (bad + tally.landed) then mask[i] = false end
                end
            end
        end
        return (Brain.choose(model, head, input, mask, nudge, math.random))
    end })
    return made
end

local function stop()
    if not running then return end
    running = false
    if connection then connection:Disconnect() end
    label:Remove()
    banner:Remove()
    _G.SkidAssist = nil
    print("[assist] unloaded")
end

task.spawn(function()
    while running do
        local court = workspaceRef:FindFirstChild("CourtVisuals")
        local a = court and court:FindFirstChild("Raket A")
        local b = court and court:FindFirstChild("Raket B")
        scene.ball = court and court:FindFirstChild("Top")
        scene.paddleA = a and a:FindFirstChild("Vuru\197\159 merkezi")
        scene.paddleB = b and b:FindFirstChild("Vuru\197\159 merkezi")
        scene.camera = workspaceRef.CurrentCamera
        local value = localPlayer:GetAttribute("PointerSensitivity")
        scene.sensitivity = type(value) == "number" and math.floor(clamp(value, 50, 150) / 10 + 0.5) * 10 or 100
        task.wait(0.5)
    end
end)

---------------------------------------------------------------- mouse

-- send paddle movement (units) through the mouse
local function move(du, dd, k, now)
    local exactX = du / (k * calibration.x) + remainderX
    local exactY = -dd / (k * COURT.pointerDepthGain * calibration.y) + remainderY
    local px = exactX >= 0 and math.floor(exactX) or math.ceil(exactX)
    local py = exactY >= 0 and math.floor(exactY) or math.ceil(exactY)
    remainderX, remainderY = exactX - px, exactY - py
    if px ~= 0 or py ~= 0 then
        mousemoverel(px, py)
        pending[#pending + 1] = { t = now, du = px * k * calibration.x, dd = -py * k * COURT.pointerDepthGain * calibration.y }
    end
end

-- where the paddle will be once moves still in flight land
local function estimate(u, d, now)
    while pending[1] and now - pending[1].t > calibration.latency do table.remove(pending, 1) end
    for i = 1, #pending do u, d = u + pending[i].du, d + pending[i].dd end
    return u, d
end

-- measures pixels-to-paddle scale on both axes and the input delay
local function calibrate(now, u, d, k, quiet)
    local p = probe
    local px = CONFIG.calibrationPixels
    local steps = { { px, 0 }, { -px, 0 }, { 0, -px }, { 0, px } }
    if p.at == 0 then
        if p.attempts >= 8 then return end
        if abs(u - p.lastU) > 0.02 or abs(d - p.lastD) > 0.02 then p.lastU, p.lastD, p.steadyAt = u, d, now end
        if not quiet or now - p.steadyAt < 0.3 then return end
        p.u, p.d, p.at, p.seenAt = u, d, now, nil
        mousemoverel(steps[p.phase][1], steps[p.phase][2])
        return
    end
    if not p.seenAt and (abs(u - p.u) > 0.05 or abs(d - p.d) > 0.05) then p.seenAt = now end
    if now - p.at < 0.15 then return end
    local horizontal = p.phase <= 2
    local moved = horizontal and (u - p.u) or (d - p.d)
    local way = (p.phase == 1 or p.phase == 3) and 1 or -1
    local expected = px * k * (horizontal and 1 or COURT.pointerDepthGain)
    local scale = way * moved / expected
    local started = p.at
    p.at, p.steadyAt = 0, now
    -- the return nudge of each axis must agree with the outward one, or your hand moved the mouse
    local partner = (p.phase == 2 and p[1]) or (p.phase == 4 and p[3]) or nil
    local agrees = not partner or abs(scale - partner) < 0.08 * partner
    if p.phase == 4 and agrees then
        local xScale = (p[1] + p[2]) / 2
        agrees = abs((p[3] + scale) / 2 - xScale) < 0.2 * xScale
        if not agrees then p.phase = 1 end
    end
    if scale > 0.1 and scale < 4 and agrees then
        p[p.phase] = scale
        -- positions refresh only every 18 ms here, so the quickest of the four answers is closest to the truth
        if p.seenAt then p.delay = min(p.delay or 1, p.seenAt - started) end
        p.phase = p.phase + 1
    else
        p.attempts = p.attempts + 1
        print(string.format("[assist] calibration step %d rejected (%.3f)", p.phase, scale))
        p.phase = horizontal and 1 or 3
    end
    if p.phase == 5 then
        calibration.x, calibration.y = (p[1] + p[2]) / 2, (p[3] + p[4]) / 2
        calibration.latency = clamp(p.delay or 0.01, 0.004, 0.04)
        _G.SkidCalibration3 = calibration
        print(string.format("[assist] calibrated x=%.3f y=%.3f delay=%.0fms", calibration.x, calibration.y, calibration.latency * 1000))
        notify("Paddle assist", "Calibrated", 3)
    end
end

---------------------------------------------------------------- every frame

local function rest(why)
    pause.why = why
    label.Visible, banner.Visible = false, false
end

local function frame(dt)
    if iskeypressed(CONFIG.keyUnload) then stop() return end
    local ball, camera = scene.ball, scene.camera
    if not ball or not camera then rest("ball not found") return end
    if not isrbxactive() then rest("Roblox window not in focus") return end

    local down = iskeypressed(CONFIG.keyToggle)
    if down and not keyWasDown then
        enabled = not enabled
        _G.SkidEnabled = enabled
        player = nil
        probe.attempts, probe.at = 0, 0
        notify("Paddle assist", enabled and "ON" or "OFF", 2)
        print("[assist] toggled " .. (enabled and "ON" or "OFF"))
    end
    keyWasDown = down

    local camPos = camera.Position
    local depthZ = abs(camPos.Z)
    stats.inCourt = abs(camPos.X) < 0.5 and depthZ > 23 and depthZ < 30 and camPos.Y > 10.5 and camPos.Y < 16
    if not stats.inCourt then
        rest(string.format("camera away from the court (%.1f %.1f %.1f)", camPos.X, camPos.Y, camPos.Z))
        player = nil
        return
    end
    local now = tick()
    local size = camera.ViewportSize
    label.Visible = true
    label.Position = Vector2.new(size.X * 0.5, 60)
    label.Text = not enabled and "ASSIST OFF [Q]" or not calibration.x and "ASSIST ON - calibrating"
        or "ASSIST ON [Q]  " .. modelName .. (player and (player.mood > 0 and "  fast" or player.mood < 0 and "  slow") or "")
    label.Color = enabled and Color3.fromRGB(90, 255, 120) or Color3.fromRGB(255, 110, 110)
    banner.Visible = enabled and stats.bannerAt ~= nil and now - stats.bannerAt < 1.1
    banner.Position = Vector2.new(size.X * 0.5, 120)
    if not banner.Visible then stats.bannerAt = nil end

    local side = camPos.Z > 0 and 1 or -1
    local paddle = side == 1 and scene.paddleA or scene.paddleB
    local rival = side == 1 and scene.paddleB or scene.paddleA
    if not paddle or not rival then pause.why = "paddle not found" return end

    local b, p, r = ball.Position, paddle.Position, rival.Position
    local u, d = side * p.X, COURT.back - side * p.Z
    local k = 11.3 / max(1, min(size.X * 0.62, size.Y * 0.58)) * scene.sensitivity / 100

    if not calibration.x then
        if enabled then
            -- any moment without a ball coming at you will do
            if scene.lastX ~= b.X or scene.lastZ ~= b.Z then
                if scene.lastZ and side * (b.Z - scene.lastZ) > 0 then scene.comingAt = now end
                scene.lastX, scene.lastZ = b.X, b.Z
            end
            calibrate(now, u, d, k, now - (scene.comingAt or 0) > 0.1)
        end
        pause.why = "calibrating"
        return
    end
    if not enabled then player, pending, cursor.u = nil, {}, nil return end

    -- The drawn paddle trails a fast move, so while moving fast the moves already sent count.
    local seenU, seenD = estimate(u, d, now)
    if not player then
        player = newPlayer()
        cursor.u, cursor.d, flight = seenU, seenD, nil
    elseif now - cursor.calmAt > 0.08 then
        local offU, offD = seenU - cursor.u, seenD - cursor.d
        if abs(offU) > 0.6 or abs(offD) > 0.6 then
            -- the game moved the paddle, or your hand moved the mouse: carry on from there
            if player.hand and not player.stroke then
                player.hand.u, player.hand.d = player.hand.u + offU, player.hand.d + offD
            end
            cursor.u, cursor.d = seenU, seenD
        else
            cursor.u, cursor.d = cursor.u + offU * 0.15, cursor.d + offD * 0.15
        end
    end

    -- a move takes the measured delay to arrive, training counts on one frame
    player.lead = clamp(calibration.latency - dt, 0, 0.03)
    -- After the last point (or with a menu open) the game lets go of the mouse: the paddle stops following.
    -- Then leave the cursor alone until a ball is waiting to be served.
    local idle = player.phase == "over" or player.phase == "idle"
    if not idle or abs(u - (released.u or 99)) + abs(d - (released.d or 99)) > 0.03 then
        released.u, released.d, released.sent, released.since = u, d, 0, now
    elseif not released.on and released.sent > 1.5 and now - released.since > 0.35 then
        released.on = true
        print("[assist] the game released the mouse: waiting for the next serve")
    end
    if released.on then
        if Brain.isServeSpot(1, b.Y, b.Z) or Brain.isServeSpot(-1, b.Y, b.Z) then
            released.on, released.u = false, nil
        else
            player, pending, pause.why = nil, {}, "mouse released by the game"
            return
        end
    end

    local goalU, goalD = player:step(now, dt, {
        side = side, x = b.X, y = b.Y, z = b.Z, u = seenU, d = seenD, rivalX = r.X, rivalZ = r.Z,
        -- the ball is drawn see-through while it waits to be served
        waiting = Brain.isServeSpot(side, b.Y, b.Z) and ball.Transparency > 0.3,
    })
    pause.why = player.phase .. (player.style and " " .. Brain.STYLES[player.style].name or "")

    if flight then
        local points = flight.points
        local newest = points[#points]
        if not newest or newest.x ~= b.X or newest.z ~= b.Z then points[#points + 1] = { t = now, x = b.X, y = b.Y, z = b.Z } end
    end
    frames[#frames + 1] = string.format("%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%s,%s", now % 1000, b.X, b.Y, b.Z, u, d, goalU, goalD,
        player.phase, tostring(player.style))
    if #frames > 240 then table.remove(frames, 1) end

    local du, dd = goalU - cursor.u, goalD - cursor.d
    if sqrt(du * du + dd * dd) > 15 * max(dt, 0.004) then cursor.calmAt = now end
    move(du, dd, k, now)
    released.sent = (released.sent or 0) + abs(du) + abs(dd)
    cursor.u, cursor.d = goalU, goalD
end

-- logs every stretch where the paddle stood still for more than 0.6 s, and why
local function watchPause(dt)
    local camera = scene.camera
    local paddle = camera and (camera.Position.Z > 0 and scene.paddleA or scene.paddleB)
    if not enabled or not paddle then pause.since = nil return end
    local now, p = tick(), paddle.Position
    if dt > 0.25 then print(string.format("[assist] HITCH game froze for %.2fs", dt)) end
    if not pause.since then pause.since, pause.x, pause.z, pause.first = now, p.X, p.Z, pause.why return end
    if abs(p.X - pause.x) + abs(p.Z - pause.z) < 0.1 then
        if pause.why ~= pause.last then
            pause.last = pause.why
            if now - pause.since > 0.05 then pause.first = pause.first .. " > " .. pause.why end
        end
        return
    end
    if now - pause.since > 0.6 then
        print(string.format("[assist] PAUSE %.1fs: %s", now - pause.since, pause.first:sub(1, 200)))
        if player and (stats.pauses or 0) < 10 then
            stats.pauses = (stats.pauses or 0) + 1
            pcall(writefile, "gk_pause_" .. stats.pauses .. ".txt", "t,bx,by,bz,u,d,goalU,goalD,phase,style\n" .. table.concat(frames, "\n"))
        end
    end
    pause.since, pause.x, pause.z, pause.first, pause.last = now, p.X, p.Z, pause.why, pause.why
end

local newer = false
pcall(function() newer = isfile(CONFIG.modelFile) end)
chooseModel(_G.SkidModel or (newer and CONFIG.modelFile) or "trained")

connection = RunService.RenderStepped:Connect(function(dt)
    if not running then return end
    local ok, err = pcall(frame, dt)
    if not ok then
        stats.errors = stats.errors + 1
        if stats.errors <= 3 then print("[assist] error:", tostring(err)) end
        if stats.errors >= 30 then stop() end
    end
    if running then pcall(watchPause, dt) end
end)

_G.SkidAssist = {
    stop = stop,
    -- _G.SkidAssist.model("trained"), ("untrained") or ("gk_model.lua")
    model = function(name)
        chooseModel(name)
        _G.SkidModel = modelName
    end,
    status = function()
        print(string.format("[assist] on=%s model=%s inCourt=%s cal=%s/%s delay=%.0fms hits=%d misses=%d rivalOut=%d rushed=%d changed=%d serveRetries=%d errors=%d readError=%.2f of %d",
            tostring(enabled), modelName, tostring(stats.inCourt), tostring(calibration.x), tostring(calibration.y), calibration.latency * 1000,
            stats.hits, stats.misses, stats.rivalOut, stats.rushed, stats.changed, stats.retries, stats.errors, stats.readError / max(1, stats.reads), stats.reads))
        for name, tally in pairs(tallies) do
            print(string.format("[assist] tally %s: landed=%d out=%d net=%d", name, tally.landed, tally.out, tally.net))
        end
    end,
}
print("[assist] v3.2 loaded, " .. (enabled and "ON" or "OFF") .. ". Press Q to toggle")
