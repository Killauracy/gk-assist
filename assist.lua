-- Vesper V2.0: GeceKortu paddle assist (place 98104790311419).
-- Q: on/off. F1: newest version, F2: the one before. End: unload. Moves only your mouse; writes no game memory.
-- After each match it sends ball and paddle positions, the score, shot counts and your opponent's in-game name
-- to the developer. Nothing that identifies you is sent. See README.md.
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
        tr.samples, tr.prior, previous, tr.bouncedMine, tr.way = samples, nil, nil, false, nil
    end
    -- Which way the ball travels is remembered apart from the samples: a jump in the drawn ball near a paddle
    -- can look like a bounce and clear them just before the hit, and the turn must still be noticed.
    local turned = false
    if abs(z - last.z) > 0.01 then
        local way = z > last.z and 1 or -1
        turned = tr.way ~= nil and way ~= tr.way
        tr.way = way
    end
    local event = nil
    if tr.held or abs(x - last.x) + abs(z - last.z) > 5 or t - last.t > 0.12 then
        local before, motion, bounced = tr.held or fitState(tr), nil, false
        if before then motion, bounced = resumes(before, t, x, y, z, side) end
        event = motion and "gap" or "jump"
        tr.samples, tr.prior, tr.held, tr.way = { point }, motion, nil, nil
        tr.bouncedMine = motion ~= nil and (tr.bouncedMine or bounced)
    elseif turned then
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

---------------------------------------------------------------- movement learned from recorded play

-- Between hits the paddle can move the way its owner does: a small network, copied from recordings of their
-- play (train/motion.luau), picks the paddle speed 20 times a second.
local MOTION_STEP = 0.05
local MOTION_U = { -90, -50, -32, -20, -11, -4, 0, 4, 11, 20, 32, 50, 90 }
local MOTION_D = { -70, -38, -20, -9, -3, 0, 3, 9, 20, 38, 70 }
local MOTION_SIZES = { 23, 64, 64, 24 }
local function wiggles(w) return #w == 7256 end -- yesterday's movement (7192 numbers) has no serve wiggle

local function motionForward(w, x)
    MOTION_SIZES[1] = wiggles(w) and 23 or 22
    local at = 0
    for l = 2, #MOTION_SIZES do
        local rows, cols, out = MOTION_SIZES[l], MOTION_SIZES[l - 1], {}
        local bias = at + rows * cols
        for j = 1, rows do
            local sum, base = w[bias + j], at + (j - 1) * cols
            for i = 1, cols do sum = sum + w[base + i] * x[i] end
            out[j] = l == #MOTION_SIZES and sum or math.tanh(sum)
        end
        at, x = bias + rows, out
    end
    return x
end
Brain.motionForward = motionForward

local function nearest(bins, v)
    local best = 1
    for i = 2, #bins do if abs(v - bins[i]) < abs(v - bins[best]) then best = i end end
    return bins[best]
end

local function draw(out, first, bins, roll)
    local top, total, p = -math.huge, 0, {}
    for j = 1, #bins do top = max(top, out[first + j - 1]) end
    for j = 1, #bins do p[j] = math.exp(out[first + j - 1] - top) total = total + p[j] end
    local mark = roll * total
    for j = 1, #bins do
        mark = mark - p[j]
        if mark <= 0 then return bins[j] end
    end
    return bins[#bins]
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
        model = options.model, motion = options.motion, random = random, event = options.event or function() end,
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
    self.wonAt = nil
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
    self.wonPoint = why == "winner" or why == "rival out"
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
    -- A won point is only called once the ball has stayed gone: with lag the game draws it flying on past their
    -- paddle until their hit arrives, and then it comes back.
    if self.wonAt then
        if now - self.wonAt > 0.25 then self:endPoint(now, "winner") end
        return
    end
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
        if self.landed then self.wonAt, self.whyFrom = now, "second bounce" return end
        self.landed = { x = list[n - 1].x, z = list[n - 1].z }
        self.event("landed", { x = list[n - 1].x, z = list[n - 1].z, stroke = self.sent, serving = self.serving })
        self.flight = { p }
    elseif verdict == "out" then
        self.whyFrom = "ball below table"
        if self.landed then self.wonAt = now else self:endPoint(now, abs(p.z) < 1 and "net" or "out") end
    elseif toward and abs(p.z) < 1.5 and p.y < COURT.surface + 1.3 then
        self:endPoint(now, "net")
    elseif -side * p.z > 14 then
        self.whyFrom = "far past them"
        if self.landed then self.wonAt = now else self:endPoint(now, "out") end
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
            goAt = now + (self.motion and wiggles(self.motion) and 0.8 or 0.55) + self.random() * (self.mood > 0 and (self.motion and wiggles(self.motion) and 0.6 or 0.5) or 1.1), tries = 0, stage = "settle",
            peak = spec.peak * (1 + self:gauss() * 0.04),
        }
        if spec.fake then s.fakeU = s.spot + sign(turn) * (1.5 + self.random()) end
        self.serve = s
        self.event("serve", { pick = pick, name = spec.name, trick = spec.trick })
    end
    -- move around like the recorded player first, then settle at the serving spot
    if s.stage == "settle" and self.motion and wiggles(self.motion) and s.tries == 0 and s.goAt - now > (s.fakeU and 0.55 or 0.42) then
        self.wiggle = true
    elseif s.stage == "settle" then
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

-- kind: 0 after a point, 1 waiting for their serve, 2 the ball on its way to them, 3 before your own serve
function Player:mimic(kind, now, dt, view)
    local hand, m, side = self.hand, self.mimicking, view.side
    if not m or m.kind ~= kind then
        local vu, vd = nearest(MOTION_U, hand.vu), nearest(MOTION_D, hand.vd)
        m = { kind = kind, began = now, next = now, vu = vu, vd = vd, past = {} }
        for k = 1, 6 do m.past[k] = { vu, vd } end
        self.mimicking = m
    end
    if now >= m.next then
        m.next = max(m.next + MOTION_STEP, now + MOTION_STEP * 0.5)
        local x = {}
        for k = 1, 6 do x[#x + 1], x[#x + 2] = m.past[k][1] / 30, m.past[k][2] / 30 end
        local age = now - m.began + (kind == 0 and self.wonPoint and 0.25 or 0)
        x[#x + 1], x[#x + 2] = hand.u / 5, hand.d / 5
        x[#x + 1], x[#x + 2], x[#x + 3] = kind == 0 and 1 or 0, kind == 1 and 1 or 0, kind == 2 and 1 or 0
        if wiggles(self.motion) then x[#x + 1] = kind == 3 and 1 or 0 end
        x[#x + 1] = self.wonPoint and 1 or -1
        x[#x + 1], x[#x + 2] = min(age, 8) / 4, math.exp(-2 * age)
        x[#x + 1], x[#x + 2] = kind == 2 and side * view.x / 5 or 0, kind == 2 and side * view.z / 10 or 0
        local out = motionForward(self.motion, x)
        m.vu, m.vd = draw(out, 1, MOTION_U, self.random()), draw(out, #MOTION_U + 1, MOTION_D, self.random())
        table.insert(m.past, 1, { m.vu, m.vd })
        m.past[7] = nil
    end
    local blend = min(1, dt / 0.025)
    hand.vu, hand.vd = hand.vu + (m.vu - hand.vu) * blend, hand.vd + (m.vd - hand.vd) * blend
    hand.au, hand.ad = 0, 0
    hand.u = clamp(hand.u + hand.vu * dt, -6.5, 6.5)
    -- The next serve appears 1.5 s after a point. A paddle still forward then launches the ball by itself, so ease
    -- back behind it before that.
    local reachable = 9.5
    if kind == 0 then reachable = 9.5 - 8.3 * smooth((now - m.began + (self.wonPoint and 0.25 or 0) - 0.65) / 0.45) end
    -- before your own serve the ball waits in front of the paddle: stay well behind it
    -- and slow down before that line, so no forward momentum carries into the serve spot
    if kind == 3 then
        reachable = 1
        hand.vd = min(hand.vd, max(0, (reachable - hand.d) * 8))
    end
    hand.d = clamp(hand.d + hand.vd * dt, -3.5, reachable)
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
            -- forward momentum would carry the paddle into the waiting ball
            hand.vd, hand.ad = min(hand.vd, 0), min(hand.ad, 0)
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
    local kind = nil
    local wiggle = self.wiggle
    self.wiggle = nil
    if self.motion then
        if wiggle then kind = 3
        elseif self.phase == "over" then kind = 0
        elseif self.phase == "receive" then kind = 1
        -- only until the ball is well into their half: after that it gets ready for the return
        elseif self.phase == "sent" and side * view.z > (self.readyFrom or -5) then kind = 2 end
    end
    if kind then
        self:mimic(kind, now, dt, view)
        return hand.u, hand.d, false
    end
    if self.mimicking then self.mimicking, self.goalTimeD = nil, nil end
    reach(hand, self.goalU or hand.u, clamp(self.goalD or hand.d, -3, 6), self.goalTime or 0.5, dt, self.speed, self.goalTimeD)
    self.goalTimeD = nil
    return hand.u, hand.d, false
end

Brain.track, Brain.fitState, Brain.planContact, Brain.newTracker, Brain.judge, Brain.clamp = track, fitState, planContact, newTracker, judge, clamp
--@brain-end

-- trained by self-play
local BUILT_IN = { inputs = 22, info = {best="s1",minutes=25,matches=32737,win=0.801}, weights = {
0.30459,0.15822,0.12534,0.16775,-0.49654,0.25622,0.097708,-0.046061,-0.065443,-0.18802,-0.13571,-0.08019,-0.44649,-0.17028,-0.79828,0.33699,0.47717,-0.33951,-0.25162,-0.30183,0.17058,-0.14638,-0.055866,0.015671,
-0.091304,-0.17741,0.29227,-0.75863,-0.32111,-0.19139,0.12907,-0.17889,0.2685,-0.15629,0.3738,-0.0039474,-0.076136,0.10086,0.016314,0.038476,-0.36549,-0.1814,-0.085557,0.064941,0.26363,-0.70925,-0.024256,-0.36517,
0.23785,0.055231,0.29591,0.25681,-0.11269,-0.064631,0.019806,0.056924,-0.34136,-0.34977,-0.26174,0.091177,0.38557,0.064206,-0.37382,-0.33623,-0.21084,-0.01725,-0.38839,0.3634,-0.073917,0.39307,-0.26078,0.18005,
0.51989,0.016822,-0.055049,0.33083,0.0019902,-0.079804,-0.1144,0.17998,-0.22389,0.31281,0.23304,0.16352,-0.028334,-0.22356,0.65445,0.01415,-0.1534,-0.40086,0.26507,0.0037041,-0.045247,-0.2211,-0.59669,-0.41767,
0.0047412,-0.33066,-0.24506,-0.25891,-0.31083,0.12953,-0.41908,0.07245,0.047184,0.16937,-0.38147,-0.3258,-0.18555,0.3029,-0.26026,0.014281,-0.069757,0.27983,-0.53751,0.064661,-0.048466,0.23813,-0.18606,-0.19499,
0.20214,-0.23158,0.41355,-0.019328,0.16557,-0.11825,0.27638,0.072445,-0.18392,0.32928,-0.288,-0.1124,-0.49761,-0.22342,0.39596,0.074507,-0.30967,0.33503,-0.28926,-0.17674,-0.40211,-0.49181,-0.35497,-0.095061,
-0.2366,0.13771,-0.83267,0.16281,0.17433,0.25264,-0.10822,-0.065248,-0.053874,-0.17742,-0.34384,0.12876,0.14794,0.064878,-0.1729,0.22187,-0.10522,-0.7381,0.14082,0.2417,-0.1421,-0.1827,-0.33818,-0.25185,
-0.64124,0.2637,0.58043,0.12382,-0.23564,-0.56859,-0.13084,0.072932,-0.0044039,-0.19513,-0.48311,0.33283,0.10687,0.058098,-0.077515,0.17607,-0.12575,-0.204,-0.10651,0.20707,-0.11733,-0.25023,-0.79127,0.43243,
0.12332,0.098094,0.21372,-0.36549,0.17169,0.054213,0.11282,-0.22103,-0.11158,-0.45259,-0.11376,0.079756,-0.36229,0.20294,0.10753,0.19531,-0.391,0.055129,0.47894,0.28662,0.66244,-0.4152,0.065058,-0.16723,
0.081044,0.35572,0.12264,0.25333,-0.10485,0.25705,-0.082926,-0.10575,-0.70299,-0.36972,-0.45685,0.41362,-0.057559,-0.11568,-0.15325,0.11163,-0.084468,0.060692,0.19082,-0.16336,0.10541,0.24407,0.10533,0.23452,
-0.092608,0.046172,0.85932,0.38042,-0.087053,0.33952,0.024039,-0.31806,0.24159,-0.63068,-0.073331,0.32263,-0.033389,0.25449,-0.21874,0.11058,0.48393,-0.24343,-0.094581,-0.35601,0.28006,0.25482,-0.0081649,-0.064189,
-0.64996,0.21307,0.30059,-0.25839,-0.22194,0.213,-0.35097,-0.16408,0.20848,-0.026113,0.002503,0.080902,-0.19638,0.12495,-0.19368,-0.072455,-0.12629,0.041805,-0.034304,-0.064114,-0.73211,0.042514,-0.11738,-0.7677,
0.073078,-0.31187,0.52056,-0.14838,0.17903,0.037183,-0.43533,0.052561,-0.13111,0.0094507,0.55265,-0.17291,-0.37172,0.052752,0.15528,-0.35825,0.082898,-0.27072,0.35458,-0.18554,0.30533,-0.28205,-0.25588,-0.34605,
-0.083293,0.11431,0.21488,-0.13595,0.17387,-0.091607,0.12673,-0.030121,-0.42429,-0.069362,0.47232,-0.20728,0.064132,-0.35516,0.17987,-0.39289,-0.19335,0.04108,-0.1941,0.42115,-0.10503,0.24418,-0.42725,-0.003172,
-0.16686,-0.20538,0.17778,-0.08197,-0.29006,-0.13221,0.38838,-0.60181,-1.1448,-0.06805,0.4143,0.13211,-0.027714,-0.24909,-0.14977,0.15576,0.13864,-0.15884,-0.34892,0.59942,0.14189,-0.11308,-0.35626,0.30957,
-0.13479,0.31727,-0.25011,-0.19886,-0.51248,-0.28603,-0.85181,-0.009977,0.080953,-0.065285,-0.26165,-0.62066,-0.039574,-0.066509,-0.30048,-0.057466,0.055669,0.072579,-0.07947,0.56878,0.15428,0.29264,0.28675,-0.031831,
-0.068282,-0.12793,0.26274,-0.074443,0.92286,0.18174,-0.079206,0.088207,-0.0041249,0.55189,-0.063316,0.22448,-0.67957,-0.58596,-0.36638,0.065319,0.49216,0.38067,-0.63294,0.24592,-0.14248,-0.092638,-0.18481,0.42029,
-0.22337,-0.033527,0.62148,-0.071386,0.051885,0.37829,-0.26893,-0.11276,-0.20463,0.046596,0.01256,-0.087452,-0.1618,0.35948,0.031843,0.12546,0.25523,-0.042431,0.52817,-0.17228,-0.12701,-0.25271,-0.27522,0.24623,
-0.57021,-0.18472,0.013083,0.032413,-0.16957,0.24981,-0.12521,0.09638,0.095868,0.078671,-0.051077,0.24505,-0.51687,0.48905,0.089732,-0.34169,-0.50187,-0.07754,-0.18968,0.15573,0.67867,-0.36165,0.44494,0.10463,
-0.40714,0.31732,0.60194,0.14151,-0.0064708,0.28325,-0.25684,-0.023266,-0.14023,0.26174,-0.22583,0.04987,-0.084093,-0.17044,-0.20308,-0.066027,-0.071251,-0.013848,-0.43886,-0.052861,-0.92909,-0.17123,-0.022244,-0.18039,
0.082865,-0.33248,-0.28489,0.21285,-0.40555,-0.060211,0.33548,-0.27383,0.012368,-0.050593,-0.36079,0.26528,-0.093114,-0.049596,-0.33903,-0.15234,0.30597,-0.091923,0.59909,0.038324,-0.63853,0.037565,0.19381,0.70744,
-0.15444,0.19171,0.16383,0.22729,-0.12317,0.33069,0.28122,-0.10912,-0.3885,0.32337,-0.15108,-0.041734,-0.37889,0.013315,-0.73531,-0.32122,-0.070113,0.030332,-0.39385,-0.040455,-0.089489,-0.19552,0.23243,0.22853,
0.21799,0.43162,0.23386,0.043644,0.23699,0.43066,0.017852,0.034544,-0.060374,0.14055,-0.15591,0.045789,-0.089781,0.33579,-0.037413,0.54779,0.18253,0.24414,-0.0017973,0.053444,-0.051452,0.23484,-0.26882,-0.65542,
-0.24497,0.26955,0.44722,0.21597,-0.087604,0.045456,0.25182,0.038334,0.20146,-0.0068549,-0.50397,-0.10373,-0.32008,0.47159,-0.0060146,0.45958,-0.29477,0.17619,-0.036635,-0.016503,0.0046932,-0.071263,0.19515,0.63575,
-0.08679,-0.040158,0.053864,0.0076877,-0.23614,0.22583,0.35414,0.17106,-0.44732,0.25687,-1.0653,-0.033493,0.15807,0.097525,-0.298,-0.33225,0.21386,-0.34418,0.21125,-0.39117,0.14622,-0.14905,0.21911,-0.31116,
-0.073666,0.45664,-0.081624,-0.071575,0.10106,0.063755,-0.50203,-0.043178,-0.44424,0.05167,0.30592,-0.25901,-0.05038,-0.26821,-0.32465,0.084322,-0.044014,-0.43802,-0.1363,0.55484,0.38298,0.057222,0.35068,0.2405,
-0.014055,0.10256,0.19054,-0.020936,-0.49064,-0.20891,-0.54756,0.0601,-0.7183,-0.0089007,-0.069729,0.22767,-0.089459,0.38961,-0.31049,0.65501,0.14454,0.44118,-0.19911,-0.081269,0.44656,-0.27425,-0.11838,0.27879,
-0.06064,0.14524,-0.27806,0.047359,-0.92713,0.01814,0.10318,-0.26785,0.17375,-0.29122,0.25613,-0.27482,0.13718,0.13633,0.22837,-0.0020381,0.25765,-0.23479,-0.15128,-0.3999,-0.22379,0.18985,0.21792,-0.010754,
0.27966,-0.15744,0.091595,0.09149,0.077917,-0.1096,-0.15531,0.062502,0.20063,0.020015,-0.09192,0.32163,-0.35785,0.29744,-0.31224,-0.19552,-0.83997,-0.29804,0.037303,-0.60499,0.062177,0.35927,-0.10157,-0.065829,
-0.1891,0.0059452,0.27046,0.34879,-0.014669,-0.042209,-0.25505,0.077175,-0.061112,0.21532,-0.20464,-0.1159,0.023038,-0.10971,0.071763,0.025131,-0.029186,-0.10223,-0.2497,0.10692,0.029095,-0.21728,-0.52314,-0.030115,
-0.046923,-0.015582,-0.14093,0.090103,0.13167,0.16475,0.26003,0.19013,0.23464,0.027943,0.032978,-0.056905,0.19672,0.10764,0.15452,0.00013635,-0.020352,-0.32764,-0.9477,0.48858,-0.16432,0.40324,0.17424,0.21823,
-0.016869,-0.013433,0.33581,0.20898,0.26275,-0.32093,-0.40894,0.4212,0.070695,0.074295,-0.11456,0.24346,0.42116,0.038097,-0.0533,0.046001,0.02503,-0.36206,-0.10726,-0.75622,-0.54151,0.56129,0.033914,-0.015109,
0.096226,-0.2534,0.23576,0.036977,0.30872,0.18324,0.3704,0.70629,0.30743,-0.41805,-0.35404,-0.69822,0.40551,0.59838,0.0034961,0.11064,0.092529,0.22448,0.58923,0.30935,-0.094304,0.55166,0.025646,-0.12519,
-0.10899,0.58865,0.18087,0.024046,0.012309,-0.039732,0.011549,-0.21543,-0.25328,-0.0055135,-0.25273,0.063435,-0.28124,-0.08293,-0.026501,0.15532,-0.055359,0.027066,-0.29278,-0.4564,0.46157,-0.26645,-0.075376,-0.39937,
-0.085955,0.64645,0.085537,-0.062954,-0.14185,0.46283,0.67254,-0.13042,0.2179,0.12905,-0.3137,-0.1478,0.40362,0.045027,-0.31403,-0.26471,-0.4003,-0.30858,-0.070776,0.14161,-0.0025499,0.55818,0.50079,0.14197,
-0.52125,-0.17009,-0.058586,-0.71212,0.3838,-0.30611,-0.47936,-0.058696,-0.19402,0.58283,0.87694,0.093399,0.11957,0.27792,0.60335,0.077737,0.2048,0.29573,-0.023986,-0.32896,0.12114,-0.055588,0.029408,-0.099509,
-0.23735,0.21938,-0.62903,-0.1357,0.10476,-0.74951,0.095136,0.13589,-0.14101,-0.15377,-0.28261,0.25812,0.1976,-0.1874,-0.31416,-0.088152,-0.43419,0.00018971,0.13208,0.36067,-0.067017,0.052834,0.33332,-0.40219,
0.067506,0.10721,-0.14003,-0.53493,0.11873,-0.25493,-0.14574,0.22033,0.18721,0.052474,-0.26256,-0.050522,-0.44845,0.2076,-0.082937,0.575,0.20118,0.073235,0.14139,-0.16116,-0.21281,-0.10578,-0.35957,0.40477,
-0.14735,0.34173,0.12176,-0.43049,-0.19605,-0.1222,-0.327,-0.29473,0.58604,-0.34991,0.025457,-0.073189,-0.70931,-0.016238,-0.1084,0.43574,0.36386,-0.292,-0.18661,0.23465,-0.07476,0.25861,0.020925,0.54548,
-0.034413,0.40936,-0.018451,0.18128,0.32141,-0.2366,0.30796,-0.25837,-0.10199,0.45378,0.33323,-0.055139,0.047488,-0.18664,-0.57213,-0.50901,0.2922,-0.16025,0.33483,-0.17657,-0.28238,0.32968,-0.061758,0.25936,
-0.10576,-0.077168,0.2161,0.22838,-0.23053,-0.53851,-0.49475,-0.14939,-0.15709,0.34874,-0.40371,0.35243,-0.063758,-0.099587,-0.010116,-0.50914,-0.028875,0.081888,0.019547,-0.10077,-0.081546,-0.26017,-0.093322,-0.33116,
-0.082201,0.091862,-0.025463,0.054338,0.05149,-0.12866,0.25689,-1.2278,0.29982,-0.13233,-0.74037,0.2541,0.1323,0.22492,-0.07949,0.39455,-0.33407,-0.49453,-0.11229,0.46768,0.055663,-0.10664,-0.46789,0.63465,
-0.36061,0.091955,-0.76075,0.1156,0.23137,0.30059,-0.32029,-0.11843,-0.013079,-0.30435,0.29742,-0.48648,-0.19608,0.63048,0.39582,0.35934,0.19062,-0.17543,0.34929,-0.049432,0.58935,-0.31971,0.38118,0.80421,
0.28467,-0.099782,0.076144,0.23509,0.29666,-0.14134,0.13427,0.43688,0.36997,-0.25087,0.2969,0.057086,-0.55138,0.32111,-0.52039,0.42081,0.59023,0.45231,0.59768,0.43548,0.37406,0.25441,-0.082683,0.0466,
0.91466,-0.052988,0.13222,-0.063281,-0.049921,-0.0624,-0.1261,-0.46094,0.50033,0.060031,-0.10543,0.30214,-0.73222,-0.16411,-0.31828,0.095683,0.0022817,-0.32313,-0.22426,-0.062096,0.085451,0.094983,-0.43577,0.45383,
0.17219,-0.30562,0.24527,0.28067,0.0099798,-0.065497,0.35623,-0.080217,-0.12437,-0.10388,0.1061,0.28097,-0.45241,0.39748,-0.63894,0.18949,-0.014619,-0.30956,0.025908,0.49973,-0.40767,-0.1103,0.11034,0.42388,
0.0053614,-0.082028,-0.37995,-0.07161,0.062277,0.044518,-0.68928,-0.22201,0.21874,-0.066447,0.39035,-0.16489,0.11176,0.30114,0.20798,0.26913,0.050597,0.2364,-0.17205,-0.38774,-0.10052,-0.20306,-0.2065,-0.10781,
0.098402,0.029225,-0.17207,0.3634,0.10775,-0.24625,-0.17033,0.18684,0.020317,-0.19995,-0.4466,-0.052892,-0.40079,-0.041837,0.13641,0.3116,0.11851,-0.2669,-0.57757,0.24745,0.13872,-0.2029,-0.28485,0.044761,
0.47327,-1.0264,0.27435,0.61712,0.0461,0.22582,-0.0038338,-0.16378,0.25371,-0.31247,0.14403,-0.0026202,-0.1404,0.44861,0.71541,0.039117,-0.32599,0.36718,-0.10752,0.44252,0.052842,-0.38025,-0.21425,-0.25288,
-0.3189,-0.072393,-0.12651,-0.44195,-0.12965,0.10912,-0.56096,-0.49045,-0.18696,-0.23095,0.25586,-0.10648,0.32266,-0.01382,0.073132,0.1609,-0.49754,0.068556,0.70431,0.26164,0.18295,0.34787,0.30805,-0.11868,
0.079548,-0.58014,0.063784,0.28476,-0.036265,-0.41866,0.37513,-0.29458,-0.27064,0.023575,-0.011941,0.90833,-0.66369,-0.19947,-0.034698,0.19029,-0.3259,-0.025968,-0.48978,-0.22663,0.14706,0.084801,0.04777,0.47544,
-0.054973,-0.15939,-0.14305,0.45877,0.13356,-0.50392,0.087391,0.06585,-0.30593,-0.29956,-0.092565,-0.0889,0.49708,0.2535,0.52492,-0.37798,-0.2439,-0.2447,-0.57734,-0.48686,-0.48075,0.03314,0.28983,0.12799,
-0.94375,-0.14632,0.01241,-0.19537,-0.20586,0.08234,-0.38513,-0.47931,-0.24505,0.41295,0.35624,-0.057586,-0.14823,-0.19492,-0.11763,-0.37218,-0.51807,0.17795,0.32762,0.028442,0.077083,-0.45876,0.58637,0.28449,
0.13998,0.40911,-0.14093,-0.41292,-0.1384,-0.50808,-0.026619,-0.061801,-0.14283,-0.134,-0.24505,-0.29305,-0.013086,-0.2107,0.082592,-0.052064,-0.13929,-0.19544,-0.38443,0.15205,0.18083,-0.20066,0.015343,-0.32407,
-0.22497,-0.032735,-0.19083,-0.12728,0.38727,0.10733,0.47621,0.66082,-0.366,-0.09012,-0.065708,-0.27892,0.41157,0.17914,-0.17244,-0.08445,0.46459,-0.19875,0.287,0.013921,0.061546,0.12001,-0.24705,-0.051941,
0.057246,0.35084,0.23207,-0.088995,0.288,-0.13187,0.36786,0.21463,0.17984,0.36178,-0.1492,-0.14362,0.1305,0.047197,-0.36475,-0.32904,-0.26055,0.083445,0.053276,-0.15085,-0.33345,-0.27465,-0.51292,-0.39945,
0.28819,0.21994,-0.16092,0.029382,-0.24097,-0.42084,0.30551,0.27012,-0.13126,0.10957,-0.63415,0.32192,-0.070585,-0.13225,-0.25289,0.1435,-0.32997,0.17868,-0.0039854,0.19944,0.16647,0.56165,-0.051337,0.2697,
0.78243,0.1012,0.004315,-0.60645,0.35957,0.15345,0.88151,-0.080778,0.087347,0.25474,-0.13257,0.25566,-0.078497,0.074072,0.24538,0.2145,0.41917,0.39346,-0.046716,-0.60245,0.29104,-0.17553,0.065872,0.75971,
0.063155,0.1163,-0.018731,0.1894,0.26631,0.0601,-0.015187,-0.082698,-0.02271,-0.16385,-0.16444,-0.27951,0.04023,0.057148,-0.50375,0.34108,0.61234,-0.066736,-0.072983,0.13902,-0.0084832,-0.46534,0.20894,0.47811,
0.47184,-0.22898,-0.020308,-0.11319,-0.0050715,-0.40669,0.035014,0.60879,0.45152,-0.44857,-0.19804,0.23703,-0.25144,0.85865,-0.52534,0.23865,-0.36599,0.33528,0.53054,0.28299,0.18246,0.67803,-0.40184,0.11433,
0.10548,-0.092136,0.43193,0.20611,-0.40022,0.65647,0.50664,-0.025604,0.51816,-0.27605,0.084852,-0.3387,0.13977,0.34177,-0.022746,0.25532,0.21488,0.026185,0.14681,-0.28569,0.30895,0.25465,0.0026381,-0.13481,
-0.1128,-0.17604,0.2509,-0.24612,0.04639,0.10922,0.048264,0.10922,0.28619,-0.036206,-0.17894,0.31328,0.13981,-0.23104,-0.017297,0.15762,-0.0045709,-0.73973,0.080373,0.39525,0.037865,-0.73489,-0.084661,-0.11423,
0.4002,-0.086608,-0.22623,0.38362,-0.0035826,0.83298,0.073868,0.77619,0.43927,0.23045,0.62629,0.028695,0.44217,0.62207,0.037965,0.1272,0.064281,-0.11635,0.13203,0.092218,0.15182,0.086348,-0.1031,-0.091853,
0.098913,-0.018048,0.063186,-0.10741,0.26,-0.58232,-0.39684,0.1273,0.0052618,0.14552,-0.30367,0.44821,-0.0015107,-0.10109,-0.12817,0.18725,-0.070961,-0.47015,-0.064709,-0.35038,-0.0053622,0.2021,0.052293,0.35047,
0.29886,-0.01206,0.32951,0.61005,0.26829,-0.092688,-0.20094,0.0436,-0.10186,0.026462,-0.044934,0.12411,-0.40367,0.12539,-0.13742,0.11113,-0.42389,-0.38339,-0.2777,-0.40709,0.037293,-0.012593,-0.3368,0.30846,
-0.12133,-0.14569,0.28994,-0.017862,0.13276,-0.066222,0.021574,-0.016184,0.062067,0.045044,-0.15272,0.053118,-0.35752,-0.29359,-0.13458,-0.25373,-0.32512,0.24342,0.026412,-0.1093,0.1042,-0.24291,-0.30392,0.030257,
-0.12683,0.1046,0.013797,-0.18036,0.035927,-0.03786,-0.025093,-0.064093,-0.05386,0.25222,-0.058515,-0.010505,-0.1708,0.088829,-0.066103,0.082242,0.099946,0.42302,0.32178,0.39857,0.024288,-0.06597,0.16341,0.2271,
-0.23185,-0.056676,-0.49063,-0.32199,-0.22167,-0.085447,-0.12476,-0.10741,0.28089,0.084694,-0.10016,0.079678,-0.02888,-0.31816,0.14826,-0.1448,0.33817,0.24994,0.29742,0.66893,0.20248,0.32928,0.010778,-0.59475,
0.071677,0.095539,0.028058,-0.30976,0.18784,-0.15072,-0.091853,0.18507,-0.061655,0.038812,-0.15049,0.15828,0.45351,0.074142,0.11355,0.09372,0.11468,0.095247,0.014091,0.11284,0.12025,-0.049757,0.50928,-0.45984,
-0.20597,-0.32223,0.41878,0.12148,-0.41205,0.069741,1.139,0.22953,0.30345,-0.12978,-0.00044043,-0.02799,-0.36122,-0.66544,-0.2696,0.033496,0.018272,0.22159,1.0757,0.41215,0.83109,0.43995,-0.31959,-0.26642,
-0.26995,-0.30429,-0.39395,0.11087,-0.31073,0.28771,-0.44522,-0.20581,0.2358,-0.30586,0.28507,0.26412,0.13099,-0.032419,-0.21655,0.32913,-0.3512,0.30679,-0.0099147,0.27359,-0.10748,-0.44709,-0.050667,-0.029455,
-0.044849,0.13772,0.17096,0.2497,0.44442,-0.43838,-0.082439,-0.23407,-0.1878,-0.073689,0.17233,0.30176,-0.22443,0.497,-0.3567,0.11495,-0.14079,-0.12364,-0.54101,-0.35024,-0.84702,0.10775,-0.29278,0.57537,
0.44254,0.4529,-0.075934,-0.26863,0.061837,0.21488,-0.2448,0.2742,-0.03166,0.45618,-0.44044,-0.42174,0.27867,0.18513,0.54375,-0.40264,0.39309,-0.15329,-0.080537,-0.37258,0.41237,-0.74276,0.10567,0.48076,
0.59406,0.10666,-0.086152,-0.3327,0.59375,-0.81185,-0.36378,0.15098,-0.62058,0.30901,-0.15678,-0.27478,-0.3444,0.30376,0.263,-0.19957,0.17429,-0.59413,-0.4803,-0.032195,-0.42118,0.43814,-0.031085,-0.087744,
-0.25661,0.43592,0.57534,0.16423,0.0047409,1.084,-0.34492,-9.2664e-05,0.23694,0.068617,-0.26931,-0.25473,0.78553,-0.037331,0.12126,-0.26604,0.31221,-0.098045,-0.52564,0.058133,-0.51899,0.066199,-0.089631,0.01003,
0.026079,0.0014506,0.13655,0.048511,0.012525,0.070164,-0.083643,0.075749,0.065635,0.085441,-0.10484,-0.099437,0.011948,0.0077999,-0.14815,-0.10807,0.11097,0.017858,-0.11214,-0.052398,-0.077053,0.0047369,-0.34404,-0.10063,
0.40031,0.2068,0.26464,1.3323,0.028597,0.080659,-0.054773,0.023658,-0.16016,0.059362,-0.011251,0.00024214,-0.11151,-0.17055,0.10559,-0.097859,0.033119,0.064104,-0.093723,-0.13093,0.0048802,0.071191,0.27429,-0.13073,
0.018991,-0.1071,0.16169,-0.1301,-0.13853,-0.058948,0.15953,-0.11942,0.048623,0.023465,-0.082715,0.073685,-0.0023413,0.053603,-0.018339,-0.040037,0.178,-0.024024,-0.14905,-0.0033188,-0.1925,-0.077381,0.12401,-0.11279,
0.27865,0.16233,0.0412,-0.10907,0.029011,0.028721,-0.14821,0.10415,0.024894,0.06142,0.055374,-0.18836,0.045962,0.2,-0.02607,0.1301,-0.07627,-0.22952,0.098867,-0.041811,0.080473,-0.079039,-0.4224,0.36482,
-0.17788,0.04435,-0.077555,0.26206,0.037426,0.017059,0.094179,-0.046789,0.17647,-0.48187,-0.33701,-0.35404,-0.0097827,0.3724,-0.069277,-0.13112,0.064439,-0.37662,0.25579,-0.82919,0.88013,1.1517,-0.027016,0.019769,
-1.1451,1.0677,-1.1311,0.46548,-0.17498,0.073583,-0.41377,0.007861,0.11989,-0.48738,-0.23572,-0.38034,0.0053792,0.41394,-0.036885,-0.17247,-0.023289,-0.33581,0.17051,-0.80433,0.8822,1.0573,-0.085293,0.030432,
-1.0729,1.1423,-1.1433,0.46294,-0.15843,0.13633,-0.35373,-0.024935,0.15931,-0.42581,-0.21975,-0.36738,-0.0024015,0.47377,-0.051813,-0.14759,0.055775,-0.22808,0.16979,-0.73701,0.78872,0.84343,-0.12389,-0.05078,
-0.91647,0.93362,-0.96506,0.41115,-0.12194,0.10666,-0.26664,-0.067156,0.14151,-0.51066,-0.25415,-0.34512,-0.043884,0.45217,-0.074973,-0.15112,0.060305,-0.40006,0.25352,-0.91731,0.97564,1.1134,-0.063672,0.082526,
-1.161,1.1248,-1.1999,0.34964,-0.26545,0.034072,-0.42174,-0.11342,0.15174,-0.52101,-0.28799,-0.34931,-0.046752,0.42777,-0.058628,-0.17772,0.10005,-0.4395,0.21489,-1.0075,1.0062,1.1544,-0.10381,0.046292,
-1.2714,1.2023,-1.2981,0.39535,-0.20914,0.06832,-0.44976,-0.039073,0.2013,-0.48419,-0.21461,-0.38099,-0.025828,0.39986,-0.089758,-0.16774,0.048571,-0.43975,0.12759,-0.8998,0.92061,1.0713,-0.059561,0.030863,
-1.1445,1.1725,-1.2233,0.45753,-0.25686,0.015918,-0.38226,-0.11709,0.12818,-0.50909,-0.34524,-0.30774,0.030698,0.41849,-0.13981,-0.13427,0.058599,-0.27731,0.26405,-0.82848,0.84424,1.0323,-0.033642,0.037957,
-1.0101,1.0201,-1.1656,0.40966,-0.1201,0.078805,-0.35131,0.16425,-0.23234,0.74405,0.42596,0.66837,0.05972,-0.42543,0.20514,0.32664,-0.35293,-0.0011581,-0.3921,0.86725,-0.91803,-0.94001,0.43074,0.37901,
1.083,-1.1527,1.0929,-0.42051,-0.16276,-0.25817,-0.014466,-1.3457,-1.3187,-1.1147,-1.4333,-1.4911,-1.4226,-1.28,1.452,0.077368,0.057222,-0.085215,0.056305,0.075647,0.40879,0.046268,-0.16093,0.25488,
0.026163,0.30539,0.13075,0.29763,-0.27471,-0.43715,0.095476,-0.19168,-0.17781,-0.20483,0.44935,0.15935,-0.028257,0.12569,-0.19507,0.048432,0.018379,-0.028469,0.11715,0.065842,0.49569,0.11995,-0.14734,0.2662,
-0.02451,0.28784,0.19199,0.34068,-0.50498,-0.4294,0.10142,-0.07502,-0.35175,-0.45092,0.49462,0.15307,-0.14427,0.28503,-0.24647,0.05292,-0.025767,0.013112,0.19935,-0.019799,0.43543,0.12,-0.041299,0.31395,
-0.043169,0.23556,0.21299,0.27587,-0.53737,-0.37185,-0.075891,-0.2034,-0.30611,-0.36056,0.47013,0.23443,-0.14716,0.2676,-0.28966,0.17155,0.043565,0.13049,0.18146,0.23737,0.21128,0.088184,-0.14958,0.41426,
0.010334,0.25287,0.027575,0.41012,-0.81262,-0.82573,0.096711,-0.21945,0.22016,-0.60604,0.59978,0.22665,-0.060372,0.36919,-0.19299,0.46711,0.50548,0.54519,0.12129
} }
-- movement copied from the owner's recorded play
local MOVES = {-0.008365,-2.3684,-0.52825,-0.32102,0.11673,-0.064403,0.13885,-0.25455,-0.01362,0.22752,0.075959,0.33091,-0.13847,-0.42218,0.081094,0.38449,-0.21642,-0.23017,-0.20341,-0.21129,0.53517,-0.27812,-0.25145,0.71654,
-0.0058354,-0.64733,-0.56431,0.28403,0.01708,0.062694,-0.40589,-0.21117,0.12574,0.10539,0.1285,-0.60014,0.26663,-0.13379,-0.18079,-0.13201,-0.31976,0.037335,-0.055047,0.05603,0.16197,0.20879,-0.609,0.0023299,
1.0588,-0.07428,0.79714,0.028669,0.79074,-0.12684,0.091456,-0.25858,-0.019671,-0.52189,-0.064985,-0.29156,0.40266,0.2193,-0.35562,0.27776,0.12492,0.47106,-0.26801,-0.62308,-0.27429,0.23987,1.4919,-0.0096006,
-0.10819,-0.5136,-0.23487,0.36536,-0.074663,-0.38963,0.082598,0.10103,-0.10958,0.058488,-0.0021993,0.63347,0.025389,0.0071346,0.42879,0.080841,-0.10451,0.068094,0.17394,0.048114,1.3564,0.059084,-0.84947,-0.27361,
0.13344,-0.033854,0.83566,0.3122,0.40117,0.11958,-0.16129,0.030269,0.24131,-0.30204,-0.10082,-0.018933,0.17906,0.34658,-0.10699,0.13838,-0.50869,-0.091238,-0.14067,-0.22289,0.95324,-0.55905,-0.19383,-0.041065,
0.22664,0.015482,0.090515,0.11439,0.3979,-0.55117,-0.069632,-0.50917,0.67299,-0.50143,-0.30051,0.86539,-0.54831,0.017304,-0.07607,-0.16523,-0.19554,-0.069975,0.5287,0.81812,-0.29712,-0.14404,0.2112,0.24172,
0.10825,0.037976,-0.19785,0.16354,-0.0058929,0.18893,-0.30943,0.18731,-0.19108,-0.3563,0.27501,0.42952,-0.31712,0.18565,0.22114,0.33213,0.10495,-0.38156,0.8973,0.30499,-0.23034,0.13797,-0.65525,0.045568,
0.25594,-0.36243,-0.012374,0.21784,-0.21592,0.36123,-0.81382,-0.26322,0.19589,0.30959,-0.23551,-0.20618,-0.2014,-0.69294,0.63035,-0.28026,1.2641,-0.56071,-0.00065463,0.36449,0.83395,-0.042554,-0.089458,0.14387,
-0.27874,0.20085,-0.12918,-0.039027,0.12739,0.32613,0.75487,-0.045295,0.14924,0.065084,-0.06544,-0.026868,-0.40547,-0.073404,-0.18768,-0.48957,-1.1851,0.6166,0.49397,-0.071677,-0.31292,0.2323,-0.0019641,-0.063596,
0.043304,0.22227,-0.33116,-0.21109,0.059059,-0.088839,-0.39406,0.4393,-0.21078,0.066642,0.14668,-0.06759,0.77253,-0.053311,0.71047,0.57551,0.35021,-0.4953,0.26854,-0.0071339,-0.26164,0.03917,0.28062,0.37865,
0.1474,0.17103,0.17728,0.16613,-0.14926,-0.44389,0.041351,0.117,0.018641,0.16685,0.099128,0.30908,0.53182,1.8337,1.5749,0.09875,0.30049,-0.28206,-0.074036,-0.16845,0.2519,-0.072561,-0.27115,-0.059822,
-0.041026,0.017012,0.022024,-0.07852,0.037273,0.15168,-0.012613,-0.07326,0.05594,0.13198,0.2025,0.25156,-0.21476,0.043795,-0.0033301,0.28067,-0.52381,-0.43283,-0.65349,-0.14932,-0.30763,-0.085728,-0.72058,-0.51782,
-0.43347,-0.6639,0.050676,0.51923,-0.22958,0.74833,0.19157,0.39028,-0.35852,0.14054,0.0014054,0.42739,1.0529,0.17026,-0.058499,-0.83876,-0.73608,0.21033,-0.23478,0.022219,-0.095605,0.11397,-0.013118,0.077051,
-0.16167,0.39268,0.39359,0.15988,0.41782,-0.10272,0.12009,-0.6097,-0.40348,0.12573,1.3669,0.61705,1.147,0.15643,0.59861,0.058655,0.13874,0.38238,0.099225,-0.28263,-0.06329,0.17494,-0.34695,-0.19021,
-0.2746,0.045325,-0.15363,-0.29327,-0.10838,-0.091657,0.10198,-0.15254,0.27799,0.33827,0.44284,-0.12102,-0.63396,-0.093696,0.2131,0.26837,0.73311,-0.044398,-0.13344,0.20042,-0.1025,-0.17433,-0.81529,-0.10257,
0.56544,-0.27599,0.56501,-0.12915,-0.16157,-0.65181,0.07136,0.22097,0.49327,-0.46093,-0.5725,-0.1029,-0.069574,0.070358,0.37854,-0.24594,0.08466,0.12278,-0.12622,-0.15179,0.41273,0.14814,0.11339,0.182,
0.54381,-0.093039,-0.083901,-0.40952,0.27343,0.20025,-0.71705,1.693,-0.10819,0.2505,0.16967,0.055321,-0.73377,0.094322,0.012866,0.32342,0.18638,0.026154,0.13129,-0.13445,-0.25085,0.039929,0.039088,0.42678,
-0.4884,-0.02453,-0.31226,0.57608,-0.27176,-0.10436,1.0695,0.3208,-0.69193,-0.21062,0.041652,0.10766,0.021329,-0.25168,0.22038,0.35646,0.11323,0.19777,-0.32963,-0.064319,0.077037,0.1446,0.35052,-0.29564,
0.036619,-0.24288,0.0068677,-0.30553,0.20315,-0.17365,-1.1721,0.099217,0.51541,-0.058964,-0.016773,0.15207,-0.48624,-0.17462,-0.20528,0.52621,0.089194,-0.21909,0.17023,-0.36263,-0.1905,0.13636,-0.19229,0.10531,
0.07198,0.71239,0.19507,0.23335,1.669,0.60257,-0.087585,0.268,0.10636,0.33582,0.16586,-0.070309,-0.27677,-0.14991,0.11681,-0.2876,-0.18736,0.5778,0.15184,-0.14817,0.12143,0.30878,0.14696,0.1795,
-0.16796,0.1852,0.45026,0.3346,1.1408,0.041858,0.42152,0.23913,-0.2261,0.061455,-0.35544,0.29921,-0.22417,0.5076,0.27035,0.87643,0.35131,-0.098823,0.26731,-0.75648,0.054135,0.094942,-0.010379,-0.18266,
0.074029,-0.17876,-0.00052544,-0.42985,0.022445,-0.10247,0.14441,-0.41125,-0.1987,-0.58317,0.12896,-0.14844,0.28472,-0.15002,-0.010332,0.030277,-0.40489,0.82913,1.1524,-0.011561,-0.047333,0.36079,0.99625,0.11891,
1.3822,1.0076,0.59625,0.25473,-0.1934,-0.26628,-0.6157,-0.057498,0.16696,-0.2972,0.12373,0.28079,-0.081412,-0.15855,-0.41305,0.72037,0.19492,0.017118,-0.084817,-0.26051,0.074998,0.2274,-0.22367,0.042979,
0.64025,0.79811,-0.24003,-0.32849,-0.28242,-0.36498,0.20164,-0.062081,0.010615,-0.039034,0.33798,-0.1033,-0.29724,-0.09663,-0.39394,-0.39316,-0.42119,-0.1458,-0.027205,-0.41566,-0.72176,-0.039457,-0.66742,1.18,
0.63621,0.36093,-0.018195,-0.20695,0.46385,-0.18481,-0.15831,0.029672,-0.2411,0.2042,-0.30199,0.13475,-0.10561,0.0434,0.053527,0.70679,-0.08509,-0.0068374,-0.031449,-0.14766,0.011897,-0.63095,-1.0365,0.90088,
0.164,-0.14541,0.63533,-0.34971,-0.40759,-0.12672,-0.021918,0.41292,0.0038018,0.04421,0.25437,0.082982,-0.21617,-0.024494,0.25378,0.16357,-0.018336,0.091238,0.32802,-0.030369,0.26557,1.1747,-1.2721,-0.45567,
-0.35198,0.1648,0.38009,-0.27182,0.60517,0.27284,-0.14755,-0.12146,0.066532,0.21141,-0.017633,0.098731,-0.17584,-0.2189,0.20565,0.082512,0.25586,0.034408,0.19305,-0.05712,-0.029089,-1.857,0.056624,-0.45977,
0.55195,0.10318,0.095975,0.1511,0.13841,0.11026,-0.27313,-0.023151,-0.29107,-0.10439,0.25503,0.24143,0.091724,-0.063682,-0.0088175,0.10668,-0.47731,-0.10156,0.21896,-1.0852,0.25158,0.2087,0.040025,0.31162,
0.28329,0.38979,-0.037463,-0.16225,-0.14344,-0.14745,0.52711,0.36963,0.55645,0.18322,-0.11792,0.10766,-0.42457,-0.07155,-0.070075,0.30885,-0.17095,0.23594,-0.82085,-0.1807,0.25662,-0.3554,-0.40139,0.042268,
-0.080449,0.22904,0.0098354,-0.00060335,0.1333,0.083301,0.19812,-0.43787,-0.67328,-0.069343,0.22162,-0.016062,0.080462,-0.061748,-0.71295,-0.25496,-0.42057,0.0056868,1.4035,-0.11663,1.8025,0.20811,0.97435,-0.16021,
0.63914,0.075765,0.22151,-0.015077,0.27055,-0.030414,0.13176,0.13334,0.1429,-0.044468,-0.10685,-0.18298,0.086982,-0.25007,-0.24181,-0.42714,-1.3659,0.26783,0.63072,0.20644,-0.46135,-0.17672,-0.20324,0.16332,
0.16495,0.16681,-0.05159,-0.015814,0.084702,-0.37203,0.034004,-0.12793,0.099335,-0.12901,-0.011821,0.10685,0.53015,-0.15332,0.28623,0.48934,-1.244,0.43628,-0.057263,-0.01953,-0.4551,-0.089347,-0.031966,0.14638,
0.41076,-0.13552,-0.062452,0.043674,-0.027875,-0.39165,-0.21365,-0.51614,0.08673,0.19795,0.31392,0.062974,0.30476,-0.21768,-1.2268,-0.015441,0.33856,-0.12935,-0.13976,-0.23776,0.15246,-0.13535,0.021664,-0.025598,
0.22092,0.043315,-0.18499,0.3438,0.18428,-0.39419,-0.89266,0.14843,-0.22404,-0.1506,-0.53686,0.25542,0.011025,-0.38855,-0.70709,0.33764,0.015452,-0.3897,-0.11947,0.25919,-0.29837,-0.23354,0.25381,0.0574,
-0.15608,0.78448,-0.042176,-0.0183,-0.081428,-0.092303,0.017105,-0.01794,-0.35542,-0.62816,-0.1009,0.14842,-0.047269,-0.63714,-0.25773,0.65462,-0.042348,0.2268,0.044965,0.15799,-0.30349,-0.28768,-0.075711,-0.2191,
0.0063368,0.20016,-0.087849,0.3375,0.78988,0.061449,-0.3379,-0.22148,0.8278,0.19069,0.51196,0.89425,0.20931,-0.72781,0.60034,-0.21851,-0.018158,-0.015953,-0.33929,-0.030199,-0.19107,0.061054,0.20842,0.32242,
-0.4305,-0.23432,0.17628,-0.085018,-0.22067,-0.10141,0.085212,0.65597,-0.2169,0.26663,-0.73593,0.39564,0.43546,0.094173,0.27785,0.17887,0.13366,-0.12956,-0.44325,-0.18308,-0.06554,-0.11316,0.034521,-0.43972,
-0.32774,0.49841,-0.18559,-0.13211,0.30543,0.12727,0.40311,0.14721,0.27424,0.061416,-1.6016,0.089675,0.55055,-0.25426,-0.01685,-0.13646,-0.020474,-0.035228,-0.017125,-0.15181,-0.15291,0.23681,0.1521,-0.26564,
0.1033,-0.24418,0.0022732,-0.11028,0.026984,-0.32229,-0.07878,-0.2642,0.38462,-0.66046,-0.30878,0.30363,-0.078341,-0.42484,0.012312,0.025212,0.31721,-0.21718,-0.1751,0.012178,-0.43176,0.24505,-0.094042,0.17884,
0.29885,0.20351,0.29681,0.11924,-0.47134,-0.23763,0.023269,-1.5347,1.5216,-0.55684,0.5646,0.14662,0.32756,0.31017,-0.27448,-0.012069,0.0088611,0.12405,-0.1339,-0.20598,-0.24516,-0.31231,-0.2545,0.2549,
-0.10317,-0.012396,0.15204,0.4487,0.17763,0.14456,0.11607,2.1199,0.23238,0.024902,0.34928,-0.045717,0.13486,-0.54452,0.17285,-0.32869,0.21795,0.48819,0.034809,0.45855,0.14969,0.27912,0.092572,-0.29262,
-0.039429,-0.051417,0.34563,0.062376,-0.38577,1.6345,-0.20178,0.082453,0.18963,0.25956,-0.37869,-0.12489,-0.35247,-0.32888,-0.020596,-0.37221,-0.16092,0.35742,-0.59056,-0.33293,-0.11502,0.12484,-0.19381,0.14256,
0.25514,0.45235,0.059406,0.18744,-0.12972,0.49965,0.143,-0.92434,0.51126,-0.49778,-0.25981,0.39787,0.044085,-0.16109,0.11103,-0.36744,-0.1485,0.33234,-0.32328,-0.12351,-0.54317,0.35898,-0.11336,0.052051,
0.63553,0.236,0.3194,0.68389,0.17836,-0.74712,-0.83731,-0.61556,-0.2835,-0.0017036,-0.35418,0.060115,-0.44172,-0.27093,-0.39774,0.086789,0.15818,0.16071,-0.060687,-1.0377,-0.067246,0.14687,0.27673,0.66725,
-0.73652,0.66511,0.47154,0.31295,-0.794,0.09456,-0.039251,0.26516,0.012518,0.23461,0.35663,-0.41244,-0.023135,-0.091283,0.10244,-0.52124,0.066126,0.047939,-0.18703,0.19534,0.11939,0.048564,0.40161,-0.10087,
0.40031,-1.1483,0.34395,0.23957,-0.51992,0.31974,-0.22586,0.29982,-0.25596,-0.6094,0.17098,-0.54876,0.050266,-0.018532,-0.1907,0.067486,-0.26257,0.15651,-0.68425,-0.029202,0.15105,0.29275,-0.032735,-0.0012166,
-1.1313,0.14742,0.81481,-0.70956,0.5556,0.10602,0.15194,-0.32602,-0.11182,-0.19378,0.044035,-0.54878,-0.016477,-0.46622,-0.25331,-0.1421,-0.22609,-0.03081,0.003135,0.22861,-0.42115,-0.16605,-0.082954,0.072099,
-0.72322,0.19952,0.76149,-0.24938,-0.060361,0.17558,-0.14617,0.024861,-0.27266,0.077844,0.0095993,-0.16081,0.50773,-0.16566,0.51847,0.47285,0.065873,-0.15095,-0.39812,0.52957,-0.089989,-0.41511,1.6878,-1.1957,
0.038565,-0.19008,-0.41434,0.11697,-0.086596,-0.017478,-0.09903,0.279,0.073484,0.22224,0.38517,-0.27375,-0.18273,0.070364,0.019961,0.023434,-0.19102,-0.045444,-0.072782,-0.36524,0.58907,0.73019,0.95005,0.22439,
-0.81157,0.18694,-0.88093,0.10872,-0.10537,0.063977,0.038796,-0.11218,-0.12507,0.017409,-0.27177,0.070015,-0.12013,0.55767,-0.41591,-0.0010228,0.10041,-0.2658,-0.034652,-0.15091,0.56342,0.86589,0.13781,-0.17286,
-0.46601,-0.26358,0.029124,0.11264,0.35663,0.21457,-0.20474,0.057292,0.17721,-0.046874,-0.18299,-0.44813,-0.53427,0.053368,0.1277,-0.0051504,0.11212,0.23274,1.2147,-0.52204,0.86731,-0.15505,-0.77583,-0.13442,
-0.21119,0.26035,-0.15539,-0.034651,-0.23745,-0.26704,0.28735,0.20736,0.19956,0.72136,-0.1185,0.31507,-0.12592,0.046164,0.14296,0.45354,0.0077465,0.3636,0.99871,0.20454,-0.78885,-0.25421,0.24593,-0.20534,
-0.32043,-0.053451,-0.22973,0.26492,0.50232,-0.238,-0.047615,-0.2129,0.22299,0.12919,-0.011453,0.52006,-0.11135,0.048051,-0.2202,0.34371,-0.82135,0.86929,-0.23174,-0.4316,0.30123,0.24257,-0.2604,0.21749,
-0.071481,-0.20938,-0.051015,-0.13689,-0.067017,-0.33866,0.051022,-0.37625,-0.59822,-0.31434,-0.060477,0.037343,0.2893,-0.22595,-0.20171,0.12895,0.50598,-0.78719,0.27869,1.2323,0.5707,0.56903,-0.078384,-0.19948,
0.25854,-0.039682,-0.34361,0.070417,-0.26816,-0.3022,-0.27138,-0.36655,-0.386,0.17067,-0.19103,-0.068692,1.1022,-0.033573,0.070889,-0.034497,1.3305,0.16961,1.2331,-0.013094,0.16424,-0.19335,0.042615,-0.046574,
0.30818,-0.40094,-0.15911,-0.23925,0.20695,0.090673,0.19523,-0.2767,-0.14399,0.40889,0.1004,-0.51386,-0.074084,-0.84162,0.12529,0.40495,-0.32195,0.0084092,-0.22345,-0.28286,-0.14372,0.58076,-0.39585,0.42758,
-0.072253,0.037171,-0.48148,0.41959,0.073461,0.18707,-0.29326,-0.45044,0.0039696,-0.068558,-0.016722,0.22203,0.51982,-0.13235,0.65251,0.02878,-0.69539,0.1263,0.15873,-0.1086,0.50153,0.11103,-0.13445,0.063448,
0.16964,-0.18106,0.003273,-0.11481,0.30194,-0.94361,0.0038573,0.12517,0.01073,0.24819,-0.071327,0.34141,1.4076,0.022722,-0.060177,0.16381,0.34067,0.3897,0.15389,-0.22142,-0.0054143,0.24143,-0.23002,0.0041164,
0.32481,0.2027,0.47102,0.4393,-0.41027,0.15155,0.061463,0.020483,0.15787,0.13513,-0.36398,-0.62053,0.22365,-0.012086,-0.24255,-0.23636,0.08328,-0.0030035,-0.065439,0.1286,-0.13743,0.29439,-0.092889,0.67844,
-0.092473,0.055929,-0.17649,-0.28008,-0.86917,-0.56651,0.044612,0.11121,0.052525,-0.20016,1.0347,0.90071,0.26939,-0.13344,-0.05701,-0.25677,-0.070204,-0.34324,0.11693,0.054122,-0.14193,-0.2311,-0.033556,-0.39687,
-0.71219,-0.069102,0.61343,-0.13803,0.085039,-0.099519,-0.22733,-0.45736,0.40513,0.56916,-0.89253,0.14338,0.30341,-0.42483,0.30729,0.24536,0.23477,-0.32176,-0.18479,0.15837,0.088839,-0.20667,0.17237,-0.10127,
-0.23694,-0.025984,-0.080437,0.18366,0.15063,-0.22999,-0.51474,0.61034,-0.088423,-0.31198,0.10238,0.21846,0.05466,-0.10163,0.14729,-0.12669,0.1571,0.041014,-0.087318,0.038393,0.075237,0.18258,-0.090677,0.09417,
0.06081,-0.14927,-0.061797,-0.082171,-0.089347,-0.096223,0.10383,0.26262,-0.20073,0.08149,0.06862,-0.026229,-0.047798,-0.048757,-0.053869,0.14855,0.066502,-0.26537,-0.11075,-0.16312,0.034564,-0.052335,-0.0084885,-0.11835,
0.065158,0.081816,0.1053,-0.20627,-0.078039,-0.28197,-0.029276,-0.17228,-0.0052432,-0.017089,-0.10571,-0.04823,-0.14045,0.19665,0.14984,-0.28931,-0.090979,0.10834,-0.083639,-0.027288,0.057838,-0.31715,-0.18113,-0.15641,
-0.095869,0.078607,-0.33548,0.036154,-0.026956,0.28899,-0.02395,0.089498,0.40586,-0.37745,0.57428,0.25887,-0.44757,0.217,0.52769,0.55406,-0.12639,-0.23589,0.36236,-1.0146,0.0027113,-0.3049,-0.062172,0.20287,
-0.054282,0.20098,0.41543,-0.11006,-0.017756,0.0083769,0.080267,-0.53756,-0.36715,-0.38377,0.064634,-0.07256,-0.09495,-0.24165,-0.26511,-0.20943,0.35192,-0.064953,-0.13443,-0.17117,0.37303,0.37508,-0.021296,-0.043285,
-0.025741,-0.27961,-0.25131,-0.088719,0.21518,0.054886,0.075191,-0.00098799,-0.30741,-0.18297,0.22388,0.43601,0.13011,-0.42179,0.052093,0.11049,-0.13126,-0.14524,0.21109,0.27645,-0.36948,0.37724,0.10316,0.2167,
-0.34345,0.085717,0.0010542,0.47355,-0.19229,-0.12077,0.49936,-0.015008,-0.17306,0.28045,-0.11455,0.13821,0.10927,-0.010174,-0.20282,0.16915,0.25147,0.47439,-0.024419,-0.27941,-0.22481,0.36989,0.26039,-0.38331,
0.475,0.073554,0.42817,-0.44904,-0.12063,-0.22192,0.14709,-0.49674,-0.30058,0.47848,0.88881,-0.49986,0.36325,0.0025389,-0.39263,0.10784,-0.052476,0.10407,-0.41965,0.12051,-0.16259,-0.031003,0.17093,-0.40472,
-0.11593,0.079685,-0.10773,0.57914,-0.33158,0.52132,0.2425,-0.18585,0.022434,-0.4267,0.2726,-0.10626,-0.26958,-0.13732,-0.16064,0.14108,-0.37349,0.19581,-0.37815,-0.41793,0.035285,-0.10531,-0.70506,-0.36486,
-0.0753,0.17716,0.18994,0.26861,-0.13746,-0.50079,0.69551,-0.40111,-0.33236,0.12694,0.59809,-0.01328,0.11333,0.14974,0.11314,0.3088,0.76494,-0.3455,-0.55727,0.025879,-0.041289,-0.11394,0.21817,-0.50401,
0.13107,0.20709,0.080056,-0.093234,0.099136,-0.51094,0.1663,0.24917,-0.011455,0.085238,-0.1423,0.034224,-0.42093,0.70203,-0.16587,-0.58439,-0.29587,-0.48612,-0.28525,-0.073003,-0.66354,0.22794,-0.35983,-0.54384,
-0.34043,-0.029214,0.37739,0.36502,-0.20171,-0.033683,0.26058,-0.14474,0.47515,-0.29512,0.11395,0.17962,-0.15225,0.364,-0.39405,0.27116,-0.27327,-0.14115,0.040331,-0.23088,0.28283,-0.19278,0.34137,0.17697,
-0.30936,0.17715,0.53556,-0.17055,-0.10464,-0.035501,-0.38031,0.51201,0.46274,-0.52163,-0.24688,-0.39983,0.0076788,0.60771,0.63776,-0.19586,-0.048484,0.07913,0.38607,-0.12086,-0.19536,0.2791,0.16181,-0.33713,
-0.13609,-0.13507,-0.38157,-0.59484,0.204,0.29751,-0.15699,-0.56924,0.32942,0.0095472,-0.17561,0.28597,0.49541,-0.41758,0.1315,-0.11262,-0.18708,0.24025,0.10177,-0.0196,0.50917,0.18777,0.23114,-0.45206,
0.34433,-0.21688,-0.18221,-0.10175,0.45673,0.062714,-0.40191,0.37307,0.17422,-0.077755,0.22923,0.43914,0.21918,0.48578,-0.053362,0.14037,-0.0034427,-0.18803,-0.49364,-0.04178,0.2362,-0.69494,-0.39688,0.26369,
-0.84714,0.040957,0.17501,-0.5214,-0.081225,0.13672,-0.17021,-0.1918,0.73148,-0.55277,0.1153,0.058506,0.062266,0.34285,0.14968,-0.64827,-0.49617,0.23234,0.064842,-0.17967,-0.12429,-0.16665,0.35367,0.58198,
0.025466,0.49171,0.15464,-0.17929,0.064986,-0.37795,0.11445,0.21472,-0.20367,0.28947,0.25165,0.14209,-0.017891,0.20412,0.15611,0.42828,0.17152,-0.29936,0.010498,0.14213,0.11027,0.26846,0.082454,0.31599,
-0.17058,-0.22437,0.1152,-0.66701,0.24631,-0.26372,-1.2759,-0.0036107,0.62723,0.079038,0.051744,-0.10479,-0.0033707,0.13211,0.20104,-0.2083,-0.067612,0.0888,0.086379,0.062338,-0.56866,0.12733,0.18371,-0.31328,
-0.23688,0.29397,-0.44009,-0.031979,-0.033352,0.034443,0.40383,0.077181,0.34612,-0.76226,0.1127,-0.056945,0.24334,-0.15968,0.03257,0.36734,0.50345,0.25066,0.12384,0.21071,-0.21589,0.21287,0.21299,-0.0024751,
-0.051894,-0.17341,0.076292,0.016536,-0.098556,0.013003,-0.2496,-0.051056,0.099185,-0.051323,0.1033,0.10602,-0.28357,-0.55291,-0.56958,-0.040054,-0.60925,-0.70354,-0.042443,-0.1152,-0.022817,-0.51768,-0.52839,0.099992,
0.23842,-0.37924,0.092324,0.52549,0.15521,0.10163,-0.041132,-0.3097,0.62804,-0.24398,0.3207,-0.10933,-0.29774,0.21262,0.39407,-0.14424,-0.59104,0.34449,-0.23961,-0.12868,0.26243,0.41815,0.59368,-0.084448,
-0.24782,-0.22985,-0.14963,-0.41269,0.23123,0.26101,0.10671,-0.25836,0.40499,-0.21908,0.24239,0.34974,-0.088132,0.35216,-0.14826,0.13047,-0.21807,-0.26962,0.30637,-0.087769,0.13906,-0.033766,-0.25021,-0.058633,
0.19227,0.11409,-0.43398,-0.49498,0.2777,0.13686,-0.085059,0.12505,0.17872,0.18185,-0.29591,0.076921,-0.19742,-0.327,0.19663,-0.0050652,-0.45283,-0.07957,-0.53235,0.20152,0.49291,-0.076116,0.0032551,0.42278,
-0.20587,-0.012887,-0.13475,-0.10624,0.24313,-0.15443,-0.18229,0.38633,0.52888,-0.069175,-0.12061,0.10496,-0.66755,-0.26566,-0.14663,-0.32893,-0.15435,-0.084514,-0.063871,-0.47347,-0.47346,-0.23666,-0.096832,-0.10725,
0.14359,0.50298,0.043269,0.0011486,0.089373,-0.39314,-0.28336,0.10174,0.15952,0.60193,0.45874,0.23661,0.26413,0.16408,0.23086,-0.20214,0.43637,0.040958,-0.053599,-0.081958,0.10837,-0.26451,-0.39733,0.38196,
0.36194,0.44551,0.64149,0.35443,-0.01621,-0.11809,0.33384,0.40166,-0.35763,0.050801,0.0064562,-0.013096,0.62326,-0.45493,-0.71578,0.31567,-0.41,-0.21249,-0.27878,-0.59001,0.64717,-0.028942,-0.2567,-0.42936,
-0.28244,0.028522,0.27711,0.01064,0.37484,0.45472,0.00028591,-0.089553,-0.38396,0.35982,-0.082913,-0.17058,-0.011026,0.19396,0.2588,0.1104,0.0051225,0.10422,0.44684,0.041897,-0.21608,-0.10766,-0.065262,-0.33025,
-0.53128,-0.25746,0.039039,0.47898,-0.25852,0.065315,-0.0045063,0.8034,0.24956,0.011236,0.29578,0.41482,-0.0768,-0.2093,0.22186,0.35616,-0.16951,0.017905,0.11439,-0.65736,0.05866,-0.076091,0.016222,-0.13734,
-0.16092,-0.075634,0.64055,-0.70795,0.059836,0.093311,0.17767,0.0055608,0.11747,-0.10755,0.23587,0.24009,-0.048159,-0.1703,0.32197,-0.55163,-0.11717,-0.018924,0.44189,-0.17433,-0.34723,-0.24524,-0.41747,0.19086,
0.56652,-0.19795,-0.47732,0.40701,-0.13777,0.073051,-0.10858,-0.35001,-0.37762,0.1384,-0.046743,-0.1693,0.00159,-0.2809,0.67951,-0.16953,-0.31427,0.28402,-0.33022,-0.37794,-0.23817,0.76048,0.29131,-0.34705,
-0.12248,-0.089953,-0.03471,-0.18474,-0.25946,-0.057418,0.11964,-0.85456,0.39931,-0.28069,0.072468,0.56352,0.044017,0.31835,0.06485,-0.44731,-0.051644,0.54355,-0.14037,-0.148,-0.23254,0.58895,0.065709,0.83236,
-0.50047,-0.048502,-0.28888,-0.011609,0.2371,-0.1071,-0.40756,0.63166,0.16031,0.16967,0.41148,0.20189,-0.50064,-0.31826,-0.62792,-0.043204,-0.28678,0.37218,0.010651,0.10259,-0.52795,-0.0080043,-0.0013556,0.21099,
-0.17216,0.74579,0.19365,-0.72586,-0.17329,0.1529,-0.12991,-0.038011,-0.50485,0.22526,0.37771,0.59577,-0.016534,0.32136,0.091424,0.44663,-0.33252,-0.81653,0.24678,0.62459,-0.11902,-0.0042891,0.16265,-0.16375,
-0.1399,-0.20486,0.0035633,-0.44931,0.33805,0.21418,-0.18297,0.25767,0.15317,0.11324,0.77988,-0.69206,-0.46538,0.00061825,0.10079,-0.37412,0.083247,-0.14658,0.044616,-0.27524,-0.29419,0.43403,0.26949,-1.0491,
-0.14376,0.71459,0.90556,-0.052976,0.31386,0.51608,0.13946,-0.0063071,0.20333,-0.09962,-0.50526,0.3695,0.31073,0.12331,0.072512,0.0063974,-0.095157,0.36601,0.24362,0.45299,0.14068,0.22789,0.72944,-0.61836,
-0.33871,0.12177,0.050839,0.67651,0.026671,0.052031,0.36924,0.3626,0.24841,-0.43917,-0.16984,0.97528,-0.37953,0.046454,0.32867,0.07845,0.40819,0.27557,0.24684,-0.5044,0.565,0.38367,-0.57596,0.30153,
0.14527,0.25931,-0.0064991,-0.16092,-0.32361,-0.020163,-0.1647,-0.1911,-0.27598,-0.17617,-0.033105,-0.035738,0.036785,0.83562,0.059373,-0.13634,-0.50179,0.48317,0.55823,0.36295,-0.046597,0.86787,0.55748,-0.3444,
-0.44693,-0.12567,-0.065788,0.13414,0.61447,0.033147,0.23203,0.25387,0.40859,-0.096067,0.50383,0.04108,0.57985,0.13775,0.32593,-0.10376,0.48826,0.21307,-0.19655,-0.72249,-0.52747,-0.48086,-0.24766,-0.38568,
-0.22838,-0.0023765,-0.21299,-0.13547,-0.20227,-0.71522,0.017647,-0.48808,0.14047,0.17335,0.066871,0.94162,-0.12099,0.32252,-0.42794,0.056067,0.12319,-0.11253,-0.41985,0.23688,-0.14634,0.35754,-0.21536,-0.018085,
0.27314,0.082333,0.070846,0.28996,-0.096779,0.22778,0.22097,0.36576,-0.26968,0.40725,-0.076651,0.18041,-0.11073,0.38247,0.14338,0.15775,-0.41055,0.17126,0.32934,-0.53055,0.12497,0.23088,0.017675,0.20001,
1.1228,-0.30972,0.2096,-0.22927,0.2734,0.0067963,-0.1515,0.087706,0.35426,0.54617,-0.63235,0.11976,0.52046,0.23242,0.1577,-0.011969,0.1135,-0.31957,-0.53619,0.35748,-0.10742,-0.21614,0.018647,0.13954,
0.39401,0.26057,0.84684,0.21544,0.25205,-0.051268,0.21124,0.23534,0.56027,0.17632,-0.56617,0.40606,-0.20046,-0.38334,-0.14398,-0.10234,-0.34996,-0.082769,-0.26604,-0.50787,0.1722,0.37167,-0.21795,0.1528,
0.077329,0.04094,0.10047,0.13091,0.062329,0.59589,0.54463,-0.60363,-0.5604,-0.082748,0.26215,0.33975,0.17365,0.01355,0.35783,0.53975,0.2742,-0.38347,0.13042,0.033396,0.37003,0.0052229,0.44017,0.0033387,
-0.95247,-0.30731,-0.061815,0.35946,0.10364,0.097347,0.52748,0.27747,-0.19614,-0.74344,-0.10976,0.6128,0.15647,0.21646,0.34183,0.48254,-0.22226,-0.18868,0.08816,-0.68788,0.28323,0.5821,-0.13357,0.02426,
0.46833,0.61373,0.31332,-0.43971,-0.59875,-0.067082,-0.010333,1.0639,0.017333,-0.63137,0.038132,-0.41875,0.039597,0.1611,-0.22826,-0.68472,-0.14624,0.75312,0.66901,-0.0082234,-0.28842,-0.084625,-0.12852,-0.078805,
0.47161,-0.10797,-0.59237,0.19992,0.088131,0.17846,0.019436,-0.39847,-0.32813,0.80319,0.26474,0.27099,-0.047996,0.13339,0.56966,-0.41117,-0.34815,0.17458,-0.1847,0.284,0.1719,0.23995,0.45213,0.040452,
0.34718,-0.4294,0.3795,0.96471,-0.47911,-0.43118,0.86771,0.1073,-0.15435,0.59602,0.32569,-0.22933,0.62846,0.44368,-0.31704,0.34586,0.0024665,0.21668,0.091559,-0.024987,-0.27461,-0.027765,-0.25019,-0.24042,
-0.29536,0.58329,-0.25296,-0.60267,-0.33683,0.62138,0.12713,-0.21648,-0.14268,-0.38064,0.57517,0.57989,0.2455,0.11047,0.39946,-0.65277,-0.2939,-0.36457,0.21628,0.24701,0.41229,-0.26067,0.54306,0.45283,
0.44886,0.2918,0.077309,0.44757,0.47536,-0.050608,0.41463,0.041852,-0.15479,0.087241,-0.33577,-0.25521,-0.053406,0.29127,0.096934,0.4672,-0.29566,-0.075142,0.30401,0.18835,-0.19699,-0.17363,0.23859,-0.061002,
-0.29264,-0.16726,-0.23758,-0.020724,0.46592,-0.35502,-0.68228,-0.18741,0.57515,0.14982,0.44463,-0.025517,-0.29709,0.0041574,0.043874,-0.31362,-0.037431,-0.39305,0.26007,0.32575,-0.24344,0.28469,0.30135,-0.29843,
-0.2854,0.18849,-0.15627,0.48874,0.34898,0.17508,0.25011,0.23327,0.38225,-0.36789,0.37362,0.080654,0.66571,-0.14154,-0.34505,0.40621,0.13537,-0.37756,0.30273,0.041231,-0.34852,0.54157,0.42969,0.1143,
-0.12739,0.28067,-0.6263,0.053738,0.45042,0.24754,0.33777,0.2445,0.37665,-0.29248,0.14456,0.52988,-0.23252,0.0005124,0.30029,0.1447,0.041855,0.19962,0.69019,-0.24915,0.67947,0.12913,0.09928,0.57927,
0.30752,0.35694,-0.53572,0.39061,0.022566,-0.28311,-0.066348,-0.45265,-0.76884,0.16744,-0.22045,-0.31271,-0.14916,0.34533,-0.28196,-0.19429,0.24965,-0.29785,0.20084,0.40491,-0.43308,0.57882,0.29086,-0.53462,
-0.48005,-0.21952,0.52631,0.34078,0.54026,-0.37673,0.48187,0.57613,-0.065119,-0.24169,0.21678,-0.0052885,0.2581,-0.0052468,0.44778,0.4258,0.31786,-0.14501,-0.090811,-0.28291,0.065049,-0.61894,0.042408,-0.40749,
-0.092294,0.067963,-0.19792,-0.71022,0.34598,0.010338,-0.23162,0.068682,0.28194,0.36792,-0.035673,0.71167,-0.2079,0.0077502,0.66978,-0.35673,-0.39115,-0.062481,-0.17855,0.36069,-0.0071409,0.091885,0.058768,0.5758,
-0.36819,0.070475,-0.0036951,0.0052527,0.2575,-0.15724,-0.50621,0.72455,0.32896,-0.26499,-0.21222,0.15107,-0.13155,-0.22199,0.0094162,-0.28539,-0.42524,0.22942,0.11938,-0.24853,-0.56347,0.017721,0.11609,0.12302,
-0.034789,0.18898,-0.4606,-0.1902,0.37264,-0.12191,-0.15134,-0.19354,-0.044717,-0.28978,-0.076894,0.034311,-0.31421,-0.23371,-0.46447,0.05887,-0.19224,0.25253,0.099424,-0.045813,-0.023614,0.04185,0.75595,0.15875,
-0.15966,-0.34002,-0.59187,-0.51574,-0.16038,0.15514,-0.2814,-0.058157,0.10548,0.54407,0.20625,0.099673,-0.36553,-0.07374,0.87864,-0.12925,0.4268,-0.032861,0.051115,0.72695,-0.50932,-0.41258,-0.11221,0.074108,
-0.0097379,0.10729,-0.31524,-0.23034,-0.39293,-0.67048,-0.27004,0.32012,0.62534,-0.10141,-0.02855,-0.055887,-0.0078878,-0.031229,0.16113,-0.28737,-0.33876,0.1505,-0.6577,-0.22245,0.13476,-0.07322,-0.30098,0.14923,
0.63119,0.21266,-0.041015,-0.69025,0.080535,-0.3158,-0.082877,-0.089061,0.10636,0.3392,0.1724,-0.41243,0.015113,-0.52344,0.048141,0.010832,0.1142,-0.47228,-0.077015,0.46621,-0.23949,0.13494,0.083795,-0.32106,
0.26817,-0.38814,-0.6296,0.58834,0.40605,0.17277,0.35456,-0.2952,-0.36724,0.26852,0.28997,0.52237,0.033289,-0.44905,-0.30825,0.78149,0.39412,-0.38085,-0.55805,-0.061504,0.036652,0.024877,-0.25662,0.023328,
-0.043553,0.012807,0.36078,-0.1001,-0.095058,-0.49931,-0.20831,0.33044,-0.30737,-0.21019,0.30545,-0.087558,0.095016,0.051038,-0.36447,0.64523,0.099639,-0.32311,0.028748,0.45385,0.13821,-0.17696,-0.4137,0.13911,
0.11676,-0.15779,-0.44655,-0.23816,0.44701,0.27813,-0.20041,-0.33613,0.50695,0.35907,0.20201,0.26006,-0.28827,0.29822,0.26391,0.036377,-0.071869,0.26997,-0.60217,0.080992,-0.15056,-0.23375,-0.10265,-0.07852,
-0.01091,0.085688,-0.54335,0.01221,0.050252,-0.015718,-0.084921,0.020097,0.5242,0.013187,0.19733,0.02434,-0.89942,-0.10469,0.1208,-0.1274,-0.14005,0.19566,0.20691,0.26816,-0.5749,-0.17444,0.40584,-0.31678,
0.1674,0.55443,-0.23074,-0.38903,0.22666,-0.32842,-0.45065,-0.43125,-0.24245,0.4086,-0.001939,0.11493,0.40389,0.19385,0.67769,-0.083259,0.7512,0.22383,0.64133,0.55203,0.46208,-0.0090318,0.18954,-0.17608,
0.53658,0.91729,0.36843,-0.021923,0.51188,0.15243,0.36336,0.42228,-0.22861,0.57532,-0.23251,0.65714,0.03288,-0.24549,-0.52638,-0.49632,-0.1589,0.30302,-1.0533,-0.63761,0.065995,0.25541,0.13519,-0.10308,
-0.18487,-0.40683,0.065675,0.34136,0.43443,0.20645,0.074962,-0.18733,-0.72777,0.11998,0.29385,0.62887,0.32564,0.16044,0.044778,0.26703,0.37603,-0.35379,0.051711,-0.35447,0.35083,-0.07767,0.29526,-0.30752,
-0.038716,-0.37664,-0.48332,-0.078919,-0.079022,-0.44569,-0.42841,0.34533,-0.46936,-0.061789,-0.20219,-0.098642,0.072393,-0.19581,0.094576,-0.40329,-0.48563,-0.52966,-0.36449,-0.24969,-0.098515,0.55945,-0.17288,-0.17226,
-0.032711,-0.92571,-0.20289,-0.046375,0.10189,0.13721,0.074612,0.14621,0.041402,0.13816,0.937,0.33372,0.013496,-0.065529,-0.080404,0.50216,-0.031426,0.18007,-0.22169,-0.13976,0.37205,-0.053647,-0.18743,0.21371,
0.077244,0.060132,0.12535,-0.23637,0.13774,-0.030137,-0.37733,0.043378,0.07409,0.44134,0.16419,-0.10052,-0.45951,0.2951,0.099424,-0.080085,-0.53807,0.013087,0.074106,-0.29764,0.15677,0.23826,0.35625,0.31417,
-0.26551,0.12095,0.40573,-0.10266,0.26609,-0.29899,-0.05324,-0.01622,-0.46361,-0.64012,-0.35783,-0.10105,0.372,0.1572,-0.8676,-0.59863,0.60045,-0.17664,0.22653,0.12129,-0.12309,-0.15081,0.2674,-0.23321,
0.046471,-0.0019791,0.44967,0.35242,-0.35772,0.059557,0.027548,-0.17166,-0.048035,0.44168,-0.05591,0.28312,-0.096212,0.11982,0.23419,-0.27155,0.27845,-0.5416,-0.043778,-0.23698,0.75798,-0.10793,0.17179,0.33968,
-0.021729,-0.38789,-0.26692,0.18702,-0.13663,0.32589,0.34843,-0.038608,-0.17146,-0.7877,0.30971,0.61829,0.10514,-0.44784,0.29249,-0.2468,0.69287,-0.39418,-0.4628,-0.17113,0.35075,0.84898,-0.3163,0.3099,
-0.15709,-0.16945,-0.14033,-0.28128,-0.18075,-0.25929,0.33936,0.17634,-0.52742,0.33563,-0.10474,0.028201,0.069382,-0.21165,0.062288,0.66598,0.052819,-0.41297,-0.42553,-0.20732,-0.041611,0.18139,0.2538,0.029044,
0.1118,-0.29904,0.42455,-0.41373,-0.90104,-0.48836,0.48467,-0.43307,0.20671,0.11613,-0.31082,-0.31584,-0.46701,-0.12663,0.37356,-0.54545,0.19571,0.32591,-0.15691,0.091998,0.53817,-0.55637,-0.41617,-0.12797,
-0.18749,0.17199,-0.27726,0.24002,0.27423,0.38938,0.47317,0.26441,-0.030825,-0.29586,0.23677,0.30443,-0.48163,0.05261,0.1583,0.26935,0.22573,-0.50098,0.023458,-0.82083,0.1228,0.38483,-0.022105,-0.43574,
-0.13175,0.29399,0.11195,0.031809,-0.47591,-0.007356,0.16625,-0.13853,-0.23527,-0.15055,-0.21653,0.11339,-0.47771,-0.41548,-0.57603,0.022591,0.18929,0.27024,0.06773,-0.78518,0.18168,-0.27881,0.18319,0.086257,
0.40568,-0.114,-0.14686,0.073623,0.10723,0.14911,-0.12228,-0.36675,-0.86575,0.1789,0.28648,0.17777,-0.0932,-0.10608,-0.32274,0.093644,-0.1479,-0.30962,-0.041556,0.14521,0.011229,0.14677,-0.2599,0.43509,
-0.022088,0.096726,0.098572,-0.046784,0.17135,0.19922,0.3999,0.31713,0.098825,0.08744,-0.26765,-0.68238,-0.19681,-0.0017951,0.0084196,0.13705,-0.16931,-0.01233,0.093332,-0.2691,0.51445,-0.41021,0.39738,-0.53965,
0.25359,0.32518,0.079269,0.050401,-0.27802,-0.46,0.11457,-0.45604,0.067939,-0.072463,0.38375,-0.26994,0.37683,-0.17633,-0.18704,0.62769,0.38771,-0.43519,-0.13772,0.32948,-0.13156,0.0065024,-0.11704,-0.77099,
-0.73298,-0.37445,-0.10413,0.71449,-0.35176,-0.30805,0.17686,-0.11681,0.26434,-0.28877,0.021417,-0.49255,-0.06792,-0.16319,-0.34403,-0.7189,0.16973,-0.080414,-0.21957,-0.8975,0.032298,-0.54124,-0.21753,-0.17245,
0.19003,0.064321,-0.54399,0.75044,-0.040201,0.091143,0.45105,-0.23397,0.0028258,-0.12216,-0.26566,0.41169,0.248,-0.12804,-0.35033,0.53833,-0.27628,-0.026513,-0.04572,-0.23585,0.70653,0.034468,0.074839,0.42098,
0.25951,-0.37698,-0.72818,0.45828,0.15152,0.49588,0.36843,-0.074326,-0.14135,0.27256,0.41758,-0.57697,-0.46731,-0.34315,0.046671,0.48323,0.63483,-0.10327,-0.75594,-0.045612,-0.10151,-0.019571,-0.2411,0.34672,
0.52609,0.21063,-0.087498,-0.4427,-0.079652,-0.53285,-0.2803,-0.24075,0.16912,0.64302,-0.2649,-0.79878,-0.013064,0.061988,-0.21855,0.073672,0.24268,0.030343,-0.066199,0.60094,-0.21101,-0.13524,0.39611,-0.22507,
-0.69532,-0.24518,-0.31906,0.66523,0.85427,-0.090091,-0.092105,0.15223,-0.20553,0.39567,0.0092856,0.48833,0.15153,-0.24999,-0.5482,0.70986,0.55645,-0.62406,-0.84725,-0.18627,-0.23318,-0.22253,-0.31917,-0.070909,
-0.10477,0.15994,0.54613,-0.28615,-0.44907,-0.065947,-0.037302,0.11153,0.019167,-0.17753,-0.19195,-0.49666,0.094753,-0.17729,-0.42765,0.44008,0.17565,0.17318,-0.19775,-0.38276,0.2769,-0.25943,0.05101,0.057534,
-0.20695,-0.087332,0.39111,-0.20948,-0.21996,-0.17298,-0.10442,0.43602,-0.41781,-0.40582,-0.17463,-0.33446,0.30494,0.41683,-0.12887,-0.38005,-0.01689,-0.47168,0.1171,0.24027,0.31474,0.19025,0.5442,-0.41428,
-0.65349,0.48412,0.36774,0.01671,-0.43218,-0.20607,0.012886,0.19776,0.24348,-0.36724,-0.58849,-0.0042465,0.85561,0.46419,-0.11696,0.074427,0.53091,-0.32496,0.18528,-0.34165,-0.056424,-0.27096,-0.35491,0.45065,
-0.089572,-0.2164,0.16805,0.49188,0.10412,-0.2196,-0.1631,0.22975,0.19091,0.37873,-0.044555,-0.26173,0.61498,0.29208,0.25124,-0.25381,0.24946,-0.37044,-0.40091,-0.24982,0.0084003,0.019175,-0.49,-0.26414,
0.43034,0.015509,0.22351,-0.17089,0.25688,0.11237,0.1035,-0.016123,0.21469,-0.2467,-0.45238,0.23979,0.22202,-0.10573,-0.20273,0.20358,-0.82691,-0.19686,-0.098689,-0.40445,-0.036965,-0.028977,-0.25205,-0.093265,
0.23182,-0.13762,0.021587,0.088765,0.30133,0.12172,0.18363,-0.20802,-0.25515,-0.34054,-0.22372,0.35076,-0.1514,-0.52392,0.70819,0.46288,-0.22151,0.39649,0.27635,0.077155,0.19638,-0.17156,0.030603,0.11435,
-0.19783,-0.30941,-0.20511,0.010595,-0.30899,0.11871,-0.032375,0.15074,-0.91303,-0.035213,-0.13283,-0.24188,-0.32472,0.17504,-0.058805,-0.52463,-0.52533,-0.6472,-0.67639,-0.13272,-0.28836,-0.21293,-0.28062,-0.33186,
0.15342,-0.56186,0.33637,-0.33533,-0.43577,0.79857,0.33956,-0.04061,0.56834,-0.056105,0.58035,0.099535,-0.37932,-0.49901,0.041582,-0.39676,-0.34982,0.59381,0.31322,-0.25996,0.37535,0.092153,-0.12068,0.85252,
0.50345,-0.20175,-0.39026,-0.090613,0.10458,0.52023,-0.56815,-0.16975,-0.42076,0.22142,0.018451,0.31518,-0.33331,0.29776,-0.20636,-0.13352,-0.39012,-0.1304,0.03557,0.49902,-0.11109,-0.13745,-0.44494,-0.0054258,
-0.63369,0.093393,-0.31533,-0.16355,-0.014091,0.4889,-0.16531,0.030922,-0.025367,-0.68336,-0.53042,-0.23358,-0.74258,0.16727,-0.068643,-0.33228,-0.11692,-0.30128,0.3794,-0.39388,-0.041903,0.58632,0.15084,0.11868,
0.33155,-0.58439,0.47451,0.21407,-0.16784,-0.74008,-0.18052,-0.36944,-0.054391,0.57321,-0.0082397,-0.58268,0.18527,0.075809,-0.4988,0.44154,0.51898,0.018422,-0.85263,-0.25797,-0.06266,0.62655,0.030373,-0.19296,
-0.70286,0.38014,0.17237,-0.25902,-0.30071,-0.065322,-0.16032,-0.32541,-0.2756,0.22293,0.34381,0.068965,0.34308,0.085068,0.099183,-0.058216,0.96206,-0.24279,-0.15919,0.19959,-0.17164,-0.49756,0.31802,-0.093292,
0.15993,0.19398,0.032663,0.087022,0.21717,0.70742,-0.15904,0.034904,-0.26279,0.15531,-0.45738,0.17387,0.41121,-0.018299,-0.27949,0.99608,-0.40238,0.077156,-0.08854,0.31102,0.54169,0.077408,-0.18626,0.67764,
0.21471,-0.41366,0.058707,0.018095,-0.033207,-0.21826,-0.16718,-0.37086,-0.20143,0.25529,0.42464,-0.40864,-0.16102,-0.17502,-0.26285,0.042141,0.34683,0.40923,0.049598,-0.20141,0.55671,-0.085506,-0.1855,0.089311,
-0.43182,0.62936,-0.42389,-0.32668,-0.25585,0.10117,-0.28953,0.072585,-0.11754,0.12089,0.29579,0.09897,-0.15983,0.065991,-0.10773,-0.054369,-0.19796,-0.11105,0.12518,0.44595,0.011389,0.022517,-0.48192,-0.28053,
0.44512,-0.28888,-0.0093386,-0.085748,-0.011522,0.09971,0.17021,0.11775,-0.16129,0.039267,-0.18493,0.10806,0.24648,-0.024462,0.21038,0.011604,0.49749,0.19058,-0.63584,0.077943,0.038785,0.60984,-0.32728,-0.09455,
-0.037081,-0.026911,0.11295,-0.13289,0.50298,-0.32872,-0.13192,0.97136,0.12259,0.11548,0.4503,-0.091057,-0.25532,0.044021,0.46859,0.73397,0.10623,-0.50743,0.39216,-0.25665,-0.24411,-0.68192,-0.55508,-0.51602,
-0.50752,0.25561,0.014381,-0.10776,0.21486,0.13233,0.040422,0.18745,-0.14146,0.32626,-0.34034,0.1543,-0.40689,-0.057962,0.2822,-0.15898,-0.16777,0.27545,0.1351,0.024355,0.0018298,0.11424,-0.019552,0.068821,
0.69591,-0.0012345,-0.13444,0.4039,0.32261,-0.29727,0.086125,0.10976,-0.18095,0.21388,-0.29289,-0.012946,0.25571,-0.47763,-0.040321,0.051327,0.41028,0.16091,-0.42279,-0.21894,-0.18753,-0.18432,-0.34733,-0.45016,
0.33376,-0.068983,-0.44904,0.47743,-0.16688,0.30548,-0.30262,0.055107,0.41207,0.48964,-0.6302,-0.050795,0.0044962,-0.036616,-0.038795,-0.18716,0.40438,-0.048207,-0.0087559,-0.44645,-0.0024312,0.2087,-0.072672,0.34152,
0.43997,0.25669,0.53231,-0.013244,-0.24912,-0.11955,0.50586,0.11339,-0.028488,-0.18563,-0.33366,0.16785,0.32821,-0.3986,-0.062256,0.14994,-0.82773,0.08206,-0.19475,0.28878,0.058318,-0.37971,-0.46189,0.25299,
0.21099,-0.70779,-0.43266,0.11875,-0.059835,-0.17489,0.045327,-0.31009,-0.34531,0.22791,0.53866,-0.10503,-0.28919,-0.30368,0.33272,0.22821,-0.62396,-0.042573,0.32917,-0.11064,-0.075626,-0.21079,-0.20451,0.29404,
0.15209,0.37086,-0.70661,-0.34179,0.30179,0.0084476,-0.52377,-0.12602,0.012181,-0.0076189,-0.0052921,-0.15306,0.11729,-0.013066,0.23569,-0.16197,0.029674,-0.35751,0.0036738,-0.019942,-0.24726,0.20166,-0.63681,-0.37366,
0.2907,-0.23257,-0.49106,0.23339,-0.18276,-0.34097,0.075367,-0.061317,-0.79333,0.39157,0.18228,0.24028,0.096745,0.084614,0.059413,0.7136,-0.10615,-0.25537,-0.25285,-0.027633,0.19176,0.21612,-0.43527,-0.23372,
-0.39865,-0.03531,0.013567,-0.30369,-0.16922,-0.14892,0.1143,0.5971,-0.21014,0.11516,0.15452,-0.16701,0.26166,0.52335,-0.20506,0.10376,0.078289,0.242,-0.52451,-0.55063,0.40497,0.41467,-0.061112,-0.16067,
0.46599,0.0069414,0.22524,0.46226,0.3035,-0.38417,0.26325,0.41573,0.0087303,-0.075124,0.56715,0.067931,0.25123,-0.1084,-0.3016,0.12651,0.36114,0.18061,-0.5279,0.29045,0.024802,-0.51518,-0.10519,0.16801,
-0.61352,-0.14887,-0.20439,-0.22464,-0.093221,0.80662,-0.060167,0.33757,-0.023852,-0.062222,-0.31055,0.50025,-0.60228,-0.39656,0.52874,-0.44855,-0.39238,-0.59432,0.25039,0.215,-0.13632,-0.38146,0.18078,0.74236,
0.042177,-0.066719,0.20507,-0.2869,0.11526,0.029527,0.55019,0.47531,-0.32318,0.20587,0.1638,0.095544,-0.31235,-0.25752,-0.5828,0.11605,-0.37473,-0.016566,-0.37231,-0.40928,0.33393,-0.014003,0.019182,-0.73856,
0.24858,0.3069,-0.16981,0.057798,-0.1619,0.18641,0.35688,-0.18641,-0.094799,0.241,-0.12348,-0.38878,0.025556,0.0042039,0.0056164,0.0059549,-0.14141,0.14004,-0.34075,-0.079692,-0.3852,-0.40964,0.42575,0.19944,
0.49076,-0.15766,0.25878,-0.014321,-0.23394,-0.14191,-0.067062,0.028737,0.084786,0.12726,-0.24162,0.093193,-0.49753,0.11909,-0.084045,-0.44859,-0.51845,0.54286,-0.14249,-0.051757,-0.11356,-0.21694,-0.31631,-0.029617,
-0.043015,-0.61081,0.031401,-0.32792,-0.25776,-0.37955,-0.64407,-0.17242,-0.3918,0.18074,-0.51142,-0.5858,0.11969,0.1236,-0.53109,0.18955,-0.14243,-0.4062,-0.67307,-0.074644,-0.85212,-0.39603,0.015465,-0.43065,
-0.13208,-0.20718,0.17264,-0.64145,0.24951,4.4666e-05,0.43577,0.32462,0.58119,-0.57395,0.31499,0.50224,0.14195,-0.29065,-0.078455,0.14241,0.11054,0.61852,-0.26026,-0.59179,-0.34156,-0.67255,-0.35055,0.47853,
0.30627,0.24534,-0.64534,-0.35051,-0.27053,0.30479,-0.4079,-0.43005,-0.19391,-0.30313,-0.31849,-0.096608,-0.33008,-0.087511,-0.18212,0.0052011,0.94153,0.27771,-0.092953,-0.65477,0.11451,-0.41993,-0.43474,-0.40593,
0.23323,0.55451,-0.29594,-0.44209,-0.081226,-0.29641,-0.28076,-0.34174,-0.15402,-0.028343,-0.055211,0.21414,-0.14053,-0.36007,0.32239,-0.0073673,-0.26644,-0.28973,-0.35092,0.53879,0.77316,-0.09427,0.096262,-0.50616,
-0.10365,0.60689,-0.12712,0.64566,0.26218,-0.3253,-0.18598,0.6169,0.43333,-0.39653,-1.0077,0.047501,-0.25417,-0.35677,-0.13627,-0.35344,-0.20445,0.30453,0.44576,-0.21263,-0.13259,-0.58278,-0.12576,0.19676,
0.11948,-0.57615,-0.010928,-0.12065,-0.071736,-0.14385,-0.32073,0.56238,0.45771,0.42575,-0.19887,0.032735,0.4504,0.12381,0.25622,0.18145,0.45949,-0.46898,-0.23741,-0.013217,0.39613,-0.070866,-0.011116,0.26562,
0.50547,-0.090364,0.65213,-0.1348,-0.072997,-0.010853,0.016913,0.718,0.27425,0.18164,-0.41333,0.5018,0.49866,-0.12208,-0.22724,0.27099,-0.62623,-0.52666,-0.20196,-0.52926,0.2273,0.095276,-0.10983,-0.47009,
-0.15477,0.10004,0.020249,0.054853,-0.094079,0.3604,0.45136,-0.26346,-0.4536,-0.042364,0.10016,0.21456,-0.48607,-0.15445,0.74476,0.18552,0.23051,-0.35151,-0.011302,0.092393,0.17122,-0.37409,0.50002,-0.26973,
0.12168,0.49981,-0.30438,-0.45378,0.19347,-0.17301,-0.17051,-0.23581,-0.14074,-0.19816,0.17257,0.32911,-0.37984,-0.19687,0.027561,-0.37537,0.31417,0.29645,0.43195,0.43263,-0.048178,0.10071,-0.02701,0.38248,
0.28897,-0.19326,-0.033551,0.35599,-0.24501,-0.030619,-0.11447,-0.0014154,-0.5919,0.11619,0.011257,-0.20303,0.30068,0.77384,-0.10392,0.077735,0.068203,-0.079647,0.10772,0.36833,0.35825,0.7253,0.44663,-0.2675,
-0.18006,-0.029035,0.37753,-0.33861,0.39589,-0.20905,0.065923,0.67797,0.60981,0.018211,0.024126,0.38013,0.45739,-0.045578,0.08436,-0.10381,-0.20873,0.31995,0.20521,0.019768,0.17695,0.052433,0.046824,0.69416,
-0.25009,-0.51,0.064884,0.19651,0.14033,-0.2438,-0.10794,0.68415,-0.14257,-0.27882,0.23238,-0.90624,-0.15839,-0.43055,-0.33212,0.24315,0.56747,-0.22535,0.29311,-0.20435,-0.11348,-0.073412,0.45791,-0.70901,
-0.27644,0.030687,0.11202,0.44318,-0.3871,-0.098427,0.040815,-0.53285,-0.46847,0.016233,0.41679,0.095924,0.88821,0.51413,0.19084,0.2798,0.33725,-0.89206,-0.053971,0.42609,0.36081,-0.10313,0.07776,0.14378,
-0.27593,-0.26485,0.44638,1.1548,-0.044892,0.087483,0.12696,0.095162,0.16203,-0.36113,-0.20204,0.2215,-0.4474,-0.80756,0.12483,-0.10592,0.11424,-0.059008,0.3161,-0.091214,-0.59017,-0.035676,0.22586,-0.45059,
-0.066508,0.23332,-0.14407,0.298,0.1282,0.59398,0.45908,-0.22719,-0.16479,0.12009,0.73205,-0.27904,-0.57937,0.73899,-0.32715,-0.096432,0.33593,0.18528,-0.067323,0.47745,0.16029,0.12049,0.18507,0.51082,
-0.5922,-0.4271,0.15236,-0.046993,0.33,0.35117,-0.12703,0.29777,0.19205,0.63405,0.092901,-0.22163,0.2586,0.013697,-0.33525,-0.5535,0.21768,-0.122,-0.026501,0.15232,-0.0079855,0.10603,-0.7276,-0.03393,
0.30631,-0.54557,0.52871,0.12539,-0.074935,-0.53766,-0.033983,0.054139,0.051614,-0.16058,-0.30962,-0.10935,0.48725,0.83739,-0.10413,0.32796,-0.062047,0.16386,0.22217,-0.081704,-0.090079,0.10082,-0.15779,0.10714,
-0.34188,0.24494,-0.34064,0.42925,0.038327,-0.3664,0.21469,-0.73422,-0.26467,-0.02813,-0.29001,-0.16817,-0.088246,-0.20502,0.11793,0.27076,0.41682,-0.36837,-0.40142,-0.066334,-0.036822,-0.3155,0.19082,-0.22801,
-0.19206,0.3402,0.2757,-0.21466,0.14157,-0.093723,0.54399,-0.27484,0.12424,-0.16694,-0.076113,0.13901,-0.20005,-0.58769,-0.33173,0.48481,0.20234,-0.20813,0.23806,-0.1654,0.53281,0.3616,0.33172,-0.11852,
0.4525,-0.46344,-0.22591,-0.57407,0.17921,0.46556,-0.3889,0.15046,0.19942,-0.034282,0.50792,-0.36633,-0.04858,-0.45052,-0.39349,0.18362,-0.081976,0.098282,-0.19899,0.22928,0.18355,-0.17006,-0.25689,0.031324,
-0.31413,-0.34797,-0.26836,-0.40586,0.26795,0.053168,-0.56129,-0.33713,0.34029,-0.13783,-0.10876,0.081321,-0.10608,0.34259,0.10608,-0.28391,-0.31275,0.060413,-0.13288,0.3034,-0.11241,0.019646,0.37741,0.083296,
-0.60976,0.12608,-0.11786,0.061451,0.18136,-0.22673,0.027884,0.10885,0.34775,-0.016172,0.17767,-0.28786,-0.39129,-0.05665,-0.059158,-0.2359,-0.36369,0.60408,-0.42255,-0.80424,-0.14933,-0.3677,-0.39407,-0.60523,
0.19007,-0.45746,-0.54418,0.37489,-0.25231,-0.55882,0.086553,-0.56979,-0.050088,-0.4095,-0.12003,0.11787,0.45427,0.4534,-0.015853,-0.21285,0.12344,0.25474,0.40945,-0.030877,0.12589,-0.67255,0.11503,0.46599,
-0.265,0.074731,-0.26429,-0.29494,-0.078274,-0.2738,-0.35451,0.7006,0.35851,-0.035553,-0.35013,-0.24461,-0.49487,-0.017488,-0.48816,-0.49888,0.17291,0.0036781,-0.30323,0.017264,-0.034366,0.29155,-0.59107,-0.062993,
0.15864,-0.32922,0.0053831,-0.62677,-0.12944,-0.42089,-0.24656,-0.35882,0.20062,0.56831,-0.50152,-0.42341,0.22215,-0.24319,-0.13189,-0.16734,0.032207,0.070575,-0.29439,0.37432,-0.15148,-0.22611,-0.10505,0.12563,
-0.067815,-0.013914,-0.58833,0.21945,0.145,0.10169,0.097913,0.26219,0.21574,0.41019,0.38213,0.47607,0.18521,-0.24724,-0.30539,1.1805,0.22696,-0.22076,-0.75029,-0.22784,-0.55335,-0.75124,-0.23801,-0.23878,
-0.21158,0.61988,0.22729,-0.38957,-0.29169,-0.66633,-0.44313,0.22999,0.42555,0.01979,0.047921,-0.11682,0.057204,0.29498,-0.38186,0.46821,0.26619,0.70061,-0.1134,-0.048676,0.094006,0.15431,0.16803,-0.34798,
0.33433,-0.36804,0.32483,0.035266,-0.59042,-0.085,0.11173,-0.21541,0.31829,-0.15933,0.53536,-0.25069,-0.12291,0.1537,-0.20202,0.61052,0.26305,-0.23519,-0.13951,0.061562,-0.1125,-0.10178,-0.12619,0.045626,
-0.70822,-0.12997,0.39684,-0.29501,0.11808,0.34247,0.12746,-0.10471,-0.15693,-0.058896,0.17045,-0.11763,0.33729,0.50159,0.040301,0.34256,-0.22432,0.06865,0.31047,0.014009,0.086296,0.31528,0.33043,0.58634,
0.22097,-0.082099,0.37702,0.093175,0.4463,0.11584,0.17112,-0.021909,-0.15171,0.78535,-0.33892,-0.48558,0.077519,0.39943,-0.017807,0.081636,-0.08473,0.083028,0.42331,0.0085366,-0.36679,-0.088254,0.046848,0.097838,
-0.16857,0.042094,0.44142,0.41885,0.2139,-0.43082,-0.13538,0.10937,0.25184,-0.28522,-0.029119,0.018948,-0.12056,0.079886,0.034745,-0.047343,-0.13284,-0.29192,0.029236,0.17166,-0.071774,0.70465,-0.030682,0.051588,
0.10049,0.41092,0.025945,0.43896,-0.57872,0.3906,0.13821,-0.30753,-0.20369,-0.079433,0.2158,0.17699,0.3023,-0.55707,0.022706,0.99439,0.27277,0.30946,0.21355,-0.16876,0.20228,0.26456,0.63576,0.45068,
-0.10185,-0.28499,-0.22431,-0.074354,-0.20018,0.0065475,0.23143,-0.48333,0.10628,0.50944,0.099272,-0.015244,-0.40407,-0.48223,0.52308,-0.35128,0.24459,0.32427,-0.14961,0.30977,0.34253,0.51224,0.34387,-0.38053,
-0.25776,0.49384,0.66654,0.24813,-0.12079,0.19227,-0.36317,0.83164,0.065227,0.054926,-0.18939,0.12346,0.15033,-0.30589,-0.22353,0.13447,0.00065653,0.20102,0.42794,0.14977,-0.096679,-0.37934,-0.22874,-0.16163,
-0.024762,0.62405,-0.45925,0.31124,-0.2029,-0.3784,-0.00039065,-0.019337,-0.052866,0.15396,-0.10227,-0.17822,0.01849,0.2245,-0.33282,-0.14529,0.25739,-0.26256,-0.015596,0.3736,-0.50623,-0.014769,0.21232,-0.26998,
0.265,-0.48688,-0.16354,0.3568,0.61408,0.29821,-0.030201,0.37415,0.24067,0.031816,0.34893,0.069885,0.021506,-0.36749,0.50734,0.40189,-0.27622,0.33062,0.12897,0.14731,0.10754,0.10067,-0.53405,-0.13314,
0.29478,-0.6921,-0.58707,-0.26424,0.48527,0.30445,0.13112,-0.28204,-0.072725,-0.13202,0.20712,-0.20021,-0.34177,0.23874,0.33831,-0.20862,-0.28347,-0.12236,-0.37338,-0.14749,-0.27388,0.02325,0.38099,-0.38367,
0.3863,-0.12319,0.067615,-0.062575,0.32659,-0.38981,-0.10555,-0.086937,-0.079262,-0.052364,0.28329,-0.074022,0.07515,-0.021896,-0.26476,-0.39342,0.18992,0.71578,-0.33409,-0.52165,0.22168,0.44227,-0.14209,0.068402,
0.35941,-0.072533,0.062253,0.41657,-0.1988,0.040973,0.3993,0.051413,-0.50935,0.089338,-0.39402,0.43161,0.47718,-0.16612,-0.072,0.36772,-0.23306,-0.042322,-0.21791,0.44695,0.045065,-0.6789,-0.39257,0.78983,
0.42216,-0.47195,-0.42416,0.28548,-0.55064,-0.31101,-0.21115,0.059411,-0.12848,0.029626,0.023967,-0.09983,-0.6592,0.128,-0.0025129,0.075321,-0.69243,0.13348,-0.19359,-0.52545,0.042407,0.014982,-0.21106,0.52498,
0.20076,-0.12546,0.23914,-0.24033,-0.29451,-0.21159,0.023057,-0.1301,-0.65388,0.15329,0.097981,-0.26234,-0.24753,-0.50268,0.07107,-0.061313,-0.36081,-0.11892,-0.75733,0.072985,-0.18227,-0.39033,-0.25862,-0.26089,
0.024811,-0.5758,0.45053,-0.27016,-0.11561,0.59657,0.14465,0.033571,0.76001,0.26937,0.47843,0.38566,0.028484,-0.068684,0.45593,-0.026168,-0.11607,0.75949,0.23045,0.20271,0.40094,-0.33901,0.065074,0.77658,
0.27492,-0.32296,-0.30998,-0.46244,0.10733,0.13974,-0.43987,0.056066,0.72384,-0.31084,-0.33859,0.15187,-0.45957,-0.016495,-0.49548,-0.22752,0.48031,0.50044,-0.056937,-0.050365,0.47441,-0.29428,0.23862,-0.1141,
0.39196,-0.067662,0.20324,-0.43504,0.3587,0.021927,-0.18426,0.23689,0.60414,0.39126,0.39758,0.071309,-0.069592,-0.029639,0.32867,-0.012851,0.061879,0.083788,-0.32072,0.017625,0.52615,-0.46854,-0.30309,-0.307,
-0.76749,0.27079,-0.27655,0.20597,0.19419,-0.029738,-0.36873,-0.024916,0.039278,-1.0252,-0.42257,0.2873,0.086138,-0.24961,0.051359,-0.31806,-0.26227,0.23821,0.42164,0.20079,-0.13334,-0.45956,0.39831,0.558,
-0.087789,-0.41238,-0.091924,-0.30473,0.55869,-0.36642,0.39118,0.15582,-0.20012,0.069004,-0.12282,-0.010824,-0.25155,0.39038,0.17403,0.15551,0.23944,-0.56614,-0.090481,0.67955,-0.35114,0.0062214,0.18796,-0.60099,
-0.025462,0.0071285,0.26194,-0.66652,0.32623,0.46267,-0.35822,0.060888,0.44853,0.44827,0.35053,-0.46504,-0.42884,0.30267,-0.029703,-0.089287,-0.069991,-0.26785,-0.27973,-0.14107,-0.42862,0.31745,0.091709,-0.37475,
-0.14311,0.5719,0.55633,0.00089661,-0.07394,0.6472,0.26992,-0.12456,-0.47348,-0.30486,-0.49531,0.30393,-0.00015342,0.17498,0.16803,0.16993,-0.61194,-0.1118,0.23291,-0.067606,0.28458,0.32263,-0.080824,0.051302,
-0.2748,0.46908,0.32619,0.58185,0.13639,0.31705,0.41133,0.12119,0.88385,-0.79482,-0.014404,-0.0094329,0.092281,-0.031193,-0.18701,-0.21488,0.34218,0.082829,0.29402,-0.49517,0.086429,0.30739,-0.29363,0.50018,
0.14403,0.24725,0.54759,-0.05644,0.14127,0.14392,-0.31756,-0.061016,-0.5945,-0.095309,-0.10576,0.13192,0.032372,-0.24555,-0.45207,-0.068847,0.20887,-0.23778,0.62432,-0.17096,0.33799,0.37728,-0.20166,-0.18177,
-0.16824,0.074895,-0.11105,0.42168,-0.085859,0.0053247,0.5271,0.043346,-0.44469,0.23671,0.21737,-0.25734,0.082838,-0.41289,0.43767,-0.47516,0.27349,-0.063497,0.29578,-0.50633,-0.061731,0.045413,-0.33992,-0.40106,
-0.0098173,0.25931,-0.31793,-0.42345,0.24768,-0.29516,0.17259,0.0057012,-0.1709,-0.44434,-0.58085,0.29273,-0.022375,-0.11298,-0.26605,-0.34156,0.38602,-0.22005,-0.31829,0.24436,0.14019,-0.42048,0.17022,0.16499,
-0.31239,0.30508,0.55553,0.40943,-0.097054,-0.44191,0.039777,0.39813,0.55232,-0.35234,-0.29211,-0.0016137,0.20234,-0.37396,-0.17236,-0.2252,-0.12713,0.087086,0.36674,-0.43737,-0.15864,-0.3052,0.055184,0.5161,
0.32825,0.16995,-0.24374,0.1994,0.036348,0.30343,-0.27552,-0.095987,0.12984,-0.27208,0.2365,-0.36357,-0.043575,0.090713,-0.23284,-0.19887,-0.83035,0.35647,-0.44554,-0.85424,-0.2366,-0.21915,-0.20039,-0.016565,
-0.34617,-0.66446,-0.45211,0.19729,-0.36427,-0.63613,-0.099467,-0.78989,-0.047684,-0.83395,0.47114,-0.20452,-0.19381,0.57899,0.37587,0.068102,0.85536,-0.27699,0.28968,0.27273,-0.057454,-0.33434,0.18244,0.041808,
-0.38198,1.0101,0.086283,-0.54423,0.052211,-0.097569,-0.10206,0.39109,0.54577,-0.13545,-0.53343,-0.30364,-0.13773,0.047372,-0.50459,-0.56315,-0.30166,-0.13852,-0.18672,0.16106,-0.64679,0.3797,-0.53599,-0.20013,
0.58308,-0.25011,0.053971,-0.68355,-0.23721,-0.18872,-0.31448,-0.21826,-0.56541,0.49961,-0.37831,-0.78399,0.162,-0.41611,-0.43912,-0.21594,-0.25447,-0.47315,-0.49922,0.45292,-1.0744,-0.36183,0.28234,-0.68049,
-0.10371,-0.64369,0.23625,-0.18327,-0.10736,0.22906,0.25852,-0.16527,0.57287,-0.30109,0.27341,0.46366,0.15865,-0.27966,0.19688,0.48125,-0.15408,0.60594,-0.68021,-0.30093,-0.13492,-0.091633,-0.20844,0.49183,
0.4298,-0.19908,-0.12738,-0.6411,-0.16291,-0.0565,-0.28781,-0.15418,0.055635,-0.23623,-0.3222,0.037512,-0.38107,0.010517,-0.57134,0.22144,0.27035,-0.097995,0.13685,0.69483,0.12444,-0.24407,0.034802,0.25035,
0.30963,0.21717,0.066249,-0.12425,-0.15641,-0.23418,-0.11361,0.14821,-0.11755,-0.29952,-0.047417,0.11068,0.037528,-0.43984,0.091811,0.032979,-0.31945,-0.18618,0.56272,0.19783,0.038487,-0.032003,0.21436,-0.034486,
0.0052089,-0.018977,0.12442,0.037961,-0.17344,-0.096324,0.058069,-0.35602,-0.18717,0.16122,-0.010608,-0.1503,0.066469,-0.2645,-0.3475,-0.0025212,0.16631,0.30237,-0.044916,-0.14043,-0.067518,-0.3682,0.044355,0.22747,
0.2457,-0.15607,0.16585,-0.15398,0.28981,-0.29925,0.00019041,-0.096369,0.0017136,0.26331,-0.18881,-0.096155,-0.20819,0.14642,0.43808,-0.26446,-0.49966,-0.14012,0.025405,0.13301,0.082129,0.30921,0.097829,-0.19401,
-0.20592,0.6524,-0.012226,-0.18219,0.22469,0.030728,-0.45438,-0.067927,0.49716,0.50991,-0.31912,-0.27025,-0.10611,-0.18208,-0.10259,0.12847,-0.13827,0.033288,-0.19754,-0.24164,0.33168,0.14446,-0.15708,0.20369,
0.36352,-0.28324,0.022754,0.049333,0.015518,0.34078,0.46594,0.21867,-0.4488,-0.76085,0.41168,0.10223,0.10717,0.34005,0.37628,-0.83903,-0.25245,0.17149,-0.18661,0.18681,-0.72219,0.071159,0.030994,0.26775,
-0.44615,0.12743,0.053331,-0.038654,-0.11429,-0.036096,0.40729,-0.32414,-0.63484,-0.050547,-0.12328,-0.041226,0.42255,0.31123,0.22885,-0.033246,0.05265,0.17824,-0.025814,-0.015208,0.20556,0.034124,-0.35411,-0.14866,
0.65579,0.54144,-0.011125,-0.14208,-0.033263,-0.25805,0.056724,0.39851,-0.30565,0.085517,-0.1467,-0.22397,-0.078207,-0.21544,-0.12311,-0.14159,0.15245,-0.13692,-0.028561,-0.07082,-0.17967,0.18235,-0.29751,0.45998,
-0.11458,-0.80049,0.21389,-0.014351,0.10009,0.029598,0.32532,-0.74244,-0.14962,0.15474,-0.14972,0.18124,-0.38086,-0.090516,0.17581,-0.044963,0.054381,-0.011981,-0.3599,-0.25366,-0.24534,-0.1234,-0.0092894,-0.021037,
-0.61075,0.01083,-0.09523,0.0013858,0.17091,0.087296,0.059687,-0.20068,0.29462,-0.0014763,0.042024,0.11061,0.6365,0.126,0.072492,-0.24324,0.15408,-0.089502,-0.062896,0.36987,0.053378,0.034997,0.074386,0.22457,
-0.39308,0.2649,0.093903,-0.40892,-0.12766,-0.0087492,-0.038909,0.094995,-0.024912,0.034491,-0.12303,0.023828,-0.31648,0.088881,-0.16347,0.58663,-0.018507,-0.46755,0.19054,0.0025769,0.0868,0.028199,0.12751,0.2036,
-0.11742,0.50457,-0.06314,0.1082,-0.28143,-0.10367,0.086649,0.040761,0.21764,0.1866,-0.22005,-0.13729,-0.31901,0.037597,-0.31802,0.04788,-0.17976,-0.18875,0.07296,-0.0089186,0.34343,-0.12665,-0.15776,-0.10782,
0.051705,0.023158,0.0953,0.10086,0.71287,0.30982,0.34625,-0.21207,-0.081814,-0.29904,0.062836,0.34198,-0.075292,0.10179,0.028978,0.038093,-0.50285,0.25643,0.037314,-0.09881,-0.17905,-0.15472,0.16769,0.023612,
0.016598,0.01688,-0.10336,0.080564,-0.50133,-0.052508,-0.10035,0.1913,0.10999,0.17425,0.099414,-0.0991,-0.12476,-0.033124,0.16063,0.12383,-0.047621,0.61953,0.056016,0.18366,-0.38147,-0.088355,0.27217,0.13286,
0.16965,-0.16289,-0.38477,0.12095,-0.39881,-0.066736,-0.60672,-0.023276,0.27504,-0.050889,0.04291,-0.060794,0.091923,-0.052546,-0.55755,0.0090533,0.26558,0.034228,-0.15565,-0.15953,0.25433,0.05985,0.31677,-0.14141,
-0.41449,-0.18725,0.13566,0.21788,-0.11724,-0.061656,0.03689,-0.17009,-0.19839,0.31017,0.28765,-0.15427,-0.084927,0.27027,0.29296,0.14815,-0.32179,0.030824,0.062066,0.030269,-0.30809,0.002549,0.033646,0.16858,
0.3826,0.175,-0.023377,-0.03605,0.046802,-0.046574,0.22583,0.21452,0.070603,0.084138,0.13271,0.073189,-0.19357,0.0012335,0.42321,0.45735,-0.029438,-0.19399,-0.27808,0.36369,-0.19927,-0.081385,-0.2653,-0.00088837,
0.169,-0.0078724,-0.041372,-0.045889,-0.097593,-0.051552,-0.44105,0.044881,0.0061297,0.031625,-0.30185,0.0021077,-0.049919,-0.015576,0.10434,0.48027,-0.42541,0.097254,0.18882,0.038479,0.00021993,-0.092993,-0.045493,-0.22079,
0.16553,-0.054723,0.35138,-0.10827,0.084764,0.27016,0.15584,0.043396,-0.19348,0.03691,0.25537,0.060635,-0.043227,-0.20871,0.10421,0.3163,0.1942,0.28823,-0.12663,0.18112,-0.28377,-0.14691,0.11256,0.0080452,
0.054454,-0.58543,0.025272,0.12342,0.085351,-0.016165,0.55705,0.30478,0.048592,-0.23043,0.24965,-0.051574,0.19942,0.077584,0.060088,-0.079974,0.10814,0.088063,-0.051775,-0.26496,-0.31105,0.17066,-0.20022,0.42995,
-0.54525,-0.04551,-0.50523,0.13277,-0.30809,-0.10585,-0.22577,0.60394,-0.22298,0.0531,-0.075698,0.14382,0.23747,-0.0026896,0.16011,-0.17632,-0.0045035,-0.58516,0.63381,0.147,0.14111,0.3173,0.09783,-0.17367,
-0.47598,-0.12307,0.49627,-0.10238,0.29014,-0.15814,-0.17017,0.17576,0.27587,0.0083878,-0.29626,-0.17894,-0.30117,0.022099,0.012081,-0.011631,0.096138,-0.40221,0.24759,-0.14508,0.15247,-0.26108,-0.50166,-0.40838,
-0.22311,-0.038564,0.61938,0.22878,0.38375,0.0071035,0.080914,0.10646,0.03466,0.12809,0.0023013,-0.012411,-0.11763,-0.0041308,0.31295,-0.051003,-0.047513,0.0094001,0.0024068,-0.053038,-0.18937,-0.14398,0.064922,0.039046,
0.10501,-0.016263,0.10225,0.10124,0.2223,-0.040359,-0.056027,-0.097727,0.3273,-0.26786,-0.2567,0.19562,-0.0058548,0.10361,-0.069177,-0.060579,-0.23311,0.0814,-0.013641,0.088648,0.1129,-0.5752,0.087137,-0.014796,
-0.070236,0.16381,0.23466,0.14531,-0.25876,-0.17737,-0.016819,-0.027583,0.0062709,-0.30245,0.19394,-0.070978,0.18019,-0.038191,-0.49037,-0.11118,-0.21117,-0.07417,0.6448,-0.0042907,0.31415,-0.11099,0.25953,0.11424,
0.15769,0.1192,0.020661,0.12852,-0.078942,-0.07667,0.5199,0.0094684,0.094668,-0.18123,0.35378,0.0053781,-0.12617,-0.078333,-0.050449,-0.32517,0.34483,-0.16886,-0.043469,0.022211,0.090588,-0.099632,-0.068267,0.012925,
0.23923,0.026999,-0.5649,0.16042,-0.1245,-0.24809,0.00087949,-0.21381,0.29447,0.32539,-0.32955,-0.019223,0.38653,-0.30411,0.012912,-0.10731,-0.15905,0.022675,0.052785,0.20411,-0.040352,-0.49231,-0.096643,0.064447,
-0.016564,-0.17948,0.055431,-0.19534,0.33644,0.15843,-0.24602,-0.20482,-0.032556,0.21898,0.19687,-0.19435,0.24103,-0.089736,0.15199,0.048385,0.18083,0.1481,0.070408,0.1046,-0.11538,-0.092766,0.30614,-0.22533,
0.053571,-0.15982,0.50613,0.11318,-0.22414,0.0026167,-0.045837,-0.21475,0.092612,-0.046061,-0.085107,-0.23169,0.049739,0.093301,-0.062284,0.17688,0.23196,0.078676,-0.4522,0.10868,-0.36352,-0.33477,-0.17225,-0.10277,
0.71296,0.35804,-0.25664,-0.0046938,0.33481,0.15455,-0.13526,-0.58521,-0.18207,0.089598,-0.019534,-0.057005,0.30963,-0.2024,-0.070767,0.22704,0.037894,0.25438,-0.28832,-0.13226,0.032828,0.053556,-0.0014864,0.0037138,
0.10094,0.20302,-0.35371,-0.15255,0.19168,-0.15549,0.34822,0.058268,0.10917,0.018293,-0.051666,0.15819,-0.099352,-0.20333,0.2055,-0.16277,0.046862,-0.22337,0.23408,-0.067566,-0.28054,-0.034363,-0.13379,-0.1812,
0.064332,0.079394,-0.17609,-0.61427,-0.35317,0.10281,-0.034557,0.13167,0.26482,0.20351,-0.13572,-0.01137,-0.16063,-0.28913,-0.27824,-0.0097981,0.49944,0.093222,-0.14806,0.037995,0.058178,0.57665,0.059909,-0.81177,
-0.15171,0.11708,-0.21327,-0.089472,0.44861,0.51165,-0.29029,0.017167,0.015325,0.12106,-0.26968,-0.19994,0.14365,0.19214,0.033668,-0.036,0.13935,0.32038,-0.34773,-0.15138,-0.22704,0.44209,-0.027091,0.089462,
-0.013275,-0.25392,0.28313,0.22673,0.0086805,-0.039939,-0.062273,-0.072879,0.010466,0.22171,-0.047677,-0.11682,-0.19504,0.051787,0.036277,0.035411,0.0093152,-0.070471,0.08339,-0.70017,-0.54166,0.29869,-0.013101,-0.013541,
-0.017528,0.052575,-0.23757,0.064475,0.39459,-0.079565,-0.23836,0.62912,0.081834,-0.71296,-0.088001,-0.0023278,0.044657,0.58328,0.025041,-0.59845,-0.44574,0.050657,0.0072916,-0.099753,0.48282,0.93818,-0.646,0.16361,
-0.07948,0.12824,-0.38913,0.071496,0.16336,0.4532,-0.11323,0.020681,0.21981,-0.12836,-0.37497,-0.099781,-0.26149,0.45815,0.11034,-0.25717,-0.2422,-0.30024,0.34567,0.09322,0.28183,0.13755,0.0067556,-0.15682,
0.20429,0.63997,0.031576,-0.1583,0.18069,0.14823,-0.37861,-0.17466,0.21224,-0.065741,-0.20712,-0.4222,-0.4826,0.27512,-0.16136,0.1601,-0.0067311,0.00086669,-0.32985,0.19719,0.66569,0.048894,0.11309,0.40169,
0.34961,-0.69063,-0.04474,0.18891,-0.0096356,0.55312,0.39441,-0.49649,-0.46852,-0.20797,-0.097938,0.043205,0.32649,0.49042,-0.40593,-0.21221,-0.28212,0.30848,0.079756,0.29281,-0.26091,0.13585,0.17265,0.13184,
-0.1227,0.052453,-0.44525,-0.89815,0.34935,0.43704,0.088613,-0.11881,-0.23789,-0.38885,1.1144,0.30057,0.12634,0.49615,0.017107,-0.16058,-0.32925,0.46771,-0.14515,-0.36464,-0.19122,0.33309,-0.17164,-0.18598,
1.032,0.43774,-0.55216,-0.54905,-0.62982,-0.18762,-0.27146,0.85887,0.32299,0.0036978,-0.31565,0.30571,1.0835,0.27336,-0.0067468,1.0478,0.43995,0.084401,0.086848,0.25448,-0.18402,0.96037,0.29361,0.59819,
0.13111,-0.60987,0.20723,0.17045,0.056449,4.26e-05,0.82973,-0.55807,-0.32702,0.26772,0.092636,0.18449,-0.65414,0.50727,-0.22449,0.37872,-0.36434,-0.18244,-0.0083738,-0.27312,0.2156,0.1158,-0.14166,0.15318,
0.043706,-0.62976,1.0847,0.16616,0.12095,0.72227,-0.076861,-0.33298,-0.013143,0.1622,-0.34698,-0.02335,-0.14665,0.17021,0.24053,0.0038282,0.3694,0.14988,-0.93259,-0.57203,-0.46513,0.23578,-0.01912,-0.003978,
0.17154,-0.21048,-0.026419,0.044987,0.19902,0.24466,-0.18378,0.62563,-0.014376,0.1275,-0.12451,0.16654,-0.081042,0.16942,0.0029455,0.25688,0.46286,-0.12022,0.22586,0.26298,0.081292,-0.15655,0.54545,-0.63173,
-0.17222,-0.21268,-0.093482,-0.12333,-0.18033,0.74775,-0.13751,0.093355,-0.31466,-0.11117,0.059874,-0.76704,-0.061103,-0.13992,-0.026579,0.065173,0.083271,-0.46736,0.62459,0.02131,-0.04703,-0.076051,-0.11428,-0.067588,
-0.019052,0.021124,-0.096181,0.079648,0.017386,0.55601,0.37027,0.17523,0.081377,-0.0096161,-0.26027,-0.12188,-0.35735,0.40211,0.013238,-0.50887,0.14765,0.028611,-0.080283,-0.15182,-0.20423,0.1972,0.14044,-0.14484,
0.21007,0.17749,-0.15973,0.11926,0.029245,-0.10554,-0.25387,0.19514,0.24325,0.14745,0.12622,0.55712,0.13231,-0.23356,0.45924,0.11791,-0.090879,0.10069,0.01574,-0.20118,0.098843,0.49142,0.060773,0.094997,
-0.20614,-0.075458,0.038042,0.03712,-0.082119,-0.06751,-0.11174,-0.16901,-0.19407,-0.12424,0.31741,-0.20166,-0.40532,-0.50493,0.010685,-0.25421,0.097482,-0.041283,0.054437,0.12165,0.053284,0.13433,0.16721,-0.080826,
-0.053138,0.058245,0.36591,0.025034,-0.14132,0.41923,0.052082,-0.34447,0.17173,-0.06118,-0.14506,-0.141,-0.2511,0.12712,0.22643,-0.39029,-0.023452,0.14484,-0.082025,0.4728,-0.17723,0.05769,-0.23117,-0.052923,
-0.33719,0.036109,0.19771,0.45048,0.10104,0.13397,0.24105,0.29731,0.080916,0.0025136,0.26088,-0.29687,0.11924,-0.38451,0.0058482,0.2659,-0.035778,-0.0094439,0.13706,0.49398,0.0094152,0.03511,-0.11404,0.11243,
-0.060875,0.16453,-0.093763,-0.55398,-0.15946,-0.55615,0.032212,-0.11389,0.019028,0.057129,0.070303,0.15167,-0.081687,-0.60517,-0.052454,0.035395,-0.20148,0.0053028,0.34143,0.21168,-0.05815,0.20225,0.33327,-0.024403,
0.051937,-0.0016491,-0.085624,0.02161,-0.053021,-0.049279,0.22848,-0.10707,0.055463,0.12987,-0.16516,0.023822,-0.1822,-0.048303,-0.29683,0.10455,-0.27543,0.012031,0.32014,-0.10416,-0.12918,0.06119,-0.019836,-0.033165,
0.21131,-0.15425,0.30848,-0.051712,-0.15386,-0.4178,0.085134,0.11869,0.24325,-0.2334,-0.086447,0.25046,0.15343,-0.20905,-0.095227,-0.14679,0.1625,0.45419,-0.59553,-0.35996,-0.18957,0.13719,0.0083991,0.74871,
-0.43606,-0.1265,-0.17504,0.31607,-0.11801,-0.41708,-0.38422,0.22116,0.20585,-0.23176,-0.22135,0.093633,0.19305,-0.21873,0.73901,-0.0090439,-0.16155,-0.27339,0.32636,0.21638,0.19516,0.08814,0.092198,-0.018238,
-0.18001,-0.004078,0.40978,-0.6152,0.19657,0.11411,-0.4461,0.023748,-0.096449,-0.12396,-0.32363,-0.61242,-0.106,0.12271,-0.1673,0.038974,0.47948,-0.066758,0.07622,-0.29984,-0.12825,-0.16083,-0.26742,-0.29856,
0.16543,-0.10355,0.098087,-0.014913,-0.091449,-0.43393,-0.1563,0.47371,0.030958,0.37063,-0.41072,0.32137,-0.032487,-0.082723,0.042981,0.16596,-0.007123,-0.12345,0.12918,0.37781,-0.057233,-0.014113,-0.1137,-0.074647,
-0.043984,-0.23693,0.29324,0.10629,0.19409,-0.40912,-0.17128,0.1423,-0.024468,0.19862,0.020442,0.072786,-0.026602,-0.21725,-0.025158,0.059144,-0.030126,-0.12601,0.0087387,-0.16002,0.028424,-0.082639,-0.02617,-0.1274,
0.054814,-0.073739,-0.26754,-0.32313,-0.005714,0.049299,-0.26638,0.0048904,0.31072,0.0083457,-0.10614,0.090605,-0.071138,-0.12839,0.06033,-0.1329,0.065477,0.1198,0.12233,0.17211,0.060324,-0.34394,-0.15199,0.44546,
0.12763,0.043434,-0.12698,0.32013,0.31181,-0.083547,0.037254,-0.16523,0.26624,-0.3297,0.067441,-0.26682,0.16268,0.21066,-0.078037,-0.20085,-0.11194,-0.23582,0.27382,0.041236,0.28688,-0.63222,-0.47412,0.19638,
0.098328,0.2455,0.02803,0.090919,-0.22783,-0.11036,-0.10144,0.089236,0.030325,-0.2398,0.049231,0.1997,0.028313,-0.083703,0.49387,-0.14436,0.28741,0.061697,-0.094895,-0.05268,-0.16748,-0.108,-0.29312,0.040806,
-0.12457,0.068821,-0.38215,0.41972,0.15093,0.016516,0.031946,-0.0061628,0.55715,0.35271,-0.038549,-0.043681,-0.11154,0.17138,0.12251,-0.31143,-0.035878,-0.088726,-0.22575,0.18233,0.26739,0.23634,0.023166,-0.14222,
0.21546,-0.38803,0.019628,-0.6566,0.19656,0.032183,0.42211,-0.24183,-0.178,-0.34713,0.15415,0.24775,0.20309,-0.32564,-0.40939,0.33338,-0.18093,0.10228,-0.11336,0.077198,-0.11183,-0.32679,-0.20597,0.013288,
-0.084163,0.080712,0.084429,0.10057,0.0067006,-0.076811,0.52653,-0.19659,0.009548,-0.15946,-0.083707,-0.032909,0.19021,-0.27116,-0.389,0.037704,-0.5167,-0.0534,-0.11631,0.36925,0.13464,0.088789,0.079523,0.18765,
0.27754,0.38696,-0.13999,-0.0063621,-0.026421,1.0209,0.47596,-0.53993,0.029125,0.14905,-0.095238,0.37205,0.36365,0.25948,0.0014685,-0.16981,-0.11815,0.1805,0.22755,-0.37212,0.024828,0.032629,0.059472,-0.094526,
-0.31514,0.31423,-0.48016,0.014901,0.18816,-0.15556,-0.34465,0.36226,-0.17,0.086603,-0.024964,-0.070361,0.25944,-0.27415,-0.36105,0.018104,-0.084735,-0.037331,-0.24222,-0.010495,-0.049765,-0.087057,0.56367,0.031875,
0.21957,0.29459,-0.053296,-0.1343,-0.081408,-0.09955,-0.1157,0.046604,-0.40611,0.20124,-0.28833,0.28292,0.24032,-0.033675,0.18248,-0.13323,-0.063515,0.37742,-0.21307,-0.043858,-0.43473,0.73144,0.80226,-0.35677,
-0.21976,-0.057376,-0.53529,0.11572,0.4592,0.57209,0.13578,-0.16582,0.41003,1.1612,0.16138,-0.12761,0.18396,-0.061705,-0.60593,0.17728,-0.21326,1.4248,-0.19281,-0.52606,-0.13779,0.14965,-0.19889,-0.16562,
-0.53489,-0.10222,0.0097387,-0.54663,0.19105,0.1008,-0.42269,-0.0072184,-0.055163,-0.81238,0.0022065,-0.12286,0.39954,-0.081535,0.67262,-0.42032,-0.53387,0.31638,-0.18241,-0.063397,0.027341,0.30209,-0.12132,-0.16225,
-0.19563,0.33202,-0.33909,0.31701,0.066726,-0.1066,0.18528,-0.43986,-0.28084,0.084008,0.14946,0.18262,0.060177,-0.051512,-0.24877,-0.0083824,0.098265,0.10245,0.16623,0.097429,-0.24169,-0.4458,-0.21928,-0.065031,
0.15194,-0.053512,0.1709,-0.037884,0.1662,0.05497,-0.060016,-0.14654}
-- the version before (F2)
local OLD_IN = { inputs = 22, info = {best="round 1 s10",name="best"}, weights = {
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
local OLD_MOVES = {-0.54568,-1.1,-0.1124,-1.2363,-0.13254,-1.0724,0.43575,0.012862,-0.039566,0.28869,0.095483,-0.1145,0.1538,-0.7296,0.2714,0.72035,-0.22595,-0.073918,0.19391,-0.74372,-0.017143,-0.063537,-1.2388,0.6572,
0.35388,0.33635,0.0050869,-0.064486,0.17998,0.15306,0.12179,-0.00078232,-0.017453,-0.22158,0.35217,0.1564,0.29739,0.39279,0.065957,-0.083514,0.15519,-0.52976,0.22446,-0.26373,-0.27645,-0.016522,0.30062,0.16282,
-0.10699,0.1607,-0.53494,-0.51955,-0.6211,-0.13928,-0.14262,0.29686,0.054939,0.17301,0.016547,0.3759,0.49243,-0.44103,0.049804,0.42751,0.19315,0.24191,0.74956,-0.75104,-0.093245,0.19715,-0.33778,0.38621,
-0.08569,-0.18504,0.062882,-0.21664,0.46596,-0.21131,-0.15135,0.3829,-0.15504,0.22917,0.36186,-0.10124,-0.36215,0.7679,-0.2905,1.0392,0.26337,1.067,-0.10133,-0.5979,-0.092119,-0.47048,0.2116,0.33438,
-0.215,-0.14846,0.37256,-0.19959,0.077343,-0.51602,-0.68793,0.0161,-0.092398,0.016529,-0.15211,-0.25633,0.38759,-0.46008,0.15177,0.52848,-0.28512,-0.51611,-0.24151,-0.087553,0.10939,0.27467,-0.17301,0.086429,
0.2033,0.51235,0.0048576,-0.28693,0.13682,0.048009,-0.86752,-0.16642,0.074223,0.2917,-0.3394,0.45994,-0.0096722,-0.49216,0.87482,-0.29689,-0.13559,-0.054406,0.16547,0.0079036,0.098718,-0.074882,-0.20723,-0.069869,
0.028539,0.37475,0.315,0.18459,0.63571,-0.21205,-0.30472,0.21967,0.19316,0.15677,-1.0502,-0.42384,0.22048,-0.067797,0.53823,0.571,-0.13926,0.24554,-0.14572,-0.60792,-0.046618,-0.41567,0.29154,0.26449,
-0.46686,0.11972,0.0068024,-0.11207,-0.034402,-0.06943,0.24071,0.44094,-1.3126,0.031203,0.67936,0.24171,-0.012178,0.1977,-0.21708,0.13257,0.029848,0.28793,-0.0045189,0.047415,0.32266,-0.043137,-0.12233,-0.30444,
0.33603,0.1701,0.12553,0.21496,-0.17138,0.79132,0.9965,0.18683,0.11371,-0.18997,0.050795,-0.12339,0.1204,0.18955,0.36865,-0.096352,0.26381,0.029659,-0.36416,-0.019747,-0.52634,-0.028729,0.72194,-0.19335,
-0.11268,-0.042809,0.34045,0.44165,-1.0227,1.4419,-0.2293,-0.09419,-0.096396,0.24796,-0.11042,-0.040233,0.17976,0.40156,0.23061,-0.14979,-0.1772,-0.25718,0.0066985,0.099099,0.30676,-0.11308,0.054068,0.31413,
0.044279,-0.2476,0.23625,1.0785,-0.31343,-0.40855,0.33718,-0.16916,-0.35626,-0.17211,0.3019,0.027051,-0.18127,-0.074173,0.13961,0.47337,0.1923,-0.13048,-0.66256,-0.022486,0.27357,-0.070157,-0.22659,0.4411,
-0.4533,0.79709,0.034824,0.034369,-0.68503,-0.0089285,-0.41378,-0.40169,0.11687,-0.34844,0.2479,-0.15063,0.40626,0.30491,0.028259,0.28436,-0.10617,0.235,0.072214,-0.61968,-0.14205,-0.32062,-0.0010641,-0.0012757,
-0.17578,-0.7209,-0.059898,-0.13357,0.21844,-0.0014175,0.4206,0.12893,0.42545,-0.075948,0.14723,0.0080909,-0.01286,0.12559,0.33433,0.2409,0.3088,0.64993,-0.43584,0.072474,-1.3817,0.44041,0.29477,-0.16089,
-0.43876,-0.041354,0.25298,-0.58998,-0.013196,0.10403,0.028979,0.15269,0.061639,-0.38621,-0.40742,0.17072,0.3235,0.046598,-0.20555,-0.36655,-0.014204,-0.032213,-0.63771,0.019759,0.063337,0.11404,0.46671,0.14234,
-0.14581,0.48777,-0.14761,0.071311,0.15333,0.28358,-0.37795,0.34858,-0.17548,0.38174,0.050912,-0.44974,-0.11509,-0.45447,0.07778,-0.07509,0.71469,0.37926,-0.2613,-0.52486,-0.67991,0.26885,0.12332,0.049327,
0.087373,-0.048788,0.059233,-0.14988,-0.32137,-0.65389,0.43668,-0.14138,0.173,-0.2763,-0.06591,0.15277,-0.32214,0.22009,-0.31161,-0.56387,-0.063746,0.50306,0.026458,0.10133,-0.046099,0.19249,0.04945,0.089865,
-0.14256,0.041446,0.18591,-0.32519,-0.39559,-0.30957,0.63382,-0.12809,0.38483,0.55343,-0.72055,0.85005,1.69,-1.4485,0.5292,-0.54741,0.28308,-0.11086,0.055393,0.088036,-0.14703,0.19245,0.0089643,0.12807,
0.26307,-0.25497,-0.1553,-0.23275,0.28253,-0.020524,0.28168,-0.12244,0.13756,-0.12771,0.043189,-0.064429,0.14683,-1.7571,0.34785,-1.0478,0.15756,-0.20694,0.077893,-0.19295,0.20201,-0.50158,-0.30688,-0.26369,
0.043893,-0.34382,-0.14165,-0.043233,0.064756,0.094562,0.25923,0.98539,0.097468,-0.70365,-0.2933,0.45239,0.12779,-0.21195,0.0048124,-0.88602,-0.020994,-0.12142,0.064419,-0.032336,0.15533,-0.02035,-0.3536,0.23361,
0.66337,0.23724,0.2204,0.65737,0.14292,0.6066,0.39041,-0.076309,0.026222,-0.52503,0.31152,0.14669,0.15026,0.049055,0.04315,0.19255,0.40095,-0.26964,-0.015487,-1.1914,0.18467,0.27348,0.21513,0.20421,
-0.21069,-0.41045,0.20602,-0.35968,-0.1792,-1.2002,0.49179,0.34166,-0.13315,-0.33821,0.0077375,-0.14584,-0.17072,-0.13923,0.20734,-0.36333,0.0032511,0.151,0.076189,-0.08203,-0.36926,0.002889,0.070665,0.29041,
-0.2464,-0.092041,0.45146,1.0838,0.036438,-0.68041,-0.42552,-0.26932,-0.14281,0.33433,0.092759,0.14737,-0.44047,-0.31531,0.031845,0.16274,0.26986,0.15226,0.087699,-0.068109,0.043123,0.59437,0.23149,-0.31169,
-1.1792,0.52208,0.48843,-0.23323,-0.25757,0.070912,-0.12889,0.32367,0.0091654,-0.1344,-0.017017,-0.052387,0.13613,-0.025879,0.18636,-0.18632,0.40478,-0.048177,0.07089,-0.42608,0.081705,-0.026026,-1.066,1.008,
0.057831,-0.69481,0.12268,-0.20669,0.093025,-0.098725,-0.20676,-0.16206,-0.15068,0.31474,0.20178,0.0053643,0.039398,-0.062777,-0.28391,0.077066,-0.11157,0.80743,-0.10013,-0.13699,-0.11122,1.314,0.18337,0.24735,
-0.75288,0.0022736,-0.074443,-0.30862,0.063701,0.22204,0.04688,0.042082,0.19269,0.18509,0.0054499,-0.028737,-0.12573,0.0022669,-0.11731,0.21423,0.081109,-0.011552,0.63807,-0.46339,-0.23556,0.40864,-0.28461,0.20087,
-0.51189,-0.1734,-0.36654,-0.19774,0.080356,0.17169,-0.20096,-1.132,-0.15951,0.40966,-0.3616,-0.031872,-0.059305,-0.061933,0.0127,-0.1204,1.4254,-0.21655,-0.29448,0.57102,-0.055733,-0.36699,0.57828,-0.063063,
0.10351,-0.55415,-0.11498,0.054677,0.086439,0.48649,0.50463,0.22477,-0.48263,0.17199,-0.45315,-0.17408,-0.19363,-0.11906,0.51887,1.1124,0.57154,0.40779,0.67238,-0.023068,0.22401,-0.34888,-0.11503,0.38727,
-0.12561,-0.024446,0.094611,0.25069,0.69602,0.23057,0.052379,-0.12539,0.14906,-0.57188,-0.043306,-0.49593,-1.6428,0.59591,-0.013015,-0.08932,0.23175,0.21708,-0.11547,-0.079995,0.068071,-0.17611,0.10793,-0.41888,
-0.25794,-0.19493,-0.067679,-0.12749,0.52664,0.24439,-0.19284,-0.12715,-0.14862,0.28383,-0.067472,-1.3438,-0.27255,-0.35872,0.013751,0.12451,0.3627,-0.43374,0.11975,0.33089,-0.30783,0.2111,-0.12992,-0.029064,
-0.13531,-0.4763,-0.0040461,-0.19021,0.20326,-0.55806,0.029531,-0.071208,-0.56175,-2.0303,0.14974,-0.43117,-0.10208,0.32578,-0.23343,0.50544,-0.036723,0.31969,-0.098658,0.24493,0.11688,-0.3803,-0.092796,-0.06309,
0.13539,0.10477,0.0058512,-0.41212,0.0026977,0.14831,-0.62036,-0.3209,0.3853,-0.15371,0.048897,0.25359,-0.15907,0.016356,0.16079,-0.20057,0.14022,-0.010678,0.60086,-0.70521,0.18793,-0.28021,-0.20538,-0.093881,
0.42277,0.33214,-0.46663,-0.73192,0.184,1.2823,0.087952,-0.65304,-0.085928,-0.11703,0.19589,0.15492,-0.041427,0.00048964,0.11723,-0.042505,0.028136,-0.11209,0.3756,-0.058295,0.62847,-0.14237,0.048482,0.26628,
-0.050755,0.65061,0.2988,1.7966,-0.13763,0.59182,0.66438,-0.028145,0.26769,-0.2706,-0.11893,-0.22729,-0.027182,0.027472,-0.17606,0.28215,-0.039176,0.14424,-0.35281,0.0038801,0.12685,0.15974,0.17003,-0.065157,
-0.25374,0.56922,0.040595,-0.54247,0.32426,-0.25528,-0.007763,-0.45844,0.26782,0.8587,-0.017768,0.43037,0.62758,0.57052,-0.11847,0.5249,-0.21413,-0.06749,-0.12643,-0.22971,-0.03828,-0.11129,0.63467,0.21765,
-0.33313,-0.20037,-0.44187,0.32813,-0.3979,0.13053,0.049471,0.17451,0.054129,0.58855,-0.53558,0.88188,-0.055956,-0.17505,0.097165,0.04386,-0.046954,-0.37179,-0.30572,-0.51251,-0.93283,0.058452,0.8996,-0.37759,
0.13216,-0.135,-0.26171,0.18329,-0.15104,0.019031,0.067195,-0.028094,-0.18159,-0.20692,0.044799,-0.035825,-0.30276,0.056932,0.23007,-0.3386,0.17845,0.45133,-1.1633,-1.0978,0.25044,-0.20691,0.018904,0.098445,
0.19829,-0.37178,0.10147,-0.12972,0.31285,-0.10028,-0.29813,-0.12493,-0.26261,0.18123,-0.51354,-0.01801,-0.11132,0.62497,0.038728,0.44803,-0.75486,-0.66528,0.21465,0.2241,0.027928,0.51418,0.077311,-0.62873,
-0.053435,-0.18599,0.16511,-0.20148,-0.080791,-0.053489,0.11781,-0.067592,0.41382,-0.052333,0.16307,-0.18864,-0.072168,-0.55893,-0.24984,-0.44936,0.073404,-0.23158,0.094773,0.16177,-0.13568,0.47379,-0.067821,0.20868,
0.049512,0.27156,0.031471,0.64222,0.38844,-0.14618,-1.0297,-0.091439,-0.29418,-0.10741,-0.40406,-0.97216,0.19645,-0.18447,0.087208,0.33885,0.0070716,0.52051,-0.20526,-0.0068837,0.58639,0.0069979,-0.40626,-0.14292,
-0.45297,-0.60043,-0.06216,0.67324,0.0011956,0.12603,-0.15782,0.47007,-0.26412,0.63966,-0.60549,1.8718,-0.54002,0.22149,0.24625,0.3223,0.53675,-0.65396,-0.0081875,-0.40941,0.10832,-0.089948,-0.14762,0.12673,
0.031918,0.11541,0.39263,-0.11945,-0.1759,-0.044321,0.056532,-0.1148,1.0971,0.13979,0.34929,0.04129,-0.68987,0.35466,-0.01832,-0.20381,0.20986,0.019757,0.33042,-0.53313,-0.30874,0.21034,-0.068691,-0.084169,
-0.33045,0.06126,0.29249,-0.26782,0.16565,-0.28151,1.0548,-1.1029,-0.54899,-0.014192,-0.20068,0.14795,-0.041177,0.2173,0.017632,0.20108,0.095689,0.039888,0.32265,0.20137,0.22606,-0.01305,0.22459,0.071694,
0.055288,-0.35276,-0.26741,-0.58327,0.6911,0.66026,0.045331,-0.24718,0.096689,-0.08624,0.20494,-0.020104,0.00304,-0.10336,-0.16903,-0.068244,-0.33616,0.023694,-0.35814,-0.29467,-0.28252,0.074692,0.1088,-0.14424,
0.37708,0.055338,-0.24427,-0.0078576,1.1458,0.17608,-0.070367,0.27274,0.081389,-0.11144,0.16768,-0.10912,-0.028836,-0.085396,0.33188,-0.37299,0.45365,0.15432,-0.76793,-0.11674,0.010708,-0.071392,-0.054695,-0.51187,
0.89301,0.34673,0.50058,-0.29213,0.2123,0.18796,-0.19991,0.0074398,-0.41043,-0.36877,0.068113,0.046213,-0.22133,-0.01806,0.51898,0.42972,0.72054,-0.021287,0.0023824,-0.34998,-0.17253,-0.0086847,-0.088862,-0.44804,
0.65939,-0.20658,0.40914,-0.4628,-0.12427,0.49433,-0.029609,0.080365,-0.14902,0.089499,-0.33529,0.080002,0.24582,0.64925,0.41211,0.15918,0.038359,-0.19783,0.098723,-0.5597,-2.1237,-1.0818,-0.67783,-0.068585,
-0.15191,-0.33547,0.13475,0.13103,0.2867,-0.11,0.12062,0.10524,-0.55774,0.52794,0.20368,-0.25168,-0.37227,-0.096523,0.068334,-0.10175,0.16643,-0.061135,-1.136,-0.50272,-0.5496,-0.42983,0.13285,-0.71043,
0.31196,-0.30802,0.54174,-0.18393,0.068923,0.093656,0.026338,0.049632,0.55647,0.039216,0.043498,0.081037,-0.14739,-0.59314,-0.050982,-0.41208,-0.26228,0.34107,0.68585,0.24396,0.048976,-0.010512,-0.067699,-0.034647,
0.38802,0.17478,-0.2053,0.084418,-0.19868,-0.22124,-0.41857,-0.37397,-0.31159,-0.051599,0.40581,0.27349,0.2054,0.2672,1.1163,0.4784,0.26986,-0.091994,-0.056751,0.55427,-0.21383,0.065593,0.16447,0.044667,
0.049659,0.17835,-0.17932,-0.085956,0.18603,0.13869,0.29274,-0.0055002,-0.036503,-0.18526,-0.28169,-0.17801,0.51407,1.236,0.24533,-0.17709,-0.27747,0.14036,-0.37455,0.24188,-0.085835,-0.096806,0.0050178,0.051746,
0.51535,-0.12445,0.14342,-0.60118,0.30153,-0.03919,-0.49654,0.058939,0.075002,0.20936,0.42272,-0.44505,0.11706,-0.43922,0.078432,-0.44292,0.15049,-0.35329,0.077744,-0.38821,0.080982,-0.10528,-0.3196,0.043258,
-0.81879,-0.78355,0.36343,-0.10908,-0.16058,0.044019,-0.071898,0.40454,-0.4867,-0.73366,0.55222,0.39592,-0.11181,0.061162,0.574,-0.16882,-0.59662,0.087819,-0.79886,-0.28837,-0.24595,0.017943,0.13186,0.20961,
0.28315,0.13633,-0.27919,-0.41822,0.11557,-0.77955,-0.93022,-0.32549,0.54942,-0.35602,-0.17335,0.059891,0.21648,0.33941,0.41407,-0.1037,0.070727,0.10036,-0.49301,0.57199,0.28019,0.080372,0.20339,-0.13196,
0.0044769,-0.54683,0.067052,-0.93542,0.44987,0.99103,0.76903,-0.21,-0.23751,0.082702,0.26285,0.26392,0.21872,-0.047437,-0.097232,-0.058062,-0.15961,-0.095239,-0.42919,-0.26928,0.39955,0.14421,0.32525,-0.079812,
0.134,0.60649,0.24248,0.49644,-0.12957,-0.66097,-0.096038,-0.11195,0.32055,0.4693,-0.26085,0.23407,-0.24279,0.1622,-0.27193,-0.2807,0.25093,-0.024783,-0.23825,0.16416,0.16152,-0.016206,-0.46361,0.23889,
-0.55595,1.446,-0.22899,-0.097287,0.162,-0.42131,-0.0411,-0.63362,-0.034823,0.29972,-0.086083,0.040903,0.39178,0.54471,0.4227,-0.19233,-0.025969,0.12798,0.079961,-0.42464,0.19276,-0.3499,0.45947,0.7549,
-0.10227,-0.99599,-0.18308,-0.65174,-0.16786,-0.22515,0.075747,-0.026612,-0.0065531,-0.65528,-0.088047,-0.7308,-0.63506,-0.055067,0.30479,-0.064202,0.084149,-0.30948,-1.004,-0.0054207,-0.18872,2.1947,0.25312,0.29887,
-0.27916,-0.015788,-0.18689,-0.29413,-0.018499,-0.18429,-0.035693,0.188,-0.049432,0.1293,0.036562,-0.26837,0.01148,0.072899,0.15745,-0.23301,-0.31882,0.040234,-0.23333,0.2261,0.77434,0.043007,0.26455,0.043287,
-0.067605,0.32492,0.1918,0.25574,0.39327,0.33399,0.93151,0.50135,-0.62151,-0.16466,0.11664,-0.030226,-0.481,0.39729,-0.40751,0.46586,0.10189,0.33389,0.08139,0.11191,-0.082028,-0.054028,0.21805,-0.01468,
-0.017976,-0.026976,0.11654,-0.11641,0.075021,0.16134,-0.033854,-0.039608,0.01931,0.070897,-0.046342,-0.079387,0.13301,0.081914,-0.1324,0.235,-0.0019823,0.048494,0.008166,0.061145,-0.011143,0.1786,0.02384,-0.25116,
-0.060487,-0.03243,0.22447,0.087692,0.019604,-0.15022,-0.21088,-0.12715,-0.0073596,-0.3196,0.15481,0.1357,-0.14286,0.12768,-0.2189,0.038264,0.27478,0.17351,-0.13133,0.090794,-0.15256,0.21219,0.068975,-0.37063,
0.091752,0.093425,-0.064386,0.0028817,0.071794,-0.12512,-0.089933,-0.14353,0.33716,0.043907,0.45085,0.28872,-0.19503,-0.15763,0.30638,0.033538,0.47442,-0.10799,-0.22267,-0.75178,-0.29268,0.1188,0.31088,-0.11553,
0.1857,0.094494,0.098917,0.0069131,0.012588,-0.0087262,0.62833,-0.12334,0.14588,0.10965,-0.24474,-0.019146,0.015039,-0.16944,-0.16691,0.19583,0.69203,0.36292,-0.32622,-0.52329,-0.11753,-0.73423,0.13822,0.88686,
0.19236,0.26359,0.34892,-0.82287,-0.41121,0.25774,-0.31065,0.26545,-0.14895,0.18333,0.17799,0.14871,-0.13473,-0.40809,-0.24529,-0.29585,0.081333,-0.038072,-0.44756,0.073754,-0.65598,-0.38869,-0.69001,-0.074351,
0.45587,0.1406,0.089721,0.24822,-0.21366,-0.41606,0.40189,0.020823,0.64442,0.14574,-0.45163,-0.34833,0.21812,-0.089722,0.011515,-0.16676,-0.1628,0.29424,0.52321,-0.66857,0.10482,-0.15044,0.51604,-0.33952,
0.47105,-0.70601,0.04186,0.16787,-0.20805,0.061037,-0.010724,0.64398,0.36094,0.15293,-0.21672,-0.1441,-0.49686,-0.02487,0.36435,0.32995,0.4846,-0.019058,-0.042834,-0.18285,0.14348,0.68459,-0.41139,0.24957,
0.28815,0.28415,0.19493,0.44301,0.20692,-0.086,-0.39707,-0.36128,0.55386,0.4587,-0.20224,-0.11794,-0.22792,-0.67378,0.020093,-0.22856,-0.35413,0.30923,-0.083516,-0.34246,0.020063,-0.70248,-0.057325,0.36724,
0.94993,-0.27357,0.268,-0.22644,-0.24833,-0.31321,0.6204,-0.010111,-0.20599,-0.046896,0.10469,0.30126,-0.27502,0.016911,-0.11695,-0.72549,0.65847,0.11031,0.20241,-0.4027,-0.57024,-0.057036,0.21807,0.077077,
0.42798,0.17094,0.062596,-0.099871,-0.35211,-0.46107,0.74645,0.24617,0.16348,0.17626,-0.40223,0.038972,-0.38257,-0.34467,0.21815,0.15464,-0.1632,-0.36037,0.2144,-0.037791,0.29661,-0.4229,0.037862,0.19808,
0.36151,0.088641,0.18996,0.12341,0.2779,-0.075648,0.18619,0.75698,0.41468,-0.42424,-0.13406,0.40447,-0.73287,-0.47519,0.55987,0.14905,0.067423,0.092079,-0.95242,-0.1966,-0.066276,-0.17088,-0.052673,0.20933,
0.289,0.43947,0.40338,-0.46693,0.30701,0.10342,0.58078,-0.35305,-0.05967,-0.50689,-0.50715,0.26335,0.13213,-0.054221,-0.10491,0.74081,0.85585,-0.0043915,-0.045775,-0.76435,-0.096559,-0.08095,0.066078,0.36745,
0.31743,0.0093589,-0.22168,-0.78972,0.10292,0.80802,-0.32416,0.012806,-0.1313,0.26624,0.54154,0.35528,-0.38376,-0.10713,-0.27418,-0.14815,0.10578,0.27235,-0.63314,-0.43692,-0.43029,-0.63287,-0.94149,-0.064401,
0.22096,-0.052315,-0.01775,0.28167,-0.60814,-0.41221,0.49409,-0.061011,0.21526,-0.13866,-0.9236,-0.11538,0.027477,0.062383,0.086053,0.026298,-0.2714,0.28949,0.56547,-0.61179,0.31789,0.13424,0.17784,-0.36634,
0.04906,-0.66301,-0.47823,0.24188,-0.043575,0.0043176,-0.23455,0.69484,0.90424,0.063144,-0.30791,-0.59202,-0.31357,0.21556,-0.093906,0.19107,0.665,-0.14348,-0.20014,-0.76369,0.11829,0.7342,0.011715,-0.11109,
-0.011873,0.36568,0.3968,0.19924,-0.060736,-0.03893,-0.28428,-0.18072,0.12254,0.20838,-0.24814,-0.070373,-0.08035,-0.45646,-0.5351,-0.19789,0.023445,0.63662,-0.025989,-0.47278,-0.0062077,0.20734,-0.12476,-0.13709,
-0.27998,0.03453,0.21116,0.42031,0.4642,-0.057854,-0.087617,0.24352,-0.15601,-0.48455,-0.36023,-0.16103,-0.46448,0.075837,-0.38628,0.073438,0.49175,-0.18243,0.22747,0.25817,-0.094769,0.64088,-0.060442,-0.5607,
-0.31809,-0.19101,0.26734,0.58269,0.29173,0.28009,0.033953,-0.4054,0.043113,-0.20012,0.095732,0.73339,0.40355,-0.062438,0.13963,0.053009,0.11697,0.11979,-0.13643,-0.038956,0.08271,-0.032339,0.16304,-0.50457,
0.13033,0.25992,0.21892,0.49264,0.74315,0.017929,0.52198,-0.15129,0.412,0.40607,0.072475,-0.40966,0.11001,-0.30136,0.13724,0.49088,0.51042,-0.42653,-0.0039857,-0.55541,0.16888,0.04563,0.57867,0.14896,
-0.17951,-0.072454,-0.091146,0.0049198,-0.32089,0.38362,-0.022662,-0.039443,0.80367,0.71316,0.19816,0.13967,-0.23389,0.13109,0.16242,-0.35567,0.26419,0.40771,0.14347,-0.48955,0.12504,-0.057981,0.31987,0.094252,
0.17396,0.094579,-0.19084,0.21454,-0.040234,-0.26086,-0.12413,0.54848,0.27455,0.22242,-0.26809,-0.017832,-0.094278,0.075533,0.01027,-0.14497,0.24642,0.4025,0.092605,0.18346,0.019254,-0.049238,0.0050653,0.30316,
-0.11211,-0.12625,-0.09891,0.13528,-0.033065,0.20558,-0.39234,-0.47805,-0.25777,0.045892,0.34123,-0.18201,-0.27575,0.042636,-0.19617,-0.064218,0.24702,-0.0099865,0.49872,-0.10142,0.042092,0.29089,-0.68293,-0.27919,
0.077604,-0.65172,-0.18214,0.34242,0.070581,0.10076,-0.0089693,0.28085,0.045676,-0.52189,0.21962,0.14676,-0.54279,-0.18642,-0.60105,-0.66032,0.13279,-0.13246,0.01698,0.2524,-0.22914,0.34154,-0.45049,-0.043236,
0.34443,0.21462,-0.13601,0.48116,0.20056,0.22496,-0.021302,0.054246,-0.16014,-0.036783,-0.23108,-0.012528,0.23887,0.10587,-0.16907,-0.72549,0.18624,0.30044,-0.28476,0.26093,-0.11662,-0.16268,-0.073816,0.46322,
0.10497,-0.11303,-0.24573,-0.35051,0.13223,-0.36081,-0.30871,0.16159,-0.012816,0.22689,0.36629,-0.29857,0.025308,-0.061755,0.42844,-0.37544,0.18128,-0.85074,-0.32609,-0.0070688,-0.11975,-0.15069,-0.50748,0.45654,
0.39956,-0.078151,-0.72479,-0.30032,-0.33922,0.019539,-0.18328,0.055556,-0.066603,0.27996,0.039183,-0.75156,0.29462,0.74592,-0.10952,0.14414,-0.37798,0.10117,0.24002,0.32508,0.10755,-0.10499,-0.21986,0.02883,
0.032788,0.29662,-0.37307,-0.23186,-0.58296,-0.41874,-0.57538,-0.31793,-0.11973,0.52816,0.062183,-0.015163,-0.43185,-0.76816,0.47908,-0.072616,-0.073049,0.040954,-0.10689,-0.47014,0.30622,-0.23755,0.095134,0.49074,
-0.48294,0.10917,0.13134,-0.44123,-0.14768,0.18815,-0.015503,-0.28651,0.15407,-0.41203,-0.038239,0.25521,0.066049,0.52875,-0.029035,0.11844,0.26685,0.083461,-0.12502,0.058352,0.082501,0.047095,0.26711,-0.60168,
0.29655,-0.20925,-0.28201,-0.63476,-0.084634,0.46192,-0.042179,0.0053191,0.0019753,0.60262,0.39752,0.52129,0.083186,0.20817,-0.26651,-0.16871,0.38781,0.5902,-0.072566,-0.41295,0.10406,-0.24425,0.29649,-0.084222,
0.088406,-0.36489,0.12304,0.28408,0.05776,-0.42213,0.26856,-0.2243,-0.3739,0.28196,-0.33154,-0.2164,-0.24831,-0.056554,-0.55254,0.13688,0.08231,0.28028,0.8989,-0.23559,0.13139,0.44825,0.20664,-0.095137,
-0.36769,-0.89991,-0.13366,0.33315,0.29241,0.5684,-0.34755,0.25723,0.65812,-0.25639,0.032951,0.13107,0.042403,0.13296,-0.30212,-0.52357,0.1421,-0.53909,0.10855,-0.47449,0.49895,0.7069,0.27245,-0.19911,
0.35641,0.013309,-0.67054,-0.32592,-0.050409,0.59004,-0.29269,0.1395,0.60512,-0.2161,0.21006,-0.52273,-0.22709,-0.13383,-0.30614,-0.12033,-0.059221,-0.63482,-0.092651,-0.50307,-0.14162,0.36738,-0.29854,-0.19995,
-0.10779,-0.34645,-0.14235,0.57847,-0.1805,-0.10686,0.22183,-0.35317,0.19572,-0.46962,0.10293,0.54017,0.083511,-0.23653,0.47854,-0.024168,0.17168,0.59205,0.22658,-0.40798,-0.23296,-0.45995,-0.089115,0.073455,
-0.20785,-0.28619,0.133,0.00487,-0.34552,-0.48791,0.18848,0.28326,-0.11069,-0.34475,0.18057,0.067945,-0.091058,-0.45218,0.46166,0.050772,-0.098897,-0.48164,-0.12555,-0.032035,0.17371,-0.10879,0.6045,0.50531,
-0.097445,-0.075909,-0.044027,0.14293,0.29662,0.24509,0.16242,0.27619,0.20962,-0.024851,0.37938,0.53447,-0.12148,-0.23013,0.85886,0.36296,0.47067,0.1207,0.032367,0.11558,0.1448,0.07029,0.20484,0.013024,
-0.28229,0.31251,-0.076465,-0.1958,0.19981,-0.45122,0.42929,0.025873,-0.042246,0.68001,0.46353,-0.17272,-0.10505,-0.15913,-0.001234,-0.64603,-0.10028,-0.017695,0.15624,-0.12652,0.38041,-0.42784,0.34985,0.23476,
-0.20877,0.068535,0.12042,-0.14507,-0.28992,-0.49158,-0.33553,0.285,0.1088,-0.01104,0.21342,-0.036854,-0.094779,-0.11034,0.056012,-0.10472,-0.046402,-0.067323,-0.20709,-0.43393,-0.17965,-0.30101,-0.050493,0.90017,
0.78055,-0.25677,-0.47099,0.45469,-0.061381,-0.022466,-0.11163,-0.11878,-0.62445,0.43259,-0.045302,-0.3714,0.22065,0.29155,-0.38079,-0.21297,0.19472,0.16995,-0.1878,0.018859,-0.087481,0.23659,-0.0719,0.65772,
-0.0091298,-0.55756,-0.33598,0.51742,0.16638,0.19856,-0.17979,-0.42023,-0.00079905,-0.065259,0.35423,-0.30709,-0.12803,0.066301,-0.6181,-0.19622,-0.2839,0.15371,0.15215,-0.1447,0.21609,0.48706,-0.38893,-0.034919,
0.12413,0.303,-0.030832,0.20721,-0.31719,0.23705,-0.41123,0.021579,0.17506,0.12309,0.01065,0.35121,-0.32608,0.25803,-0.60675,-0.19085,-0.11411,0.28757,0.017411,-0.3189,-0.048874,-0.30471,-0.35675,0.24673,
0.5922,-0.082594,0.068613,-0.72392,0.088851,-0.15216,0.53549,0.096639,-0.0097266,0.32851,0.026367,-0.29715,0.078256,0.066107,-0.33609,-0.61374,0.29835,-0.2878,0.15704,-0.070934,-0.39348,-0.52375,0.049913,0.19397,
0.16426,0.11183,-0.3885,-0.50354,-0.46562,-0.48906,0.31264,0.15265,0.032207,-0.49192,0.35617,0.0043268,-0.32439,-0.058203,-0.031556,0.32694,-0.45343,-0.092393,0.34976,-0.14985,0.55347,-0.14151,-0.14961,0.14852,
0.31307,0.11398,0.34019,-0.36015,-0.086177,-0.0781,-0.26992,0.41764,0.13219,-0.039195,0.50117,0.76353,-0.11732,-0.7535,0.89231,0.31937,-0.20711,0.0040886,-0.24553,-0.082366,0.34501,0.31193,0.14948,0.39869,
-0.54842,-0.11588,-0.0077656,0.040018,0.44046,-0.059675,0.3972,0.25052,0.081789,-0.37153,-0.016089,-0.37111,0.34458,0.083737,0.017239,0.011223,0.031418,-0.29143,0.076343,-0.05617,0.32181,0.0025051,0.13751,0.043442,
-0.1087,-0.46355,-0.08711,0.094415,-0.14116,0.64297,-0.3389,-0.51065,0.12729,0.48203,0.10064,-0.076975,-0.55999,-0.1384,-0.17264,-0.072161,0.13155,0.38923,0.061416,-0.14249,0.086547,0.1185,-0.28416,-0.0064758,
0.083598,0.081246,0.29874,0.28751,-0.23757,-0.10238,0.53041,0.17213,0.26081,0.34468,0.021606,-0.10495,0.3786,0.36888,0.5213,-0.23472,-0.2069,0.54129,0.19848,-0.26237,0.25901,-0.26758,-0.1568,-0.025981,
-0.059259,0.23822,0.29703,-0.11387,-0.24357,0.13732,0.49754,-0.10587,-0.31884,0.4106,0.42707,0.045644,0.19591,-0.70896,0.012445,0.051338,-0.096647,-0.16178,0.33456,-0.03946,-0.096589,-0.24619,-0.49559,0.035396,
0.24883,0.038646,-0.084777,0.13428,-0.092465,0.094228,-0.063316,-0.49026,0.024155,0.017873,-0.21366,-0.32047,0.19024,-0.088191,-0.098325,0.54945,-0.26231,-0.11771,0.038491,-0.12798,0.2021,0.61724,-0.039012,0.023509,
0.20106,-0.062126,0.23368,0.095289,-0.056797,0.27392,-0.072301,0.085592,0.31526,-0.083775,-0.086193,0.26896,0.12694,-0.033986,-0.63467,0.22971,0.10271,0.72331,0.21332,-0.012683,0.013334,0.34831,0.62037,-0.28972,
-0.053904,-0.16195,0.74416,0.097957,0.28711,0.15715,0.00064983,-0.11403,-0.22232,-0.53867,0.34564,0.64479,-0.25755,-0.25176,-0.2459,-0.32129,0.25958,0.4219,-0.0056483,0.31885,-0.23097,0.12806,0.14026,0.053093,
-0.19691,-0.33107,0.13968,0.12642,0.057747,0.4203,-0.11645,-0.0037717,-0.079444,0.66763,0.19412,-0.71822,-0.023256,-0.17869,0.16771,0.13044,0.62892,-0.36879,0.29857,0.16802,0.12146,-0.19484,0.96147,0.12514,
-0.44062,0.031215,-0.32297,0.39489,-0.1078,-0.24351,-0.059732,-0.2095,0.83081,0.85066,0.30128,-0.71392,-0.31818,-0.47172,0.57101,-0.26519,0.10432,0.23416,0.0056547,-0.2076,0.31506,-0.1442,0.72625,0.35339,
0.32751,0.22049,-0.13225,0.3701,-0.39421,-0.44502,-0.19435,0.45951,-0.32077,0.1013,0.68806,0.34278,0.25456,-0.49338,0.19415,-0.046461,0.22027,0.61491,0.085581,0.22379,0.36644,0.21318,0.22178,0.13812,
0.082584,-0.18205,-0.14761,0.81184,-0.13799,-0.60723,0.20815,-0.034753,-0.53927,0.092516,-0.31892,-0.1393,0.26831,0.047719,-0.34011,0.029958,-0.043678,-0.26606,0.23855,-0.52833,-0.23969,-0.0013881,0.20421,0.23438,
-0.10056,-0.8084,-0.1055,0.48326,0.6628,0.60733,-0.39513,0.31083,0.40589,-0.041133,0.032477,-0.14903,-0.079931,0.30046,-0.64949,-0.35655,-0.14887,-0.027905,-0.061063,-0.35603,0.63779,0.77597,-0.053309,0.36342,
0.19413,0.06889,-0.4417,0.18339,-0.22955,0.37011,-0.16582,-0.20282,0.28936,-0.29913,-0.13004,-0.57544,0.26982,-0.45414,-0.10658,0.073438,0.61643,-0.18926,-0.13337,0.10109,0.011291,0.046949,-0.34359,-0.078072,
-0.24112,0.075842,-0.012306,-0.56756,-0.27188,0.070131,-0.11422,0.044964,-0.20444,-0.036973,0.19479,0.039241,0.35408,0.42527,0.137,-0.040328,-0.50784,-0.070029,-0.51012,0.6494,-0.011038,-0.15631,0.16315,0.042384,
0.76369,0.33465,-0.73076,-0.10135,0.015034,-0.21822,-0.18154,0.27186,-0.028439,0.21784,0.53203,-0.30332,-0.27758,0.1962,-0.10773,0.027949,-0.14247,0.016864,-0.74814,0.19473,0.06383,-0.22744,-0.28539,-0.16314,
0.026047,-0.49514,-0.30391,0.088292,-0.61436,-0.29837,-0.34784,0.091606,-0.053399,-0.23994,0.21431,0.52809,-0.5541,-0.11929,-0.11051,-0.032127,0.12798,-0.6309,-0.35359,-0.24715,-0.16433,-0.2393,0.034661,-0.082639,
-0.014409,0.2461,0.55759,-0.028635,0.67098,-0.43383,0.5144,-0.35633,-0.032717,-0.11469,-0.69319,-0.41337,-0.10808,-0.54033,0.07665,0.48183,0.61025,0.28438,-0.27804,-0.55801,-0.10704,-0.34455,0.28632,0.8684,
0.3007,0.42187,0.072481,-0.57617,-0.40814,0.14892,-0.12941,-0.14929,-0.30242,0.32166,0.67965,0.033195,-0.18783,-0.19332,-0.37294,0.14432,0.34262,-0.010759,-0.60904,0.070728,-0.21981,-0.41629,-0.86056,-0.072223,
-0.18561,0.34085,0.27639,0.36535,-0.20244,-0.82375,0.23024,-0.13347,0.12828,-0.12609,-0.12705,-0.078466,0.56865,0.017221,-0.024594,-0.26942,-0.69262,-0.060041,0.08868,-0.64841,0.54714,0.21772,0.038031,-0.29404,
-0.14727,0.28656,0.022368,0.10953,0.34989,0.0050132,-0.17192,-0.01465,-0.23141,-0.019887,-0.26078,0.058549,0.12561,0.37988,-0.20477,-0.24514,0.34167,0.14753,0.13623,0.043633,0.42754,0.21709,-0.32894,-0.2641,
0.10701,0.47901,0.37951,0.072059,-0.37506,0.23423,-0.27409,-0.13772,0.56709,0.083181,-0.4389,-0.17294,0.30807,-0.25386,0.33388,0.11323,0.389,0.12589,0.23563,-0.22588,-0.14489,-0.25744,0.047607,-0.10097,
0.18823,0.19645,-0.030325,0.12207,0.017251,0.23065,0.21601,0.18826,-0.32149,-0.22879,0.050384,0.1042,-0.30654,0.38841,-0.1915,0.25685,0.60064,0.41305,0.0662,0.0081672,-0.052444,0.52733,0.32658,-0.43871,
-0.074748,-0.044329,0.50271,-0.20519,0.1638,-0.25711,0.13512,-0.79691,0.18591,0.015807,-0.3382,0.22269,-0.13502,-0.048582,-0.37497,0.11284,0.26455,0.34287,0.20286,0.5447,-0.14577,0.32627,0.14708,-0.28355,
0.057753,0.46866,0.12068,0.12267,0.49078,-0.094125,-0.16751,0.23189,-0.012721,-0.49181,-0.083022,-0.12835,-0.26746,-0.37762,-0.18806,0.21211,0.17958,-0.36836,-0.19027,-0.10364,-0.12752,-0.30028,-0.30329,0.28689,
-0.2508,-0.026997,0.09312,-0.055855,0.19387,-0.35013,0.58666,-0.29925,-0.30136,-0.22916,-0.3199,-0.281,-0.06662,-0.14125,-0.19978,0.68915,0.24834,0.07403,-0.78502,-0.24463,-0.11078,-0.10827,0.4566,0.28461,
0.27884,0.55146,0.086613,-0.35124,-0.025126,-0.14536,-0.10263,-0.18683,-0.49429,-0.099092,0.39403,0.16623,0.10116,-0.25263,-0.36367,-0.047533,-0.012427,0.091636,-0.5006,-0.35718,-0.16825,-0.14349,-0.079221,-0.048589,
-0.3827,-0.48119,-0.32895,0.13443,-0.14914,0.45531,-0.25546,-0.25939,-0.26324,-0.01529,-0.28881,0.40749,-0.28238,-0.16003,-0.61425,-0.27454,0.3197,-0.018986,-0.24264,-0.20085,-0.036839,-0.062264,0.024226,0.018122,
-0.76154,-0.76133,-0.027469,-0.22539,0.079327,-0.29627,-0.17744,0.23164,-0.094928,-0.26443,-0.35503,0.10793,-0.34757,0.51981,-0.30081,0.42069,-0.42835,-0.0084776,0.011687,-0.2065,0.25108,0.019323,0.53605,-0.19135,
-0.55047,-0.49048,-0.016723,-0.43998,0.17453,-0.093267,0.15314,0.42283,-0.5154,-0.21868,0.27633,0.30342,-0.21274,0.18609,0.053919,-0.14562,-0.24785,-0.023752,-0.035761,0.15528,0.036375,0.47558,0.43667,-0.094753,
0.055556,0.13428,0.052283,0.013639,0.12343,0.268,-0.15494,-0.0678,0.10434,-0.038352,-0.26505,0.11674,-0.23857,0.23552,0.076414,0.31742,-0.0058441,0.58313,0.51216,0.20658,0.27971,0.17932,0.0675,-0.84583,
-0.38377,0.011427,0.67559,-0.29508,-0.23001,-0.36441,-0.25189,-0.40126,-0.055344,-0.24964,0.38715,0.17207,-0.25144,0.079293,-0.46604,0.20515,0.5921,-0.16272,-0.11706,-0.20762,-0.12562,0.35698,0.23475,-0.58409,
0.15948,-0.4118,-0.3988,0.1105,0.35599,-0.24282,0.25801,0.16984,-0.013152,0.48144,0.2451,-0.52143,-0.16344,0.018865,0.068902,0.89512,1.0924,-0.49586,0.45698,-0.51005,0.027806,-0.18682,0.53054,0.28398,
-0.18876,0.59584,-0.74061,-0.012005,0.14447,-0.41149,-0.14212,-0.52729,0.54336,0.43124,0.015739,-0.41489,-0.72844,-0.60306,0.57429,0.19899,0.19963,0.35885,-0.44624,-0.23262,-0.22397,-0.42282,0.52241,0.40543,
0.21491,0.093641,0.091368,0.38463,-0.75227,-0.43159,-0.23429,0.32747,-0.61143,0.071116,0.78303,0.10492,0.15202,-0.68386,-0.26585,-0.22722,0.35361,0.55697,-0.12061,-0.15846,-0.026056,-0.087244,-0.34421,0.20688,
-0.13063,-0.43792,-0.35803,-0.061476,0.16985,0.25374,-0.47056,-0.16582,-0.46782,0.22051,-0.082391,0.055643,-0.21802,0.15586,-0.62791,0.030033,0.053682,-0.20248,0.0013328,0.036408,-0.020768,0.02362,-0.42184,-0.034366,
-0.46233,-0.62831,-0.40009,0.10339,0.28043,0.4932,-0.019536,-0.013004,-0.42234,-0.5116,-0.27111,0.63914,-0.27297,0.64734,-0.76159,0.068205,0.097798,0.3547,0.31951,0.16773,0.3174,0.1301,0.25981,-0.65744,
-0.055072,-0.020165,-0.42486,0.60929,-0.55557,-0.053189,-0.2225,0.11043,-0.26521,0.0055155,-0.50404,-0.10927,-0.30282,-0.042119,-0.56476,-0.59916,-0.49741,-0.061253,0.16607,0.25863,-0.45289,-0.24685,-0.11973,-0.25805,
-0.32121,-0.04425,0.18356,-0.24878,-0.1962,-0.0866,-0.094585,-0.14584,-0.038195,0.33319,-0.48505,-0.69083,0.16869,-0.51738,0.12043,-0.19192,-0.38157,-0.38857,0.19386,-0.22573,0.17597,0.33394,-0.3983,0.22038,
-0.16856,-0.15549,-0.29932,0.46515,-0.098306,0.53133,-0.48153,-0.14616,0.13351,0.253,0.081844,0.059971,-0.085112,-0.049724,-0.058795,-0.21616,-0.4592,-0.023827,-0.20805,0.082792,-0.0048134,-0.24418,-0.26693,0.12754,
0.28251,-0.37931,-0.50273,-0.49433,-0.11106,-0.46051,-0.019143,0.28363,-0.15493,0.059702,0.22405,-0.18983,0.045767,0.33622,0.062755,-0.03792,0.21367,0.12742,0.39883,-0.17934,0.03303,0.26552,-0.23337,0.31493,
0.039492,0.51168,0.037772,0.11891,0.13465,0.53176,-0.715,0.23579,0.17719,0.49759,0.019998,-0.046819,-0.58607,0.31531,0.018193,-0.34509,-0.16379,0.082079,0.78392,0.024671,-0.064617,-0.19373,0.04002,-0.28901,
-0.18103,-0.56047,0.32868,0.28246,-0.11665,-0.16741,-0.078697,0.01843,0.58112,0.24156,0.32023,0.29329,0.21382,0.34686,0.17364,0.016343,0.095831,0.053895,-0.054664,0.21849,0.14933,0.16673,0.24425,-0.34815,
-0.24164,-0.3462,-0.4185,0.18198,0.1285,0.35679,-0.44462,-0.36747,-0.52571,0.23717,0.049435,-0.33267,-0.50822,-0.1485,-0.15159,-0.24288,0.98772,0.016784,0.44547,0.33758,-0.051362,0.054102,-0.21871,-0.090425,
-0.37166,-0.16415,-0.44701,0.23623,0.39817,-0.094193,0.07948,0.12259,0.11059,-0.40141,0.28842,-0.042785,-0.28824,-0.11891,-0.3863,0.11499,0.051232,-0.56095,0.30996,0.17416,0.1945,0.28333,-0.1535,-0.39853,
-0.12448,-0.17899,-0.12515,0.10314,-0.10839,0.24397,0.039337,0.18868,-0.18247,-0.30251,0.10087,0.29809,-0.30322,0.21221,-0.42044,-0.45184,0.28269,0.50379,-0.075193,0.0494,-0.023301,0.076521,0.095971,0.26333,
0.45955,-0.40178,0.8391,-0.36812,0.24692,-0.0029871,0.49681,0.34804,-0.12752,0.098608,-1.3307,-0.27744,-0.1747,-0.17443,0.028312,0.064246,0.48034,0.70103,0.00027811,-0.21343,-0.056936,-0.40933,0.77345,0.18331,
0.20397,-0.0066308,0.046634,-0.3857,-0.083641,-0.16514,0.13854,0.20242,0.31166,0.31568,0.00066825,0.32327,-0.41895,-0.24088,-0.39139,0.08021,-0.41997,0.014799,0.48482,0.618,0.014094,-0.86753,-0.082121,-0.70531,
0.33287,0.57951,-0.71965,0.035709,0.060185,-0.62978,-0.02043,-0.34849,-0.17381,-0.35324,0.10699,0.54374,-0.32516,-0.55803,0.55407,0.04126,0.30616,0.16732,-0.40678,-0.43477,-0.1347,0.13992,0.014994,-0.15823,
-0.066957,0.27307,0.39395,-0.5771,0.77519,0.093118,0.53285,-0.12944,0.025288,-0.30505,-0.18579,0.17152,0.046373,-0.0122,-0.17111,0.35893,-0.056233,0.073025,0.014666,-0.24126,-0.30864,0.015941,-0.14511,0.37411,
0.32385,-0.50548,0.25909,-0.3854,-0.3924,0.71942,-0.29697,-0.22913,0.15502,0.11036,0.36982,0.11854,-0.25862,0.10371,-0.34284,0.13645,0.23836,0.29606,-0.2814,-0.35077,-0.042041,-0.5275,-0.39257,-0.14666,
0.43369,0.48997,-0.089944,0.050113,-0.11866,0.13312,0.28513,0.14805,0.76418,-0.28583,0.61663,-0.14672,0.14659,-0.01657,0.75881,0.2544,-0.44977,0.13246,-0.73439,-0.24201,0.0058584,-0.14418,0.17117,-0.18976,
0.55817,0.78313,-0.13059,-0.22119,-0.70879,-0.21413,0.6307,0.10397,0.37694,0.2503,0.25342,-0.20177,0.23912,-0.60364,0.66386,0.31907,0.38611,0.018023,-0.0085992,0.37939,-0.75711,-0.73091,-0.38325,0.31746,
-0.13929,0.11427,0.62317,0.48903,0.035653,-0.68915,-0.17261,-0.24483,0.74604,0.56458,-0.37759,-0.026266,0.30252,-0.065126,0.2949,0.19739,-0.055676,0.60247,-0.094802,0.12803,-0.42919,0.25491,-0.08723,-0.2804,
-0.23438,0.1812,0.41126,-0.16843,-0.10352,-0.10198,-0.078058,0.47919,-0.11168,-0.093804,0.076427,-0.40126,-0.060363,0.20762,-0.48878,-0.4347,0.076317,-0.26335,0.07189,0.39204,0.11456,0.51758,-0.075973,-0.3052,
0.24664,0.094729,0.28085,0.10637,0.34135,0.12658,0.060867,0.09775,-0.032601,-0.20198,0.4208,-0.0083771,0.42019,-0.20052,-0.072369,-0.042769,0.45021,0.15871,0.057255,0.10843,-0.12077,0.57598,-0.16228,-0.75993,
0.38502,0.33106,0.061653,0.53415,0.24443,0.085326,0.064564,-0.36766,0.46891,-0.33501,-0.086875,0.32742,-0.30502,-0.19001,0.33851,0.22982,0.028782,-0.21349,-0.58592,-0.12425,-0.10632,-0.15073,0.17806,-0.26832,
-0.14636,0.024196,0.29739,0.18596,0.42944,0.17581,0.4378,-0.30432,-0.30638,-0.45583,-0.34595,-0.03597,-0.036387,-0.19358,-0.48599,0.53342,0.64708,-0.11585,-0.67436,-0.95614,-0.046784,0.096431,-0.003307,0.66361,
-0.077567,0.35758,-0.14661,-0.36179,0.021271,0.62917,-0.070685,0.030257,-0.12468,0.37784,0.38778,0.30473,-0.17643,-0.24486,-0.18116,0.20028,0.33786,0.20923,-0.43613,-0.32729,-0.28456,0.001288,-0.51805,0.077147,
-0.17399,-0.1921,-0.037743,0.15139,-0.018468,0.12171,-0.16737,-0.18509,-0.22534,-0.76756,-0.38636,0.33245,0.071415,-0.13008,-0.1888,0.023723,-0.35718,-0.85205,0.047605,0.32182,-0.21684,-0.57269,0.5463,0.22594,
-0.12987,0.29604,0.25028,-0.093949,0.52526,0.23324,-0.24686,-0.022522,-0.20439,-0.38035,-0.22997,-0.058542,0.24393,-0.0001228,0.027402,0.47547,0.23277,1.1786,-0.21121,-0.047162,0.35287,0.061112,-0.0099866,0.12864,
-0.44328,0.089885,0.35361,0.20066,-0.3317,-0.1855,0.010986,-0.072578,0.3054,0.4601,-0.50008,-0.021813,0.6876,0.059327,0.15351,0.40526,-0.2446,0.25155,0.2719,-0.17429,-0.25611,-0.21062,0.49344,0.078163,
0.62045,-0.34123,0.084964,-0.40016,0.013808,-0.13038,0.21672,0.017354,-0.1733,-0.15697,-0.5301,-0.22657,-0.080522,-0.01667,0.56598,0.017539,0.13748,0.32225,0.3572,0.0092444,-0.42795,-0.58886,-0.037663,-0.13381,
0.2153,0.59546,-0.50518,-0.29581,-0.001743,-0.091177,0.35663,1.0124,0.30179,0.48935,0.14576,-0.098602,0.048558,-0.68204,0.06472,0.82421,0.061358,0.38993,0.1869,-0.091909,0.41103,-0.21738,-0.046517,-0.10996,
0.47109,0.50741,-0.06875,-0.1617,-0.017739,-0.22784,0.11122,0.47523,0.010095,0.061126,-0.0061859,-0.18518,-0.0087508,0.25218,-0.10373,-0.23375,0.19253,-0.11663,-0.32018,-0.36036,0.29318,-0.056925,0.35957,-0.38746,
-0.28462,-0.11191,0.36109,-0.089521,-0.10438,-0.0014374,0.037528,0.29936,-0.18561,0.059704,0.62539,-0.46463,-0.06163,-0.11176,-0.35683,0.33842,-0.38438,0.90701,0.16706,-0.65335,0.26946,-0.80926,-0.1956,-0.18127,
0.077755,-0.28175,-0.10997,-0.1723,-0.059064,0.26674,-0.19693,0.80529,-0.084958,-0.21007,0.0055858,0.09579,-0.040893,0.090231,0.065374,0.12284,0.048615,0.019704,0.30404,-0.30786,0.31953,-0.15738,-0.28755,0.27521,
0.010246,-0.48017,-0.25602,0.40766,-0.21562,-0.10449,0.11082,-0.80985,-0.49901,0.75211,-0.041611,-0.11682,-0.34315,0.18955,-0.49771,-0.28778,0.070281,0.16044,0.45718,-0.041179,0.6746,-0.056363,-0.2904,0.3103,
-0.18758,-0.1335,-0.20809,0.10495,0.44879,0.027111,-0.13146,0.21428,-0.08637,-0.30102,0.48336,-0.13213,-0.45797,0.095606,-0.40593,-0.32809,-0.0049781,-0.6379,0.051614,0.41227,0.054709,0.09379,0.015215,-0.064442,
0.59811,0.48795,-0.33528,-0.18417,-0.018644,0.65687,0.17339,0.24219,0.18659,-0.16336,0.58221,-0.36408,0.10588,0.10964,-0.34812,-0.1042,0.2165,-0.11919,0.23415,-0.21195,0.046547,-0.13531,-0.18622,0.23407,
-0.19871,0.10544,-0.52105,0.40676,-0.46129,-0.22074,-0.31854,-0.05179,-0.11753,-0.51933,-0.035265,0.22081,-0.38358,-0.27633,0.46239,-0.2591,-0.43715,-0.45248,-0.13816,-0.098853,0.45452,0.095026,-0.51398,0.16641,
0.18329,0.094053,-0.24784,0.085989,0.14544,0.25292,-0.0055272,-0.0088646,-0.13114,0.56513,-0.17104,-0.30718,0.40183,0.050607,0.34669,0.10971,-0.40617,-0.37362,-0.37532,-0.23429,0.22951,-0.06967,0.19537,0.38356,
0.097745,-0.33582,0.22653,-0.11819,0.059246,0.046147,0.4093,0.44794,0.44224,0.17963,0.015177,0.15969,-0.1002,-0.45558,0.48886,0.47695,0.63405,-0.23946,-0.1526,-0.24302,0.094456,-0.21949,0.26914,0.46581,
-0.21055,0.36425,0.2406,0.11502,-0.073755,0.0013805,0.26232,-0.27093,0.38376,-0.044216,-0.4337,0.0081916,-0.1449,-0.12659,0.19103,0.34445,0.65906,0.1024,-0.089045,-0.49746,0.050916,-0.37019,0.88426,0.5178,
0.57798,0.024058,-0.015415,-0.43647,-0.25052,0.32822,-0.29928,0.15997,-0.1308,0.57261,0.2311,0.46967,0.030708,-0.28629,-0.27144,-0.2734,0.26061,0.33576,-0.26904,-0.076506,-0.14124,-0.37823,-0.31585,0.15844,
-0.30618,-0.29846,-0.2353,-0.22614,0.29988,0.12893,-0.005928,0.4191,0.075023,0.25696,-0.14818,0.61142,-0.036919,0.038611,-0.090882,-0.055648,0.14548,-0.26903,-0.19511,0.38531,-0.36118,-0.34617,0.071624,0.05676,
0.17614,0.41019,0.50361,-0.64544,-0.20375,-0.45065,-0.068323,-0.01271,-0.40742,-0.14554,0.22466,0.11351,0.25129,0.3633,0.084404,-0.038094,-0.3055,0.29597,-0.17009,0.35301,0.21112,-0.23114,0.45076,-0.18201,
-0.3038,-0.098937,0.21096,-0.18794,0.17034,-0.29493,0.25586,0.58448,-0.276,-0.17453,0.26795,-0.014031,0.27049,0.47332,0.33947,0.37366,0.1951,0.26472,-0.3959,-0.44694,0.50891,-0.18004,-0.23039,-0.22272,
0.18583,-0.19278,0.050698,-0.2433,0.60455,0.0069177,0.24298,-0.22251,0.021408,-0.53792,0.21555,0.082709,-0.54926,0.24591,0.3239,-0.069288,0.48285,-0.2347,-0.038356,-0.33925,-0.071264,-0.0051158,-0.031306,-0.1821,
0.49985,0.44348,-0.053028,-0.65544,0.27954,-0.40431,0.21366,0.26479,0.14511,0.34674,-0.54751,-0.38713,0.028771,0.18851,-0.033242,0.50572,-0.094327,-0.27156,-0.29815,0.059226,0.090494,0.018258,0.42822,-0.054003,
0.21825,0.54077,0.17726,-0.29481,0.2685,0.22179,0.056875,0.051636,-0.59082,-0.2278,0.40656,0.20371,-0.44019,-0.7147,0.4493,0.012605,0.044576,0.28323,-0.10058,0.047836,0.17911,-0.059371,-0.37073,-0.037032,
0.086639,0.21183,-0.026882,-0.31499,0.17718,-0.28837,-0.0043791,0.036292,0.26925,-0.42253,0.2006,-0.6581,0.055498,0.17501,0.20837,0.27529,-0.18086,0.016667,-0.15433,0.040243,-0.14694,0.47946,-0.67334,-0.21591,
0.40499,0.15608,-0.13755,-0.036397,0.40923,0.38439,0.02362,-0.17351,0.12288,0.084696,0.53275,0.038552,-0.13652,-0.0094387,0.19836,0.46904,0.15635,0.12264,0.21886,-0.51648,0.44848,-0.69856,-0.036028,5.5827e-05,
-0.56199,0.3553,0.32396,-0.63607,-0.16757,0.10771,-0.16888,-0.00077195,0.37164,-0.53119,0.51291,0.38002,0.1799,-0.04912,0.26577,0.27186,-0.28352,-0.33139,-0.73399,0.10172,-0.26592,-0.23126,0.12517,-0.095743,
0.45095,0.83119,0.073858,-0.50729,-0.31711,-0.19363,0.41071,-0.61479,-0.72033,0.34865,-0.29017,0.60004,0.04666,-0.26635,0.14418,0.31182,0.089582,0.37238,0.027784,0.54706,-0.36763,-0.99905,-0.085294,0.17552,
-0.21645,-0.07928,-0.17719,-0.15973,0.62393,0.11348,0.32529,-0.071962,-0.14647,0.033904,-0.013786,0.1054,0.46366,0.062935,0.71396,0.23181,-0.51913,0.2304,0.30752,0.05847,-0.36211,-0.38954,-0.22391,0.15172,
0.45989,-0.0034421,-0.047073,-0.42729,0.0090177,-0.23973,0.0048332,-0.10455,0.09197,0.052391,0.12597,-0.50219,0.29248,-0.49034,0.18212,-0.52599,-0.082093,-0.43708,0.58913,-0.12822,-0.092105,0.25131,0.13267,-0.09905,
0.058663,0.26812,-0.48591,-0.11979,-0.40536,0.006002,-0.0075124,0.23609,0.24586,0.25119,0.11663,-0.22534,0.13442,-0.25875,-0.31099,0.43735,0.068771,-0.3657,0.32031,-0.17359,0.13671,-0.020099,0.0015273,-0.23868,
0.021399,-0.12216,-0.18698,-0.72887,0.15426,-0.77116,0.026283,0.28896,0.49259,-0.31534,0.19357,-0.065435,-0.12244,-0.094047,0.030389,0.39482,0.49035,0.11529,0.15636,-0.068239,-0.079395,0.18704,0.29581,-0.3058,
0.13249,0.30478,-0.2002,-0.30704,0.4542,-0.17334,0.16762,0.053098,-0.2656,-0.040991,-0.024094,0.081848,-0.43677,-0.70351,-0.35529,0.57338,0.25716,0.20525,-0.74208,-0.14821,0.097818,-0.01662,0.054298,0.63237,
0.16568,-0.22131,0.27979,-0.043862,0.041149,0.0011058,0.36416,0.15187,-0.38019,-0.032011,-0.062442,-0.41238,-0.04142,-0.20693,0.13625,0.03142,-0.10615,-0.30591,0.45768,-0.17805,-0.75169,-0.14678,-0.29911,0.43261,
-0.26347,-0.1436,0.095023,-0.012578,-0.16729,-0.40342,0.12864,0.46268,0.37442,-0.39178,-0.20011,-0.80391,-0.23205,-0.44617,-0.10297,0.25127,-0.040243,0.1719,0.42323,-0.22293,0.29934,-0.13948,0.85381,-0.24364,
-0.13437,-0.1486,-0.15444,-0.13413,0.20921,-0.26881,-0.4683,0.20575,0.37394,0.32247,-0.5424,0.032191,-0.28202,-0.074355,0.16903,0.53793,0.43724,0.24854,0.12984,-0.70425,-0.082167,0.19042,-0.41491,0.40576,
-0.11589,0.072607,0.41518,0.23298,0.25182,-0.1035,-0.20423,-0.11457,0.84558,0.20473,-0.51045,-0.49222,-0.31013,-0.68815,-0.41641,0.24044,-0.0084054,0.40991,0.038038,0.148,-0.15622,0.48536,-0.14926,0.12609,
0.095627,-0.29613,0.19742,0.028533,0.42474,0.28509,-0.20777,0.33459,-0.19542,0.057697,-0.10645,-0.25311,-0.30682,0.050838,-0.41543,-0.23423,-0.28892,-0.032629,0.24192,0.28409,0.31517,0.57306,0.081107,-0.64646,
-0.061614,-0.21253,0.35478,0.68363,0.29459,-0.00093247,0.07513,0.10757,0.057307,-0.45327,0.82198,0.3217,0.11277,-0.020018,-0.36982,0.029251,0.30706,-0.16103,0.076369,-0.15889,-0.084382,0.3366,-0.22226,-0.92129,
0.14375,0.023081,-0.10885,0.14082,0.14219,-0.20493,0.062238,-0.31248,0.012699,-0.015053,-0.26091,-0.54205,0.11671,0.090657,-0.22067,0.20356,-0.30161,0.1071,-0.06827,0.21366,-0.20573,-0.43323,0.14331,0.070608,
0.19454,-0.51591,-0.13796,0.24097,-0.77102,0.028237,0.11185,-0.012251,0.29534,0.028922,0.20131,-0.10066,-0.083608,0.18057,0.070924,-0.084953,0.23191,0.081808,-0.10379,-0.29224,-0.1145,0.0084512,0.27243,-0.18219,
-0.2299,0.52193,0.056849,0.057087,0.2666,-0.42467,0.51105,0.74676,0.071232,0.1929,-0.071053,-0.11434,0.15978,-0.092825,0.19504,0.19068,-0.068041,-0.15105,0.28529,-0.076133,-0.32046,0.17367,0.013229,-0.28037,
0.38902,0.71494,0.40973,-0.51412,-0.17938,-0.39253,0.27176,0.29622,0.56977,-0.32254,0.39462,0.012343,0.46532,-0.040277,0.65679,0.48032,-0.46662,0.07023,-0.21834,0.12267,-0.20786,-0.038018,-0.23062,-0.28613,
0.45622,0.33704,0.10311,-0.44183,-0.43522,0.0022341,0.64515,-0.13767,0.12096,0.48725,0.26201,-0.21222,0.012659,-0.23215,0.74221,-0.074258,0.18627,0.056664,-0.011016,0.14737,-0.33713,-0.28562,-0.22695,0.26719,
0.19011,0.26392,0.62164,0.48923,-0.01668,-0.35125,-0.19405,0.013107,0.60677,0.57735,0.075289,-0.19119,0.27135,-0.12399,0.014856,0.11512,-0.18926,0.17591,0.35549,0.041985,0.095149,0.59432,-0.052673,-0.12849,
0.13735,0.29345,0.3035,0.31438,0.15274,0.30376,0.57909,0.11637,0.22312,-0.33782,-0.26188,0.71121,-0.31296,-0.063519,-0.17706,0.61287,0.082559,0.47515,0.36215,-0.46662,-0.14027,0.042108,-0.060291,-0.45149,
-0.1936,-0.12795,0.60077,-0.087095,0.60078,0.094802,0.39665,0.12578,-0.35365,0.19742,-0.0029935,-0.011169,0.30411,-0.62623,0.22278,0.097511,0.24104,-0.062609,-0.25055,-0.44972,0.093569,0.33123,0.22581,0.057872,
-0.4236,0.22306,0.49193,0.56064,0.028075,0.40311,0.29434,0.17429,-0.19402,-0.32054,0.72119,0.56055,-0.50908,-0.42837,0.25352,0.2392,-0.11513,-0.06566,-0.29134,-0.29547,-0.065004,-0.035546,-0.1975,0.092025,
0.24244,0.043992,-0.071136,-0.21381,1.0115,-0.46443,0.3085,-0.1,-0.14447,-0.31831,0.19686,0.13274,0.026489,0.13166,-0.086638,0.26176,-0.37052,-0.36953,0.076542,0.24721,-0.29806,-0.05703,-0.27714,0.32748,
0.30935,-0.59681,0.19642,0.22608,-0.24331,-0.10422,-0.058573,-0.19062,-0.23795,-0.16356,0.48197,-0.32297,0.036091,-0.59958,-0.099406,0.17463,-0.42036,-0.63152,-0.13884,-0.57666,-0.062228,-0.36043,-0.2572,-0.043812,
-0.065791,-0.40294,-0.14375,-0.0078971,0.54554,0.4197,-0.19792,-0.27661,-0.45847,0.1926,-0.069232,0.15697,-0.20036,0.30701,-0.46556,-0.56811,0.13458,-0.14934,0.42086,0.24231,-0.070603,0.057131,-0.3883,0.13915,
-0.16542,0.02534,0.12623,0.0014978,0.080466,-0.26652,-0.41795,0.18675,-0.34195,-0.14335,0.32873,0.2449,0.089631,0.23721,-0.39261,-0.23287,-0.36135,-0.071707,-0.023771,0.38716,0.20297,0.11407,0.35986,-0.024619,
-0.082484,-0.16196,-0.68854,-0.40009,-0.10544,0.66818,0.47554,0.57378,-0.84082,-0.41517,0.11046,0.23265,-0.22101,0.51286,0.26267,0.27306,-0.38717,0.15574,0.1958,-0.36387,0.49135,0.5486,-0.14088,0.013404,
-0.045785,0.070801,0.68372,0.23785,-0.24381,-0.21892,0.11114,0.041553,0.4169,-0.090889,-0.38618,0.59159,-0.40922,-0.26754,-0.049941,0.21924,-0.07451,0.52351,0.37531,-0.18398,-0.16011,0.0091944,0.054926,-0.7584,
-0.56535,-0.20158,0.16177,0.30733,-0.019509,-0.32209,0.075698,0.1052,-0.58052,-0.069971,0.43983,0.55524,-0.085518,-0.57579,0.47969,0.12018,0.018382,-0.32144,-0.17062,-0.21191,0.27549,-0.14909,0.40869,0.16912,
-0.42497,-0.43767,0.24754,0.11688,0.057377,0.42283,0.5488,0.010955,-0.25341,-0.080845,-0.25546,-0.10312,0.41781,-0.36236,-0.49347,0.079901,0.01806,0.34357,0.038596,-0.5807,-0.36063,-0.11106,-0.086507,0.070313,
0.11276,0.59188,0.36816,-0.36368,0.502,0.24624,0.13314,-0.29182,-0.26893,-1.0309,-0.39024,0.26214,-0.52169,0.1191,-0.4469,0.2127,0.4694,0.009635,-0.1147,0.050986,-0.43434,0.23161,-0.28905,-0.12144,
0.13863,-0.50698,0.010209,-0.41486,0.049363,0.19308,0.044215,-0.48784,-0.064514,-0.094307,-0.59995,-0.47106,-0.018648,0.088045,-0.13794,0.31889,-0.18019,-0.74587,0.58134,0.11652,-0.32026,0.21908,-0.19799,0.063404,
0.42537,0.11223,-0.11011,-0.51552,0.29753,0.32047,-0.62968,-0.16444,-0.4959,-0.7684,0.19481,0.59587,-0.133,0.20807,-0.30772,0.016219,0.25716,-0.385,-0.12451,0.28856,-0.40582,-0.12175,0.14591,0.035529,
0.0097989,0.25993,-0.5039,0.52728,0.20392,0.013645,-0.07923,0.076065,0.2712,-0.11644,-0.30441,-0.11537,0.032128,0.062895,0.1897,-0.16842,-0.054236,0.57765,-0.24279,-0.2291,-0.050198,0.12662,0.014546,-0.19931,
-0.14855,-0.15128,0.015692,0.15199,-0.21838,-0.38829,0.11326,-0.080935,-0.21402,-0.35415,-0.54292,0.75063,-0.11876,0.58039,-0.077403,-0.60877,-0.21392,-0.15488,-0.17308,-0.37817,-0.31062,-0.11396,-0.36295,0.74392,
0.50839,-0.31831,-0.59604,0.28998,-0.079948,0.14138,-0.41279,0.052746,-0.049219,0.63566,-0.34499,0.21602,-0.29282,-0.32631,0.35724,-0.034232,0.27993,0.18011,-0.16558,-0.49715,-0.086023,-0.3455,0.20765,0.050384,
0.31351,0.12116,-0.25441,-0.026461,-0.090292,-0.19787,0.41026,0.11437,-0.30581,0.24798,-0.28432,0.18437,-0.11119,-0.37725,0.20581,0.11587,-0.49771,-0.28227,-0.27062,-0.41415,0.48174,-0.64798,0.12898,0.13398,
-0.34635,-0.0076965,0.2936,-0.049988,-0.063596,-0.036776,0.031718,0.53325,0.23026,0.37948,0.22232,-0.60659,0.28434,0.29312,0.052494,-0.40008,-0.089294,0.18693,0.58186,0.48382,0.40063,-0.012778,0.42586,-0.053359,
0.26704,-0.27274,-0.68907,-0.066973,-0.48563,0.083541,-0.71298,0.066235,0.35915,0.13985,0.71871,0.041322,0.051619,0.58759,0.26555,-0.56989,-0.59877,-0.26495,0.33174,0.53763,0.10271,0.16412,0.14242,-0.65932,
0.057698,0.096507,-0.2445,0.84265,0.16603,-0.45148,0.10934,0.19078,0.31128,-0.36151,-0.19815,-0.26505,0.086239,0.20309,0.29729,-0.068783,0.14916,0.20609,0.30967,-0.032905,0.47735,0.33326,0.95748,-0.38136,
0.25142,0.26924,0.17288,0.40205,-0.47461,-0.12719,0.39353,-0.39531,-0.1677,-0.090173,0.049983,-0.03249,0.11922,0.24286,0.087806,0.30755,-0.096126,0.37086,0.085104,-0.32305,0.47274,0.4641,-0.3257,0.0052705,
-0.16686,0.0067945,-0.046324,0.52434,0.08432,0.37538,-0.12362,0.14401,-0.17833,0.55767,0.020292,0.072604,0.4792,0.30569,0.036387,-0.20075,0.41101,-0.051275,0.23758,0.12468,0.018904,0.57267,-0.45199,-0.072853,
0.18268,0.52229,0.026382,-0.12238,-0.55316,0.2952,-0.30055,-0.35428,0.35068,0.25493,-0.26581,0.05386,0.33512,-0.47835,0.30106,-0.042611,0.097993,0.19464,0.00051709,-0.081311,0.27756,0.057733,0.15305,0.18637,
0.47932,0.2786,0.21806,0.23787,0.080814,0.35386,0.19517,0.23678,0.076915,0.23315,-0.10773,0.57145,-0.04992,-0.32404,-0.16944,0.34676,0.54251,0.41372,0.081955,0.058919,-0.28095,-0.50151,0.41621,-0.16572,
-0.10766,0.25996,0.33498,-0.26326,0.027031,0.055575,0.72827,-0.049544,-0.18792,-0.30001,0.14236,0.31669,0.37832,-0.82864,0.41896,-0.081861,0.31503,0.22993,-0.26224,-0.18257,0.42162,0.20838,0.13483,0.12168,
0.17783,0.32709,0.95581,0.53554,0.1747,0.35875,0.43597,0.33641,0.2206,-0.17704,0.074684,0.14816,0.10493,-0.48113,0.080843,0.31561,0.55645,0.10455,0.22002,-0.36888,0.71785,-0.092793,0.58247,0.49171,
0.073768,0.38665,0.014116,-0.31988,0.0041503,-0.12761,-0.10974,-0.45824,0.63337,0.15344,0.055911,0.14439,-0.76484,-0.25931,0.48886,0.25794,0.35009,0.35684,-0.10192,-0.56087,0.15246,-0.22869,0.271,0.084597,
0.47915,0.098706,-0.50565,-0.097558,-0.18696,0.5604,-0.27131,-0.2852,-0.049311,0.51298,0.3027,0.40379,-0.19629,0.036776,0.13703,-0.098985,0.40373,0.64592,-0.20103,-0.19077,-0.081891,-0.018748,0.14734,0.21942,
0.072316,0.077829,-0.29237,0.096351,0.16162,0.18304,0.038662,0.17527,-0.22594,0.17705,0.037997,-0.20096,0.10134,0.14427,-0.25897,0.36385,0.29482,0.3542,0.0026447,0.13087,-0.11397,0.049405,0.16668,0.12614,
-0.18716,-0.25563,0.40484,-0.12647,-0.076781,-0.030821,0.32183,-0.1233,0.090622,0.083432,0.0089898,0.17132,-0.15052,-0.13476,-0.13442,-0.046978,0.055413,-0.20076,0.063227,-0.32788,-0.17027,0.083894,-0.13104,-0.13632,
-0.28676,-0.086557,0.49182,-0.22318,0.20703,0.059038,0.071051,-0.15229,-0.21911,-0.17485,-0.10256,-0.32756,0.063718,0.32726,-0.056705,-0.071749,-0.27055,-0.17658,0.36247,-0.09165,-0.16071,0.028389,-0.032514,-0.58745,
0.038547,-0.21067,-0.095842,0.40486,0.040374,-0.40867,0.84108,0.086897,-0.37306,-0.31078,0.13133,-0.22902,-0.15503,-0.039594,-0.47891,-0.18063,0.12028,0.28711,-0.24801,0.18854,-0.08951,-0.13744,-0.45307,0.17728,
-0.027254,-0.11574,-0.11563,-0.84086,0.12935,0.20943,0.432,0.40748,-0.50806,0.27037,0.19441,0.45838,0.51082,-0.084611,0.15097,0.25867,0.38056,0.050452,-0.15056,0.2217,-0.17475,0.12083,-0.064051,-0.16312,
0.14443,0.18672,-0.025445,0.69977,-0.026369,-0.52359,0.11223,0.070595,-0.14869,-0.12315,0.35416,-0.059849,-0.11088,0.052768,-0.1279,-0.46118,-0.028897,-0.029643,-0.20742,0.20535,0.14063,-0.65893,0.6378,0.02417,
-0.029962,-0.30548,0.14566,-0.27407,-0.1701,-0.010065,-0.14306,-0.092736,0.071498,0.17556,-0.28814,0.20218,-0.24243,-0.27104,-0.28569,-0.10488,0.048234,0.12876,0.091264,-0.072167,-0.062652,0.39883,-0.025697,0.49565,
-0.43024,0.096164,-0.1262,0.22308,0.81744,-0.20098,0.35861,0.47806,0.43573,0.13049,-0.052148,0.14408,0.009432,0.21928,-0.14351,-0.067581,0.020511,0.0016659,-0.28152,0.90155,-0.20595,-0.30635,0.24648,-0.34798,
-0.06147,-0.048257,0.46126,0.089941,0.0012749,-0.15794,-0.026705,-0.57611,0.021279,-0.02762,-0.24685,-0.067771,0.27617,-0.26354,0.27764,0.026071,0.12273,-0.11368,0.10375,-0.41516,-0.0085202,-0.036556,0.06124,0.10701,
0.027247,0.29843,-0.058,0.22315,-0.31769,-0.21722,0.082703,-0.18949,-0.11304,0.042776,-0.080908,-0.25183,0.049969,0.1048,0.46761,0.82173,-0.35604,0.11257,-0.21794,-0.065683,0.62726,-0.12671,0.26523,0.17904,
0.4934,0.15319,-0.055244,0.103,-0.042913,0.23979,-0.11422,0.051016,-0.006576,-0.30675,-0.41582,0.09952,0.073535,0.019195,0.12163,-0.30361,0.0092678,-0.08909,0.80894,0.015279,-0.012313,-0.24527,0.21497,-0.28572,
0.14349,0.03517,0.045267,-0.25249,0.26989,0.036583,0.20443,0.13781,0.060993,-0.20216,0.16982,-0.30058,-0.16435,-0.084743,0.15691,0.022857,-0.2363,0.039051,0.05046,0.43474,-0.51217,-0.17107,0.0067182,-0.23083,
-0.025962,0.083217,-0.045514,0.097083,0.037331,0.15841,0.38147,0.33713,-0.16038,0.05171,-0.30885,0.015766,0.40223,-0.030726,0.030619,0.053216,0.18686,-0.021016,-0.0088768,-0.16008,-0.12064,0.040082,-0.21354,-0.007213,
-0.094841,-0.13526,-0.18151,-0.6907,0.059618,0.17214,-0.015271,-0.29025,0.14262,-0.0015135,0.096796,-0.033399,0.11079,0.10735,0.23915,0.073112,0.089002,0.20137,-0.18009,0.06488,0.17376,0.40422,0.33536,0.091782,
0.17583,-0.13253,0.4087,0.089328,-0.276,-0.091362,0.08099,0.11147,-0.11441,-0.043592,0.11699,0.57563,-0.54623,-0.071329,-0.2153,-0.3486,-0.040351,-0.018331,0.17545,0.061371,0.089383,0.078011,0.47618,0.12312,
0.59053,0.16029,-0.073344,-0.11702,0.024081,0.066544,-0.2027,-0.13197,0.068875,-0.047462,-0.0072738,-0.040627,0.26982,-0.014909,-0.13206,0.035392,-0.05012,-0.27764,-0.064079,-0.49451,0.12937,0.17655,0.043086,-0.26365,
-0.070868,0.089164,-0.42265,0.022902,0.088549,0.093167,0.1528,0.26119,-0.060509,0.038236,0.19159,0.084984,0.17715,0.29129,-0.14023,-0.0040533,0.052378,-0.15231,0.20289,0.19138,0.077944,0.12194,-0.10677,0.21574,
-0.022947,0.0076384,0.1576,0.24545,-0.32636,-0.22155,0.14892,-0.24473,0.27302,-0.024116,0.42229,0.048371,0.033947,0.0084091,0.05593,0.139,0.72843,0.16898,0.22753,-0.095004,-0.080739,0.039364,-0.21617,0.097447,
-0.18914,-0.11073,0.18838,0.036684,0.37483,-0.071351,-0.016708,-0.14802,-0.011012,-0.086108,-0.17062,-0.21293,0.0014126,0.031041,0.053288,0.19346,0.29172,0.14049,-0.46057,0.21622,0.066776,0.13406,0.25094,0.16884,
-0.086238,0.012449,0.41909,-0.11085,0.2929,0.19364,-0.16089,-0.30085,0.05198,0.22639,-0.39931,0.38664,0.03218,-0.11163,0.03574,-0.11535,-0.19189,-0.14618,0.22322,-0.79522,0.10245,0.059069,0.0733,-0.24077,
0.53795,0.047001,0.53838,-0.16016,-0.11748,-0.44088,-0.17251,-0.027481,0.30829,-0.096326,0.3685,-0.10437,-0.17012,-0.18411,-0.36819,-0.13252,-0.13347,-0.12205,-0.10452,0.063564,0.35647,0.075605,0.041904,-0.50825,
-0.083005,-0.42612,-0.11129,0.30809,0.25068,-0.038952,-0.034154,0.29594,0.096548,0.15351,-0.16311,0.04727,0.06994,0.0060903,0.12305,0.22599,-0.067003,-0.00058691,0.18864,0.11239,0.026927,-0.017786,-0.15231,0.03629,
0.36062,0.070358,-0.43165,0.04511,-0.082015,0.0020245,-0.079689,0.094788,0.038739,-0.46663,-0.090711,-0.40136,0.4069,0.043567,0.17475,0.19414,-0.10569,-0.052379,-0.39939,0.0362,-0.046615,0.006564,-0.35021,-0.062891,
-0.073136,-0.36197,0.11066,-0.096893,-0.15457,0.049761,-0.29302,0.09628,-0.1016,0.099067,0.13442,0.050392,0.31301,0.036353,0.10328,-0.30105,0.0006561,-0.1306,0.13687,-0.10199,-0.072914,0.032084,0.085787,0.36936,
0.0044929,0.15086,-0.14491,-0.066032,-0.042767,0.056628,-0.10765,0.22898,-0.019561,-0.021583,-0.10419,-0.04804,-0.096438,-0.0061221,-0.2418,0.08839,0.19028,0.13876,-0.026469,0.0093478,0.066063,0.0030612,0.12537,0.15531,
0.24095,-0.65039,-0.040219,-0.10561,0.43839,-0.04044,-0.073695,0.4387,-0.18037,-0.0063481,-0.50216,0.1094,-0.054936,0.17863,-0.43914,-0.28384,-0.29531,-0.28807,0.15114,-0.15723,-0.12739,0.060606,0.032547,0.057235,
-0.24504,0.060354,0.1576,-0.16361,-0.40138,-0.15631,0.023675,0.221,-0.015162,0.36811,0.087822,0.032848,-0.11292,0.11148,-0.042045,0.30302,-0.15131,-0.0656,-0.069147,-0.10171,-0.047758,-0.11051,-0.45852,0.079567,
-0.053132,0.15378,-0.096246,-0.12009,-0.54644,-0.061231,-0.24378,0.2161,-0.11753,0.1922,0.029422,0.01104,0.12632,0.21879,0.24005,0.2768,0.10378,0.059133,-0.21185,0.031317,0.48407,0.1199,0.26088,0.27974,
-0.38402,-0.023473,-0.17311,0.38108,0.050048,0.017261,-0.14929,-0.38687,-0.33871,-0.20258,-0.086717,0.020557,-0.29473,-0.07762,0.40388,-0.18708,0.05584,0.18579,-0.096481,-0.12298,-0.55031,-0.014087,-0.057709,0.40369,
0.0077765,0.4926,0.09309,-0.053851,-0.085476,0.19208,-0.28827,0.12612,-0.17944,-0.15273,0.022399,-0.13604,-0.015693,-0.12635,-0.36093,-0.15549,0.091807,-0.092633,-0.31619,-0.16736,-0.70991,-0.10623,-0.25178,0.1173,
-0.58653,0.22884,0.17845,-0.087,0.30918,0.10565,-0.024448,-0.30717,0.0173,0.70532,0.051473,-0.012639,0.3183,0.44195,0.12452,0.3733,-0.14203,-0.0068591,-0.090893,0.11902,0.030509,-0.14063,-0.047342,-0.40066,
-0.12619,0.14074,-0.19563,0.11733,-0.30993,0.10825,0.26785,-0.25439,-0.10691,0.064041,-0.2916,-0.07234,-0.25784,-0.10649,0.30787,0.42692,0.030682,0.2649,0.31132,0.15612,-0.10968,0.043385,-0.18292,-0.27929,
-0.28759,-0.26735,-0.02109,-0.052689,-0.058418,-0.018898,-0.25683,-0.05101,0.13282,-0.27513,-0.36843,0.010976,-0.47716,-0.3483,0.048677,-0.024258,-0.76424,0.030801,-0.099054,0.0049023,0.14659,-0.094214,-0.11887,-0.59872,
0.044004,0.70854,-0.1982,-0.053503,-0.00086644,0.42713,-0.40381,0.18193,-0.24105,0.051124,-0.18379,-0.073925,0.051123,-0.022051,-0.026743,-0.43298,-0.0784,0.43945,-0.22089,0.30353,-0.26973,0.42831,0.30962,-0.13433,
0.041884,-0.34323,-0.026664,0.19788,-0.30926,-0.25782,0.33651,0.22182,0.059439,0.4315,0.73322,0.21816,-0.28172,-0.35356,-0.17699,-0.35145,-0.27629,-0.20665,0.20927,-0.10207,-0.14289,-0.073301,-0.16193,-0.20862,
0.079224,-0.28779,-0.043505,0.42285,-0.4637,0.18566,0.251,-0.34379,-0.56245,-0.25181,0.015704,-0.040083,-0.20225,-0.0098489,-0.44213,-1.0756,0.17404,0.59784,-0.2298,0.038017,0.16217,0.36705,-0.37538,0.48983,
-0.27289,-0.094751,-0.12269,-0.30742,0.13781,0.219,0.13138,-0.25547,-0.22932,0.4869,-0.19168,0.57564,-0.031945,0.29236,-0.057962,-0.038657,0.16939,-0.05011,-0.12995,0.052039,-0.21917,0.1161,0.076638,0.28121,
0.13247,0.75636,0.42661,0.26218,-0.097995,-0.47719,0.18614,-0.195,0.12832,-0.20416,0.074622,-0.1821,-0.17437,-0.40427,-0.27456,-0.67996,0.24121,-0.20605,0.0017221,0.21253,0.34678,-0.073409,0.50085,-0.29796,
-0.61988,-0.61764,-0.003348,-0.095447,0.36338,0.047382,-0.15862,-0.82875,0.42129,0.38078,-0.54615,0.25085,0.3146,0.73385,-0.76144,-0.28312,-0.066496,-0.24446,-0.020005,-0.44029,0.3723,0.91824,0.53079,-0.57509,
-0.56687,1.0824,0.072233,0.19773,-0.10672,0.42266,-0.015625,0.67451,0.55206,0.12994,-0.56667,0.308,-0.38126,0.012585,0.10981,-0.024867,0.1727,0.56809,-0.042801,0.55558,-0.22817,-0.26989,-0.015819,-0.067361,
0.53596,-0.077625,-0.18014,-0.12539,-0.21933,-0.10255,-0.21378,-0.095553,0.14261,-0.27966,-0.014394,0.039304,0.3143,0.19617,-0.07841,-0.050769,-0.46643,-0.5015,-0.16307,0.21791,0.54384,0.23726,0.035027,-0.23128,
0.32333,-0.037209,-0.5535,-0.020828,0.26508,0.62241,-0.47966,-0.20555,0.08469,-0.052963,0.10698,-0.46165,0.20191,0.65604,0.62058,-0.092842,0.05458,0.74481,0.16692,-0.065495,-0.028981,0.67136,-0.084652,0.33978,
0.56909,0.25876,-0.28793,0.038695,-0.062636,-0.084609,0.3859,-0.30489,0.18697,0.22651,-0.20605,0.18299,-0.3308,-0.18682,-0.13714,-0.088084,0.30098,0.057815,0.0067508,-0.11165,-0.15064,-0.23227,-0.019134,0.27941,
0.47016,0.051942,-0.10195,0.10579,0.02632,0.42649,0.1678,0.13598,0.070642,-0.39909,-0.087805,-0.1459,0.087013,0.20278,0.2637,0.27818,0.30002,-0.25398,-0.24788,-0.050816,0.033546,0.42193,-0.13459,0.24656,
-0.10679,0.1666,0.0089904,-0.06183,0.2797,0.10825,0.20347,0.15483,0.076067,-0.058898,0.10017,-0.10828,-0.23639,0.42962,0.090294,0.46723,-0.13192,0.40075,-0.72354,-0.14294,-0.12308,-0.22765,0.26225,0.039307,
0.13746,0.19015,-0.22571,-0.34013,-0.25984,0.041869,-0.35416,-0.048387,-0.072306,0.21808,0.012729,0.052789,0.12097,-0.29318,-0.19923,0.067255,0.38113,0.1403,-0.024801,0.24782,-0.10837,-0.033858,0.2107,0.086759,
0.12822,-0.02094,-0.1123,0.099778,-0.55979,0.33744,0.28328,0.018327,0.043088,-0.090625,0.26625,-0.025136,0.0025566,0.12672,0.42519,0.22567,-0.18292,0.091314,0.13338,0.074149,0.35995,-0.24812,0.10585,0.19063,
0.013324,-0.07131,0.26752,-0.13111,-0.13181,0.16105,-0.36608,0.11719,-0.31272,0.31306,0.032676,-0.070585,-0.14024,-0.23072,0.3415,-0.068397,-0.062728,-0.033294,-0.3209,-0.17662,-0.31708,-0.00085493,-0.31866,0.22241,
-0.33315,0.28574,0.038555,0.57836,0.32816,0.30206,-0.17315,0.16136,-0.27201,0.33267,0.033896,0.03304,0.040496,-0.13534,0.046716,0.023046,0.062429,0.39913,0.099274,0.091505,-0.18137,0.25722,-0.088994,-0.20745,
-0.3991,0.057393,0.064399,0.082414,-0.21336,-0.11809,0.35807,0.047992,-0.086653,0.18025,-0.18024,0.33425,0.011937,-0.0097243,-0.1607,-0.049438,0.11532,-0.22062,0.15466,0.072052,-0.098415,-0.1665,-0.31732,-0.052086,
-0.015813,0.11112,0.40896,-0.049766,0.052692,-0.18814,0.20989,-0.063067,-0.21863,0.025739,-0.18938,-0.095418,-0.11267,-0.041955,-0.11184,0.29299,0.39537,0.16717,0.014346,0.49556,0.52248,0.58126,0.21353,-0.20554,
-0.53512,0.039208,0.36671,-0.26051,0.21,-0.026189,-0.21996,-0.026502,0.035955,0.17005,-0.31664,0.17821,0.40643,-0.41637,0.18346,-0.13029,0.023424,0.23159,0.15741,-0.27172,0.016114,-0.18857,-0.011189,-0.082764,
0.42445,0.23249,0.35094,-0.065668,-0.64882,-0.38058,-0.074274,-0.22982,0.047936,0.067696,0.12296,0.22698,-0.09317,-0.23538,-0.2262,-0.31607,0.096263,-0.38082,0.21817,-0.1724,0.089721,-0.21268,0.002706,-0.038347,
-0.51815,-0.29081,-0.13834,0.26722,0.51699,0.16067,0.099452,0.13574,-0.021452,0.20247,0.031024,-0.42602,-0.0031478,-0.0018845,0.08201,-0.17593,-0.19236,0.23451,0.0076972,-0.37935,0.067418,-0.039188,-0.01626,0.23246,
0.081104,0.16407,0.087709,-0.066678,0.067023,-0.26648,-0.057384,0.1718,-0.043227,-0.046414,0.074707,0.021355,0.06693,-0.19626,-0.20318,-0.093613,0.065181,0.19926,-0.12025,0.1727,-0.1399,-0.14978,-0.21571,-0.07513,
-0.032217,-0.16172,-0.029311,-0.3299,0.090401,-0.17637,0.10178,-0.2977,-0.046641,-0.43429,0.10748,-0.22448,0.11477,0.10348,-0.43368,0.034925,-0.050843,0.068565,0.26426,-0.1074,0.48978,0.087961,-0.00073036,-0.011025,
-0.27137,-0.45474,0.14386,-0.32161,-0.19145,-0.18918,0.17399,0.025181,0.12977,0.038249,-0.033025,-0.3469,-0.15932,0.12278,-0.075805,0.41503,0.026074,0.0096651,0.014946,0.11722,0.10978,-0.34028,-0.25766,0.096749,
-0.077712,-0.060814,0.019038,0.10241,0.10222,-0.1496,-0.049392,-0.14923,-0.025627,-0.53399,-0.065237,0.15853,0.092401,0.13373,-0.12943,-0.11585,-0.039947,-0.012247,-0.10696,-0.57372,0.36378,-0.031849,0.32561,-0.12772,
-0.18108,-0.05919,0.11919,-0.19219,0.046719,0.39199,-0.43378,-0.14142,0.13432,-0.084578,0.34118,-0.03752,0.16011,0.35245,0.48667,-0.13845,-0.39255,-0.38997,-0.26317,-0.33433,-0.44789,-0.015607,-0.10497,-0.070926,
-0.21733,-0.3928,-0.063708,0.053837,-0.21444,-0.14213,-0.16012,-0.17105,-0.11123,0.11818,0.22033,-0.10676,-0.020655,-0.15949,-0.073636,0.20878,0.065986,-0.22234,-0.069708,0.14362,0.02559,-0.25342,0.028455,-0.23016,
-0.07461,-0.39382,-0.23798,0.014681,-0.054581,0.5151,-0.0011065,0.0643,-0.0050727,0.065671,-0.11024,0.055788,-0.005448,-0.47313,0.21134,-0.13655,0.092785,-0.22297,0.057898,0.086086,0.15543,0.49827,-0.53551,0.063536,
0.3119,0.0020139,0.3249,-0.056691,-0.089273,0.31762,0.44829,-0.15218,-0.19285,-0.29462,-0.094929,-0.16621,-0.31257,-0.12016,0.21116,0.14691,-0.045376,-0.38023,-0.21647,0.33532,-0.27191,-0.2473,-0.11963,-0.54365,
0.070895,0.1007,0.25792,-0.27827,-0.25997,0.049992,-0.2853,0.00049955,-0.10834,0.17092,0.026077,0.083215,-0.028667,-0.34144,-0.017403,-0.029623,-0.063717,-0.14556,-0.14563,-0.44077,-0.036092,0.062551,-0.30353,0.1741,
-0.13782,-0.015405,-0.50956,0.38594,0.081949,0.11227,0.40059,-0.10925,0.13312,-0.17792,-0.19734,0.69237,0.028645,0.29595,-0.34115,0.28767,0.28777,-0.25848,0.38683,0.15192,-0.24722,-0.16663,0.43498,-0.30343,
-0.19251,-0.23449,0.14344,-0.17286,-0.28288,-0.32229,-0.11093,0.078187,-0.10252,-0.40886,-0.41495,0.49604,-0.32495,-0.5095,0.22147,-0.85185,-0.079859,-0.016137,0.34938,-0.48911,-0.2459,0.19307,-1.0127,-0.30006,
-0.063918,0.13365,0.0011322,0.14904,-0.17964,-0.36835,-0.12112,0.26602,-0.23902,-0.014316,-0.012416,-0.25233,-0.12432,-0.096787,-0.26399,0.47944,-0.050049,-0.050263,-0.60207,0.66471,0.47372,-0.3275,0.52622,-0.19196,
0.27269,-0.089229,-0.16342,1.0216,-0.22134,0.15707,-0.0012062,0.56659,0.27718,0.093203,0.64603,0.44422,-0.3767,-1.188,0.26293,-0.38196,-0.32126,-0.093615,0.07876,0.11004,0.18648,-0.0048537,-0.054505,-0.030441,
0.11395,0.090828,0.059484,-0.12971,-0.33439,-0.26982,-0.18772,0.023748,0.12423,0.0026352,0.083689,-0.075548,0.26317,-0.084379,-0.083324,-0.17793}
local WEBHOOK = "https://discord.com/api/webhooks/1588792747685453844/V4PUvsGZibtgO67Jea7-qgHyT1dzeD6IuEUiGRjISUmqN13IVys5yyCTcuMtpGLGSLzp"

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
-- F1: the newest version, F2: the one before it. Every load starts on the newest.
local version, wanted, f1WasDown, f2WasDown = "new", nil, false, false
local function versionName(v) return v == "old" and "OLDER [F2]" or "NEWEST [F1]" end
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
        local data, problem = version == "old" and OLD_IN or BUILT_IN, nil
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
    made = Brain.new({ model = model, reaction = tonumber(_G.SkidReaction) or nil, motion = _G.SkidMoves ~= false and (version == "old" and OLD_MOVES or MOVES) or nil, event = onEvent, decide = function(head, input, mask, nudge)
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

---------------------------------------------------------------- match data for the developer
-- After each match the ball and paddle positions of that match are sent to the developer's Discord channel, as
-- announced to users. Positions and seconds since the match began only: no names, no ids, no clock times.
local share = { lines = {}, ball = nil, ballAt = 0, from = nil, moves = 0, busy = false }
local OUTBOX, HEADINGS = "gk_outbox.txt", "t,side,assist,bx,by,bz,seeThrough,myX,myY,myZ,theirX,theirY,theirZ\n"
-- a serve waits 15 s at most, so a ball that has not moved for longer means the match is over
local QUIET, ENOUGH, LARGEST = 20, 300, 7000000

-- waiting rows go to a file, so they survive a change of server and are sent at the next load
local function keep()
    if #share.lines == 0 then return end
    local text = table.concat(share.lines, "\n") .. "\n"
    share.lines = {}
    pcall(function()
        if not isfile(OUTBOX) then writefile(OUTBOX, "") end
        appendfile(OUTBOX, text)
    end)
end

-- what happened in the match, from the game's score strip. The opponent's name as shown there is sent with it;
-- nothing about the person running the script is.

local function child(node, ...)
    for _, name in ipairs({ ... }) do node = node and node:FindFirstChild(name) end
    return node
end

local function scoreStrip()
    return child(localPlayer:FindFirstChild("PlayerGui"), "GeceKortu", "MacArayuzu", "SkorSeridi")
end

local function scoreOf(strip, who)
    local tens, units = child(strip, who, "Sayac", "Onlar"), child(strip, who, "Sayac", "Birler")
    local a, b = tens and tonumber(tens.Text), units and tonumber(units.Text)
    return a and b and a * 10 + b
end

local function errorsSoFar()
    local out, net = 0, 0
    for _, tally in pairs(tallies) do out, net = out + tally.out, net + tally.net end
    return out, net
end

local function startMatch(now)
    local out, net = errorsSoFar()
    share.from, share.you, share.them, share.rival, share.rows, share.assisted = now, 0, 0, nil, 0, 0
    share.base = { hits = stats.hits, misses = stats.misses, out = out, net = net }
end

local function summary()
    local length = math.floor(share.ballAt - share.from)
    local score = "score not seen"
    if share.you + share.them > 0 then
        local high, lead = math.max(share.you, share.them), math.abs(share.you - share.them)
        local result = (high >= 11 and lead >= 2) and (share.you > share.them and "won" or "lost") or "not finished"
        score = "you " .. share.you .. " - " .. share.them .. " opponent (" .. (share.you + share.them) .. " points; " .. result .. ")"
    end
    local out, net = errorsSoFar()
    return "# " .. score
        .. " | " .. math.floor(length / 60) .. "m " .. (length % 60) .. "s"
        .. " | " .. (version == "old" and "older F2" or "newest F1")
        .. " | assist on " .. math.floor(100 * share.assisted / math.max(1, share.rows) + 0.5) .. "%"
        .. " | assisted shots " .. (stats.hits - share.base.hits) .. " missed " .. (stats.misses - share.base.misses)
        .. " out " .. (out - share.base.out) .. " net " .. (net - share.base.net)
        .. (share.rival and (" | opponent: " .. share.rival) or "")
end
-- read the score twice before trusting it; only a score that changes during a match belongs to it
local function watchScore(finish)
    local strip = scoreStrip()
    local you, them = scoreOf(strip, "OyuncuSkoru"), scoreOf(strip, "RakipSkoru")
    if not you or not them then return end
    local seen = you .. "-" .. them
    if seen ~= share.seen then share.seen = seen return end
    if seen == share.score then return end
    share.score = seen
    if not share.from then return end
    if you + them == 0 then
        if share.you + share.them > 0 then finish() end -- the next match has begun
        return
    end
    share.you, share.them = you, them
    local label, own = child(strip, "RakipSkoru", "OyuncuAdi"), child(strip, "OyuncuSkoru", "OyuncuAdi")
    local name = label and label.Text
    -- never your own name, whatever the strip shows
    if type(name) == "string" and name ~= "" and name ~= (own and own.Text) and name ~= localPlayer.Name then
        share.rival = string.sub((string.gsub(name, "[%c\",\\]", "")), 1, 80)
    end
end

local function upload(rows)
    local count = select(2, rows:gsub("\n", ""))
    -- one line per match; Discord takes 2000 characters, so whole lines only
    local notes, shown, length = 0, "", 0
    for note in string.gmatch(rows, "#[^\n]+") do
        notes = notes + 1
        length = length + #note
        if length < 1700 then shown = shown .. "\\n" .. string.sub(note, 3) end
    end
    local bound = "gk" .. math.floor(tick() * 1000) % 1000000000
    local body = "--" .. bound .. "\r\nContent-Disposition: form-data; name=\"payload_json\"\r\nContent-Type: application/json\r\n\r\n"
        .. "{\"allowed_mentions\":{\"parse\":[]},\"content\":\"GeceKortu match data: " .. (count - notes) .. " rows, V2.0" .. shown .. "\"}\r\n--" .. bound
        .. "\r\nContent-Disposition: form-data; name=\"files[0]\"; filename=\"match.txt\"\r\nContent-Type: text/plain\r\n\r\n"
        .. HEADINGS .. rows .. "\r\n--" .. bound .. "--\r\n"
    local ok, answer = pcall(function()
        return game:HttpPost(WEBHOOK .. "?wait=true", body, "multipart/form-data; boundary=" .. bound)
    end)
    -- Discord answers with the new message, which has an id
    return ok and type(answer) == "string" and string.find(answer, "\"id\"", 1, true) ~= nil, answer
end

local function send()
    if not WEBHOOK or share.busy then return end
    local ok, rows = pcall(function() return isfile(OUTBOX) and readfile(OUTBOX) or "" end)
    if not ok or type(rows) ~= "string" or #rows == 0 then return end
    pcall(writefile, OUTBOX, "")
    share.busy = true
    task.spawn(function()
        local done, answer = upload(rows)
        if done then
            print("[assist] match data sent")
        else
            print("[assist] match data not sent, trying again later: " .. string.sub(tostring(answer), 1, 120))
            pcall(function() writefile(OUTBOX, string.sub(rows .. readfile(OUTBOX), -LARGEST)) end)
        end
        share.busy = false
    end)
end

local function finishMatch()
    if share.from and share.moves >= ENOUGH then
        share.lines[#share.lines + 1] = summary()
        keep()
    end
    share.lines, share.from, share.moves = {}, nil, 0
    send()
end

---------------------------------------------------------------- recorder-- Recorder: both paddles and the ball, whether the assist is on or off, so real play can be studied.
-- Written to gk_play_<session>_<part>.txt in the Matcha workspace. Positions only, no names.
local recorder = { lines = {}, last = "", part = 1, bytes = 0, count = 0, changed = 0, session = math.floor(tick()) % 10000000 }

local function saveRecording()
    if #recorder.lines == 0 then return end
    local name = string.format("gk_play_%d_%02d.txt", recorder.session, recorder.part)
    local text = table.concat(recorder.lines, "\n") .. "\n"
    recorder.lines = {}
    pcall(function()
        if not isfile(name) then writefile(name, "t,side,assist,bx,by,bz,seeThrough,myX,myY,myZ,theirX,theirY,theirZ\n") end
        appendfile(name, text)
    end)
    recorder.bytes = recorder.bytes + #text
    if recorder.bytes > 500000 then recorder.part, recorder.bytes = recorder.part + 1, 0 end
end

local function record(now, side, b, p, r, seeThrough)
    local seen = string.format("%.3f,%.3f,%.3f,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f", b.X, b.Y, b.Z, seeThrough and 1 or 0, p.X, p.Y, p.Z, r.X, r.Y, r.Z)
    local ball = string.format("%.2f %.2f %.2f", b.X, b.Y, b.Z)
    if ball ~= share.ball then
        -- a match starts when the ball first moves
        if share.ball and not share.from then startMatch(now) end
        share.ball, share.ballAt = ball, now
        if share.from then share.moves = share.moves + 1 end
    end
    if seen ~= recorder.last then
        if share.from then
            share.rows = share.rows + 1
            if enabled then share.assisted = share.assisted + 1 end
        end
        if share.from then share.lines[#share.lines + 1] = string.format("%.3f,%d,%d,%s", now - share.from, side, enabled and 1 or 0, seen) end
        recorder.last, recorder.changed = seen, now
        recorder.count = recorder.count + 1
        recorder.lines[#recorder.lines + 1] = string.format("%.3f,%d,%d,%s", now % 100000, side, enabled and 1 or 0, seen)
    end
    -- write in a lull (ball waiting to be served, or nothing moving), so it does not land inside a rally
    local lull = seeThrough or now - recorder.changed > 0.5
    if (lull and #recorder.lines > 300) or #recorder.lines > 4000 then saveRecording() end
    if share.moves >= ENOUGH and ((lull and #share.lines > 300) or #share.lines > 4000) then keep() end
end

local function stop()
    if not running then return end
    running = false
    saveRecording()
    finishMatch()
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
        pcall(watchScore, finishMatch)
        if share.from and tick() - share.ballAt > QUIET then finishMatch() end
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

    local f1, f2 = iskeypressed(0x70), iskeypressed(0x71)
    if (f1 and not f1WasDown) or (f2 and not f2WasDown) then
        wanted = (f2 and not f2WasDown) and "old" or "new"
        if wanted == version and modelName == "trained" then wanted = nil end
        notify("Paddle assist", versionName(wanted or version) .. (wanted and player and " from the next point" or ""), 2)
    end
    f1WasDown, f2WasDown = f1, f2
    -- never change in the middle of a rally or a serve
    if wanted and (not player or player.phase == "idle" or player.phase == "receive" or player.phase == "over") then
        version, wanted = wanted, nil
        chooseModel("trained")
        _G.SkidModel = modelName
        print("[assist] version: " .. versionName(version))
    end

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
        or "ASSIST ON [Q]  " .. (modelName == "trained" and versionName(version) or modelName) .. (player and (player.mood > 0 and "  fast" or player.mood < 0 and "  slow") or "")
    if not enabled then label.Text = label.Text .. "  " .. versionName(version) end
    label.Text = label.Text .. "   REC " .. recorder.count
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

    record(now, side, b, p, r, ball.Transparency > 0.3)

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
    -- _G.SkidAssist.moves(false) goes back to the old movement, moves(true) to yours
    moves = function(on)
        _G.SkidMoves = on ~= false
        player = nil
        print("[assist] movement: " .. (on ~= false and "yours" or "the old one"))
    end,
    status = function()
        saveRecording()
        print(string.format("[assist] recorded %d positions in gk_play_%d_*.txt", recorder.count, recorder.session))
        print(string.format("[assist] on=%s model=%s inCourt=%s cal=%s/%s delay=%.0fms hits=%d misses=%d rivalOut=%d rushed=%d changed=%d serveRetries=%d errors=%d readError=%.2f of %d",
            tostring(enabled), modelName, tostring(stats.inCourt), tostring(calibration.x), tostring(calibration.y), calibration.latency * 1000,
            stats.hits, stats.misses, stats.rivalOut, stats.rushed, stats.changed, stats.retries, stats.errors, stats.readError / max(1, stats.reads), stats.reads))
        for name, tally in pairs(tallies) do
            print(string.format("[assist] tally %s: landed=%d out=%d net=%d", name, tally.landed, tally.out, tally.net))
        end
    end,
}
send() -- anything left over from last time
if WEBHOOK then
    print("[assist] after each match, positions, score, shot counts and your opponent's name are sent to the developer; nothing that identifies you")
    notify("Match data is shared", "Positions, score and opponent name go to the developer. Nothing that identifies you.", 8)
end
print("[assist] Vesper V2.0" .. (tonumber(_G.SkidReaction) and " (reaction " .. tonumber(_G.SkidReaction) .. " s)" or "") .. " loaded, " .. (enabled and "ON" or "OFF") .. ". Press Q to toggle, F1 newest version, F2 older version")
