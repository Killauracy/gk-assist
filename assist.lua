-- GeceKortu paddle assist v2 (place 98104790311419).
-- Q: toggle on/off. End: unload. Moves only your mouse; writes no game memory.

--@math-begin
local COURT = {
    -- read from client memory on this place build (rounded to 2 decimals by the executor)
    surface = 5, radius = 0.14, back = 11, halfLength = 9, halfWidth = 5, depth = 10,
    bounceY = 0.83, bounceXZ = 0.94, pointerDepthGain = 1.22,
    g = 32.7, -- measured from recorded spin-free flights
    spinAccel = 8.47, spinKick = 1.166, spinKeep = 0.72, -- Tennis.acceleration / Tennis.rebound
}
local BOUNCE_Y = COURT.surface + COURT.radius

local function clamp(v, lo, hi)
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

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
        if math.abs(det) > 1e-14 then
            accel = (n * (t2 * p2 - p1 * s3) - s1 * (s1 * p2 - p1 * s2) + p0 * (s1 * s3 - t2 * s2)) / det
        end
        accel = clamp(accel, lo, hi)
    end
    local r0, r1 = p0 - accel * s2, p1 - accel * s3
    local det = n * t2 - s1 * s1
    if math.abs(det) < 1e-12 then return nil end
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
    local arc = math.max(0, -s.ay - COURT.g)
    local spinX = clamp(s.ax / COURT.spinAccel, -1.4, 1.4)
    local keep = COURT.bounceXZ - clamp((math.abs(s.vz) / 1.1 - 21) / 9, 0, 1) * 0.16
    s.y = BOUNCE_Y
    s.vy = -s.vy * COURT.bounceY * (COURT.g / (COURT.g + arc)) ^ 0.78
    s.vx = s.vx * keep + spinX * COURT.spinKick
    s.vz = s.vz * keep
    s.ax = s.ax * COURT.spinKeep
    s.ay = -COURT.g
end

local function onTable(x, z, margin)
    return math.abs(x) <= COURT.halfWidth + margin and math.abs(z) <= COURT.halfLength + margin
end

-- Steps a copy of the state forward until visit() returns something.
local function simulate(state, visit)
    local s = {}
    for k, v in pairs(state) do s[k] = v end
    local step = 1 / 240
    for _ = 1, 384 do
        local bounced, out = false, false
        advance(s, step)
        if s.vy < 0 and s.y <= BOUNCE_Y and s.y > BOUNCE_Y + s.vy * step * 2 then
            if onTable(s.x, s.z, 0.25) then
                rebound(s)
                bounced = true
            else
                out = true
            end
        end
        local result = visit(s, bounced, out)
        if result ~= nil then return result end
    end
    return nil
end

-- Where to meet an incoming ball. side = +1 when your camera is at +z.
local function planContact(state, side, alreadyBounced)
    local bounced, bouncedAt = alreadyBounced, state.t - 1
    return simulate(state, function(s, bounce, out)
        if side * s.vz <= 0 then return { out = true } end
        if out and not bounced then return { out = true } end
        if bounce then
            if side * s.z > 0 then bounced, bouncedAt = true, s.t end
            return nil
        end
        if not bounced or s.t - bouncedAt < 0.05 then return nil end
        local depth = side * s.z
        -- meet it near the top of the bounce, early enough to leave room for the wind-up behind
        if depth >= 2 and (s.vy <= 0.5 or depth >= 10) then
            return { t = s.t, x = s.x, y = s.y, z = s.z }
        end
        return nil
    end)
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
        local s = {}
        for k, v in pairs(tr.prior) do s[k] = v end
        advance(s, last.t - s.t)
        s.x, s.y, s.z, s.t = last.x, last.y, last.z, last.t
        return s
    end
    if n < 4 or last.t - samples[1].t < 0.035 then return nil end
    local x, vx, ax = fitAxis(samples, "x", -COURT.spinAccel, COURT.spinAccel)
    local lo, hi = -75, -30
    if n < 7 then lo, hi = -COURT.g, -COURT.g end
    local y, vy, ay = fitAxis(samples, "y", lo, hi)
    local z, vz = fitAxis(samples, "z", 0, 0)
    if not (x and y and z) then return nil end
    return { t = last.t, x = x, y = y, z = z, vx = vx, vy = vy, vz = vz, ax = ax, ay = ay }
end

-- Feed one ball position. Returns "bounce", "turn", "jump" or nil.
local function track(tr, t, x, y, z, side)
    local samples = tr.samples
    local last = samples[#samples]
    local point = { t = t, x = x, y = y, z = z }
    if not last then samples[1] = point return nil end
    if last.x == x and last.y == y and last.z == z then
        if t - last.t > 0.12 then tr.samples, tr.prior = { point }, nil end
        return nil
    end
    local previous = samples[#samples - 1]
    local event = nil
    if math.abs(x - last.x) + math.abs(z - last.z) > 5 or t - last.t > 0.12 then
        event = "jump"
        tr.samples, tr.prior, tr.bouncedMine = { point }, nil, false
    elseif previous and (last.z - previous.z) * (z - last.z) < 0 then
        event = "turn"
        tr.samples, tr.prior, tr.bouncedMine = { last, point }, nil, false
    elseif previous and last.y < previous.y - 0.005 and y > last.y + 0.005 and last.y < BOUNCE_Y + 0.6 then
        event = "bounce"
        local before = fitState(tr)
        local prior = nil
        if before then
            prior = before
            for _ = 1, 24 do
                if prior.y <= BOUNCE_Y then break end
                advance(prior, 1 / 240)
            end
            rebound(prior)
        end
        if side * z > 0 and side * (z - last.z) > 0 then tr.bouncedMine = true end
        tr.samples, tr.prior = { point }, prior
        return event
    end
    local list = tr.samples
    list[#list + 1] = point
    while #list > 24 do table.remove(list, 1) end
    return event
end

-- Stroke: paddle units u (screen right) and d (toward the net).
local STROKE = { forward = 120, lead = 0.052, follow = 0.022, angle = 0.65 }

-- World x direction to aim at; chosen once per incoming ball so the swing never flips mid-way.
local function chooseAway(opponentX, ballX)
    if math.abs(opponentX) < 0.3 then return ballX > 0 and -1 or 1 end
    return opponentX > 0 and -1 or 1
end

-- Rally shot types. direct = seconds before contact when the stroke takes over from the approach;
-- settle = how long before that the paddle must already be still.
local SHOTS = {
    drive = { weight = 0.45, direct = STROKE.lead, follow = STROKE.follow, settle = 0 },
    cross = { weight = 0.25, direct = STROKE.lead, follow = STROKE.follow, settle = 0 }, -- drive to the other side
    drop = { weight = 0.15, direct = 0.1, follow = 0.05, settle = 0, forward = 4, sideways = 1.2 },
    -- curve is the game's hook gesture: push forward, then sweep sideways through the ball
    curve = { weight = 0.15, direct = 0.146, follow = 0.03, settle = 0.14, sweepAt = 0.056, sweep = 32, push = 18 },
    -- never picked at random: used when a ball arrives too fast for a backswing
    block = { weight = 0, direct = 0.06, follow = 0.02, settle = 0, forward = 30, sideways = 6 },
}
local HURRY = { time = 0.25, speed = 90 } -- seconds to contact that call for a block; paddle speed getting there

-- The drawn paddle trails a fast move, so while moving fast trust the commands already sent;
-- line up with the screen again only once things are calm.
local function syncHand(hand, estU, estD, now)
    if not hand.u then
        hand.u, hand.d, hand.vu, hand.vd = estU, estD, 0, 0
    elseif now - (hand.fastAt or -1) > 0.08 then
        if math.abs(estU - hand.u) > 4 or math.abs(estD - hand.d) > 4 then
            hand.u, hand.d, hand.vu, hand.vd = estU, estD, 0, 0
        else
            hand.u = hand.u + (estU - hand.u) * 0.2
            hand.d = hand.d + (estD - hand.d) * 0.2
        end
    end
end
local SHOT_ORDER = { "drive", "cross", "drop", "curve" }

local function planShot(kind, contact, side, away, now)
    if kind == "curve" and contact.y > 6.9 then kind = "drive" end -- the game ignores the gesture on high balls
    if kind == "drop" and math.abs(contact.x) > 4.5 then kind = "drive" end -- a soft ball from that wide stays wide
    local shot = SHOTS[kind]
    local plan = {
        kind = kind, at = now + (contact.t - now), u = side * contact.x,
        d = clamp(COURT.back - side * contact.z, -3, COURT.depth - 2.2),
        direct = shot.direct, follow = shot.follow, settle = shot.settle,
    }
    local direction = kind == "cross" and -away or away
    -- aiming further out from a ball that is already wide sends it past the sideline
    if contact.x * direction > 2.5 then direction = -direction end
    if kind == "curve" then
        plan.sweepU = -away * side
    elseif kind == "drop" then
        plan.vu, plan.vd = side * direction * shot.sideways, shot.forward
    elseif kind == "block" then
        -- straight back, angled inward only when the ball is wide
        local inward = math.abs(contact.x) > 3 and (contact.x > 0 and -1 or 1) or 0
        plan.vu, plan.vd = side * inward * shot.sideways, shot.forward
    else
        plan.vu = side * direction * STROKE.forward / COURT.pointerDepthGain * math.tan(STROKE.angle)
        plan.vd = STROKE.forward
    end
    return plan
end

local function strokePoint(plan, t)
    local offset = clamp(t - plan.at, -plan.direct, plan.follow)
    if plan.kind == "curve" then
        local shot = SHOTS.curve
        if offset < -shot.sweepAt then
            return plan.u - plan.sweepU * shot.sweep * shot.sweepAt, plan.d + (offset + shot.sweepAt) * shot.push
        end
        return plan.u + plan.sweepU * shot.sweep * offset, plan.d
    end
    return plan.u + plan.vu * offset, plan.d + plan.vd * offset
end

local function approachOmega(plan, left)
    return clamp(6 / math.max(0.05, left - plan.direct - plan.settle), 10, 34)
end

local function badShots(tally)
    return tally.out + tally.net + tally.miss
end

-- Weighted pick; a type that keeps failing is dropped (the plain drive always stays).
local function pickShot(tallies, roll)
    local weights, total = {}, 0
    for _, kind in ipairs(SHOT_ORDER) do
        local tally = tallies[kind]
        local bad = badShots(tally)
        local failing = kind ~= "drive" and bad >= 2 and bad > 0.25 * (bad + tally.landed)
        weights[kind] = failing and 0 or SHOTS[kind].weight
        total = total + weights[kind]
    end
    local mark = roll * total
    for _, kind in ipairs(SHOT_ORDER) do
        mark = mark - weights[kind]
        if mark < 0 then return kind end
    end
    return "drive"
end

-- Where one of your shots came down, from the three latest ball positions. nil while still in the air.
-- side*z < 0 is the opponent's half.
local function judgeLanding(side, a, b, c)
    local low = c.y < COURT.surface
    local bounced = b.y < BOUNCE_Y + 0.45 and b.y <= a.y and b.y < c.y
    if not (low or bounced) then
        if side * (c.z - b.z) > 0.01 and side * (b.z - a.z) <= 0 then
            if side * b.z < -1.5 then return "lost", b end -- opponent hit it before the bounce
            return "net", b
        end
        return nil
    end
    local point = bounced and b or c
    if side * point.z >= 0 then return "net", point end
    local onIt = math.abs(point.x) <= COURT.halfWidth + 0.15 and math.abs(point.z) <= COURT.halfLength + 0.15
    if bounced and onIt then return "landed", point end
    return "out", point
end

-- Serve: the ball waits at z = 8.5 on the server's side and follows the paddle sideways until d passes 1.8.
local SERVE = { angle = 0.3, startD = -0.5, endD = 5.5, z = 8.5, y = 5.94 }
-- forward speed sets the serve length
local SERVE_STYLES = { { name = "serve-short", forward = 14 }, { name = "serve-medium", forward = 32 }, { name = "serve-long", forward = 70 } }

local function isServeSpot(side, y, z)
    return math.abs(side * z - SERVE.z) < 0.15 and math.abs(y - SERVE.y) < 0.15
end

local function servePoint(u0, vu, forward, elapsed)
    local t = clamp(elapsed, 0, (SERVE.endD - SERVE.startD) / forward)
    return u0 + vu * t, SERVE.startD + forward * t
end

-- Critically damped spring: accelerates and settles like a hand instead of snapping.
local function spring(pos, vel, goal, omega, maxSpeed, dt)
    local accel = omega * omega * (goal - pos) - 2 * omega * vel
    vel = clamp(vel + accel * dt, -maxSpeed, maxSpeed)
    return pos + vel * dt, vel
end
--@math-end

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
    keyToggle = 0x51, keyUnload = 0x23,
    reaction = 0.04, maxSpeed = 40, wobble = 0.12, calibrationPixels = 40,
}

local Players = game:GetService("Players")
local RunService = game:GetService("RunService")
local workspaceRef = game:GetService("Workspace")
local localPlayer = Players.LocalPlayer

local scene = { sensitivity = 100 }
local running, enabled, keyWasDown, connection = true, _G.SkidEnabled == true, false, nil
local tracker = newTracker()
local hand = { vu = 0, vd = 0 }
local pending, remainderX, remainderY = {}, 0, 0
local rally = { incoming = false, reactAt = 0, plan = nil, planAt = 0, done = false, wobble = 0, hitAt = nil }
local stats = { hits = 0, misses = 0, out = 0, errors = 0, speeds = {}, dumps = 0, inCourt = false }
local tallies = _G.SkidTallies or {}
_G.SkidTallies = tallies
for _, name in ipairs({ "drive", "cross", "drop", "curve", "block", "serve-short", "serve-medium", "serve-long" }) do
    tallies[name] = tallies[name] or { landed = 0, out = 0, net = 0, miss = 0 }
end
local flight = nil -- your shot currently in the air
local frames = {}
local serve = { phase = nil, at = 0, u0 = 0, vu = 0, tries = 0, served = 0, failed = 0 }
local calibration = _G.SkidCalibration or { x = nil, y = nil, latency = 0.02 }
local probe = { phase = 1, at = 0, u = 0, d = 0, lastU = 0, lastD = 0, steadyAt = 0, seenAt = nil, attempts = 0 }

local label = Drawing.new("Text")
label.Size = 20
label.Center = true
label.Outline = true
label.Position = Vector2.new(960, 60)
label.Visible = false

local function stop()
    if not running then return end
    running = false
    if connection then connection:Disconnect() end
    label:Remove()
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

-- send paddle movement (units) through the mouse
local function move(du, dd, k, now)
    local exactX = du / (k * (calibration.x or 1)) + remainderX
    local exactY = -dd / (k * COURT.pointerDepthGain * (calibration.y or 1)) + remainderY
    local px = exactX >= 0 and math.floor(exactX) or math.ceil(exactX)
    local py = exactY >= 0 and math.floor(exactY) or math.ceil(exactY)
    remainderX, remainderY = exactX - px, exactY - py
    if px ~= 0 or py ~= 0 then
        mousemoverel(px, py)
        rally.sentU = (rally.sentU or 0) + px * k
        rally.sentD = (rally.sentD or 0) - py * k * COURT.pointerDepthGain
        pending[#pending + 1] = {
            t = now,
            du = px * k * (calibration.x or 1),
            dd = -py * k * COURT.pointerDepthGain * (calibration.y or 1),
        }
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
        if math.abs(u - p.lastU) > 0.02 or math.abs(d - p.lastD) > 0.02 then p.lastU, p.lastD, p.steadyAt = u, d, now end
        if not quiet or now - p.steadyAt < 0.3 then return end
        p.u, p.d, p.at, p.seenAt = u, d, now, nil
        mousemoverel(steps[p.phase][1], steps[p.phase][2])
        return
    end
    if not p.seenAt and (math.abs(u - p.u) > 0.05 or math.abs(d - p.d) > 0.05) then p.seenAt = now end
    if now - p.at < 0.15 then return end
    local horizontal = p.phase <= 2
    local moved = horizontal and (u - p.u) or (d - p.d)
    local sign = (p.phase == 1 or p.phase == 3) and 1 or -1
    local expected = px * k * (horizontal and 1 or COURT.pointerDepthGain)
    local scale = sign * moved / expected
    local started = p.at
    p.at, p.steadyAt = 0, now
    -- the return nudge of each axis must agree with the outward one, or your hand moved the mouse
    local partner = (p.phase == 2 and p[1]) or (p.phase == 4 and p[3]) or nil
    local agrees = not partner or math.abs(scale - partner) < 0.08 * partner
    if p.phase == 4 and agrees then
        local xScale = (p[1] + p[2]) / 2
        agrees = math.abs((p[3] + scale) / 2 - xScale) < 0.2 * xScale
        if not agrees then p.phase = 1 end
    end
    if scale > 0.1 and scale < 4 and agrees then
        p[p.phase] = scale
        if p.seenAt then calibration.latency = clamp(p.seenAt - started, 0.005, 0.05) end
        p.phase = p.phase + 1
    else
        p.attempts = p.attempts + 1
        print(string.format("[assist] calibration step %d rejected (%.3f)", p.phase, scale))
        p.phase = horizontal and 1 or 3
    end
    if p.phase == 5 then
        calibration.x, calibration.y = (p[1] + p[2]) / 2, (p[3] + p[4]) / 2
        _G.SkidCalibration = calibration
        print(string.format("[assist] calibrated x=%.3f y=%.3f delay=%.0fms", calibration.x, calibration.y, calibration.latency * 1000))
        notify("Paddle assist", "Calibrated", 3)
    end
end

local function dumpMiss()
    if stats.dumps >= 12 then return end
    stats.dumps = stats.dumps + 1
    writefile("gk_miss_" .. stats.dumps .. ".txt", "t,bx,by,bz,u,d,goalU,goalD,on\n" .. table.concat(frames, "\n"))
end

-- real paddle travel divided by pixels sent, per swing: should match the calibration
local function measuredScale(u, d)
    local x, y = "-", "-"
    if math.abs(rally.sentU or 0) > 4 then x = string.format("%.3f", (u - rally.u0) / rally.sentU) end
    if math.abs(rally.sentD or 0) > 4 then y = string.format("%.3f", (d - rally.d0) / rally.sentD) end
    return "scale x=" .. x .. " y=" .. y
end

local function finish(result, detail)
    rally.done = true
    if result == "HIT" then stats.hits = stats.hits + 1
    elseif result == "MISS" then
        stats.misses = stats.misses + 1
        dumpMiss()
        local kind = rally.plan and rally.plan.kind or rally.kind
        if enabled and kind and tallies[kind] then tallies[kind].miss = tallies[kind].miss + 1 end
    else stats.out = stats.out + 1 end
    print(string.format("[assist] %s on=%s %s | hits=%d misses=%d out=%d", result, tostring(enabled), detail, stats.hits, stats.misses, stats.out))
end

local function step(dt)
    if iskeypressed(CONFIG.keyUnload) then stop() return end
    local ball, camera = scene.ball, scene.camera
    if not ball or not camera or not isrbxactive() then label.Visible = false return end

    local down = iskeypressed(CONFIG.keyToggle)
    if down and not keyWasDown then
        enabled = not enabled
        _G.SkidEnabled = enabled
        hand.u = nil
        probe.attempts, probe.at = 0, 0
        notify("Paddle assist", enabled and "ON" or "OFF", 2)
        print("[assist] toggled " .. (enabled and "ON" or "OFF"))
    end
    keyWasDown = down

    local camPos = camera.Position
    local depthZ = math.abs(camPos.Z)
    stats.inCourt = math.abs(camPos.X) < 0.5 and depthZ > 23 and depthZ < 30 and camPos.Y > 10.5 and camPos.Y < 16
    label.Visible = stats.inCourt
    if not stats.inCourt then tracker = newTracker() rally.incoming = false return end
    local view = camera.ViewportSize
    label.Position = Vector2.new(view.X * 0.5, 60)
    label.Text = enabled and (calibration.x and "ASSIST ON [Q]" or "ASSIST ON - calibrating") or "ASSIST OFF [Q]"
    label.Color = enabled and Color3.fromRGB(90, 255, 120) or Color3.fromRGB(255, 110, 110)

    local side = camPos.Z > 0 and 1 or -1
    local paddle = side == 1 and scene.paddleA or scene.paddleB
    local rival = side == 1 and scene.paddleB or scene.paddleA
    if not paddle or not rival then return end

    local now = tick()
    local b, p = ball.Position, paddle.Position
    local u, d = side * p.X, COURT.back - side * p.Z
    local k = 11.3 / math.max(1, math.min(view.X * 0.62, view.Y * 0.58)) * scene.sensitivity / 100

    local event = track(tracker, now, b.X, b.Y, b.Z, side)
    local last = tracker.samples[#tracker.samples]
    local previous = tracker.samples[#tracker.samples - 1]
    local toward = previous and side * (last.z - previous.z) > 0.01
    local still = not previous or now - last.t > 0.1

    if event == "turn" and rally.incoming and not rally.done and not toward and math.abs(b.Z - p.Z) < 4 then
        finish("HIT", string.format("contact gap x=%.2f z=%.2f y=%.2f %s", math.abs(b.X - p.X), math.abs(b.Z - p.Z), b.Y, measuredScale(u, d)))
        if enabled then
            flight = { kind = rally.plan and rally.plan.kind or rally.kind or "drive", start = now, points = {}, from = b.X }
        end
    end

    -- follow your shot until it comes down
    if flight then
        local points = flight.points
        local newest = points[#points]
        if not newest or newest.x ~= b.X or newest.y ~= b.Y or newest.z ~= b.Z then
            points[#points + 1] = { t = now, x = b.X, y = b.Y, z = b.Z }
        end
        local count = #points
        local verdict, spot = nil, nil
        if count >= 2 and math.abs(points[count].z - points[count - 1].z) > 6 or now - flight.start > 3 then
            verdict = "lost"
        elseif count >= 3 then
            verdict, spot = judgeLanding(side, points[count - 2], points[count - 1], points[count])
            -- a serve bounces on your own half first
            if verdict == "net" and flight.kind:sub(1, 5) == "serve" and not flight.ownBounce and spot.y < BOUNCE_Y + 0.45 then
                flight.ownBounce, verdict = true, nil
                flight.points = { points[count - 1], points[count] }
            end
        end
        if verdict then
            local tally = tallies[flight.kind]
            if verdict ~= "lost" then tally[verdict] = tally[verdict] + 1 end
            local curve, speed = 0, 0
            if count >= 7 then
                local before = {}
                for i = 1, count - 1 do before[i] = points[i] end
                local _, vx, ax = fitAxis(before, "x", -25, 25)
                curve = ax or 0
            end
            if count >= 4 then
                local a, c = points[1], points[4]
                speed = math.sqrt((c.x - a.x) ^ 2 + (c.y - a.y) ^ 2 + (c.z - a.z) ^ 2) / math.max(0.001, c.t - a.t)
            end
            print(string.format("[assist] SHOT %s %s from=%.1f x=%.1f depth=%.1f curve=%.1f speed=%.0f time=%.2f", flight.kind, verdict,
                flight.from or 0, spot and spot.x or 0, spot and math.abs(spot.z) or 0, curve, speed, now - flight.start))
            if verdict == "out" or verdict == "net" then stats.badAt = now end
            flight = nil
        end
    end

    if toward and not rally.incoming then
        rally.incoming, rally.done, rally.plan, rally.away = true, false, nil, nil
        rally.u0, rally.d0, rally.sentU, rally.sentD = u, d, 0, 0
        rally.reactAt = now + CONFIG.reaction
        rally.kind = pickShot(tallies, math.random())
        rally.wobble = (math.random() - 0.5) * 2 * CONFIG.wobble
    elseif not toward and not still then
        rally.incoming, rally.plan = false, nil
    end

    if rally.incoming and not rally.done then
        if tracker.bouncedMine and (side * (b.Z - p.Z) > 4 or b.Y < COURT.surface - 1) then
            -- a missed ball still rolling around is not a second miss
            if now - (stats.missAt or -10) < 1.5 then rally.done = true return end
            stats.missAt = now
            finish("MISS",string.format("ball x=%.2f y=%.2f paddle x=%.2f %s", b.X, b.Y, p.X, measuredScale(u, d)))
        elseif not tracker.bouncedMine and b.Y < COURT.surface - 1 then
            -- your own out ball rolling back is not the opponent's
            if stats.badAt and now - stats.badAt < 2 then rally.done = true
            else finish("OUT", "opponent's ball missed the table") end
        end
    end

    frames[#frames + 1] = string.format("%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%s", now % 1000, b.X, b.Y, b.Z, u, d,
        hand.goalU or 0, hand.goalD or 0, tostring(enabled))
    if #frames > 240 then table.remove(frames, 1) end

    if not calibration.x then
        if enabled then calibrate(now, u, d, k, not rally.incoming or still) end
        return
    end
    if not enabled then hand.u = nil pending = {} serve.phase = nil return end

    local estU, estD = estimate(u, d, now)
    syncHand(hand, estU, estD, now)

    local goalU, goalD, omega = nil, nil, 9
    local striking = false

    -- ball is drawn see-through while it waits to be served
    local myServe = isServeSpot(side, b.Y, b.Z) and ball.Transparency > 0.3
    if serve.phase and not myServe and serve.phase ~= "swing" then
        if serve.phase == "check" then
            serve.served = serve.served + 1
            print(string.format("[assist] SERVED on try %d", serve.tries))
            flight = flight or { kind = serve.style.name, start = now, points = {} }
        else
            print(string.format("[assist] serve cancelled while %s: ball y=%.2f z=%.2f transparency=%.2f, %.2fs before swing, paddle d=%.2f",
                serve.phase, b.Y, side * b.Z, ball.Transparency, serve.at - now, estD))
        end
        serve.phase = nil
    end
    if myServe and not serve.phase then
        serve.phase, serve.at, serve.tries = "aim", now + 0.9 + math.random() * 0.8, 0
        serve.u0 = (math.random() - 0.5) * 4
        -- mostly away from the opponent, sometimes back at them
        local away = chooseAway(rival.Position.X, side * serve.u0) * (math.random() < 0.3 and -1 or 1)
        serve.style = SERVE_STYLES[math.random(1, #SERVE_STYLES)]
        local styleTally = tallies[serve.style.name]
        if badShots(styleTally) >= 2 and badShots(styleTally) > styleTally.landed then serve.style = SERVE_STYLES[3] end
        serve.vu = side * away * serve.style.forward / COURT.pointerDepthGain * math.tan(SERVE.angle)
        print("[assist] my serve: " .. serve.style.name)
    end

    if serve.phase then
        rally.incoming, rally.plan = false, nil
        if serve.phase == "aim" then
            goalU, goalD, omega = serve.u0, SERVE.startD, 12
            if now >= serve.at and math.abs(estU - serve.u0) < 0.3 and math.abs(estD - SERVE.startD) < 0.3 then
                serve.phase, serve.at, serve.tries = "swing", now, serve.tries + 1
                serve.u0 = estU
            end
        end
        if serve.phase == "swing" then
            goalU, goalD = servePoint(serve.u0, serve.vu, serve.style.forward, now - serve.at)
            striking = true
            -- start following the serve the moment the ball leaves its spot
            if not myServe and not flight then flight = { kind = serve.style.name, start = now, points = {} } end
            if now - serve.at >= (SERVE.endD - SERVE.startD) / serve.style.forward then
                serve.phase, serve.at = "check", now
            end
        elseif serve.phase == "check" and now - serve.at > 0.7 then
            print(string.format("[assist] serve try %d did not launch", serve.tries))
            if serve.tries < 4 then
                serve.phase, serve.at = "aim", now + 0.4
            else
                serve.phase, serve.failed = "gaveup", serve.failed + 1
                print("[assist] serve gave up, serve by hand")
                notify("Paddle assist", "Serve by hand", 3)
            end
        end
    elseif rally.incoming and not rally.done and now >= rally.reactAt then
        local state = fitState(tracker)
        local plan = rally.plan
        -- keep refining until just before contact
        if state and (not plan or plan.at - now > 0.025) then
            local contact = planContact(state, side, tracker.bouncedMine)
            if contact and contact.out then
                rally.plan = nil
                local bx = side * b.X
                if math.abs(estU - bx) < 3 then goalU, goalD = bx + (bx > 0 and -4 or 4), estD end
            elseif contact then
                rally.away = rally.away or chooseAway(rival.Position.X, b.X)
                local kind = rally.plan and rally.plan.kind or rally.kind
                rally.plan = planShot(kind, contact, side, rally.away, now)
                if not plan and rally.plan.at - now < HURRY.time then
                    -- too fast for a backswing
                    rally.plan = planShot("block", contact, side, rally.away, now)
                elseif not plan and kind == "curve" and rally.plan.at - now < rally.plan.direct + 0.1 then
                    -- no time left to set up a curve: play the drive instead
                    rally.plan = planShot("drive", contact, side, rally.away, now)
                end
            end
        end
        plan = rally.plan
        if plan then
            local arrive = now + calibration.latency
            local left = plan.at - arrive
            if left <= plan.direct then
                goalU, goalD = strokePoint(plan, arrive)
                striking = true
            else
                goalU, goalD = strokePoint(plan, plan.at - plan.direct)
                if plan.kind == "block" then
                    -- go straight there, no easing
                    local reach = HURRY.speed * math.min(dt, 0.033)
                    goalU = hand.u + clamp(goalU - hand.u, -reach, reach)
                    goalD = hand.d + clamp(goalD - hand.d, -reach, reach)
                    striking = true
                else
                    goalU = goalU + rally.wobble * clamp(left - 0.3, 0, 0.3) / 0.3
                    omega = approachOmega(plan, left)
                end
            end
            if left < -0.08 then goalU, goalD = nil, nil end
        end
    elseif not rally.incoming and not still and b.Y > COURT.surface - 0.5 then
        goalU, goalD, omega = hand.u * 0.4, 0.3, 5
    end

    hand.goalU, hand.goalD = goalU, goalD
    if not goalU then hand.vu, hand.vd = 0, 0 return end

    local nextU, nextD
    local h = math.min(dt, 0.033)
    if striking then
        nextU, nextD = goalU, goalD
        hand.vu, hand.vd = 0, 0
    else
        nextU, hand.vu = spring(hand.u, hand.vu, goalU, omega, CONFIG.maxSpeed, h)
        nextD, hand.vd = spring(hand.d, hand.vd, goalD, omega, CONFIG.maxSpeed, h)
    end
    if math.abs(nextU - hand.u) + math.abs(nextD - hand.d) > 15 * h then hand.fastAt = now end
    move(nextU - hand.u, nextD - hand.d, k, now)
    hand.u, hand.d = nextU, nextD
end

connection = RunService.RenderStepped:Connect(function(dt)
    if not running then return end
    local ok, err = pcall(step, dt)
    if not ok then
        stats.errors = stats.errors + 1
        if stats.errors <= 3 then print("[assist] error:", tostring(err)) end
        if stats.errors >= 30 then stop() end
    end
end)

_G.SkidAssist = {
    stop = stop,
    status = function()
        print(string.format("[assist] on=%s inCourt=%s cal=%s/%s delay=%.0fms hits=%d misses=%d out=%d errors=%d",
            tostring(enabled), tostring(stats.inCourt), tostring(calibration.x), tostring(calibration.y),
            calibration.latency * 1000, stats.hits, stats.misses, stats.out, stats.errors))
        print(string.format("[assist] serves=%d failed=%d phase=%s", serve.served, serve.failed, tostring(serve.phase)))
        for name, tally in pairs(tallies) do
            print(string.format("[assist] tally %s: landed=%d out=%d net=%d miss=%d", name, tally.landed, tally.out, tally.net, tally.miss))
        end
    end,
}
print("[assist] v2 loaded, " .. (enabled and "ON" or "OFF") .. ". Press Q to toggle")
