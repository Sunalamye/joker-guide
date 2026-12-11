-- Headless stand-in for the game's engine, used to run the game's OWN Lua files (scoring, poker hands,
-- joker effects) on test positions. No game code is in this file or in this repository: the game files are
-- read at run time from SRC, which must point at the Lua sources of a purchased copy (Balatro 1.0.1o).
-- Everything here only stubs out drawing, sound, animation and saving so the game logic can run headless.

local noop = function() end
-- a value that accepts any field access, assignment and call
local function deep_stub()
  local t = {}
  return setmetatable(t, { __index = function(tt, k) local v = deep_stub(); rawset(tt, k, v); return v end,
    __call = function() return deep_stub() end })
end
DEEP_STUB = deep_stub

-- ---------------------------------------------------------------- engine stubs
love = setmetatable({}, { __index = function() return setmetatable({}, { __index = function() return noop end }) end })
package.path = SRC .. "/?.lua;" .. package.path
dofile(SRC .. "/engine/object.lua")

Node = Object:extend()
function Node:init() end
Moveable = Node:extend()
function Moveable:init() end
Sprite = Moveable:extend()
UIBox = Moveable:extend()
Particles = Moveable:extend()

-- events run at once; 'ease' events jump to their target value
Event = function(cfg) return cfg or {} end
local function run_event(e)
  if e.trigger == 'ease' and e.ref_table and e.ref_value then
    local v = e.ease_to
    if e.func then v = e.func(v) end
    e.ref_table[e.ref_value] = v
    return
  end
  if e.func then
    local ok = e.func()
    local guard = 0
    while ok == false and guard < 3 do ok = e.func(); guard = guard + 1 end
  end
end

-- ---------------------------------------------------------------- game files
dofile(SRC .. "/game.lua")
dofile(SRC .. "/functions/misc_functions.lua")
dofile(SRC .. "/globals.lua")
dofile(SRC .. "/functions/common_events.lua")
dofile(SRC .. "/functions/state_events.lua")
dofile(SRC .. "/card.lua")
dofile(SRC .. "/blind.lua")
dofile(SRC .. "/back.lua")

-- UI / sound / animation stubs (after the game files so they win)
for _, name in ipairs({ "stop_use", "draw_card",
  'play_sound', 'update_hand_text', 'card_eval_status_text', 'play_area_status_text', 'highlight_card',
  'check_for_unlock', 'check_and_set_high_score', 'inc_career_stat', 'juice_card_until', 'delay',
  'set_hand_usage', 'discover_card', 'unlock_card', 'attention_text', 'save_run', 'add_round_eval_row',
  'ease_colour', 'ease_background_colour',
}) do _G[name] = noop end
-- the status-text helper is also where the game announces created playing cards (DNA) to the jokers
card_eval_status_text = function(card, kind, amt, percent, dir, extra)
  if extra and extra.playing_cards_created then playing_card_joker_effects(extra.playing_cards_created) end
end
localize = function(a) if type(a) == 'table' then return a.key or '' end return tostring(a) end
-- like the game, money changes land in a queued event (jokers in the same hand read dollars + dollar_buffer)
ease_dollars = function(mod)
  G.E_MANAGER:add_event({ func = function() G.GAME.dollars = G.GAME.dollars + (mod or 0); return true end })
end
ease_discard = function(mod) G.GAME.current_round.discards_left = G.GAME.current_round.discards_left + (mod or 0) end
ease_hands_played = function(mod) G.GAME.current_round.hands_left = G.GAME.current_round.hands_left + (mod or 0) end
for _, m in ipairs({ 'juice_up', 'set_sprites', 'start_dissolve', 'shatter', 'flip', 'start_materialize',
  'remove', 'hard_set_T', 'align', 'set_role', 'remove_from_deck', 'add_to_deck' }) do Card[m] = noop end

for _, m in ipairs({ 'set_text', 'alert_debuff', 'change_colour', 'wiggle', 'juice_up', 'set_sprite_pos' }) do Blind[m] = noop end
-- record the final chips and mult (the deck's final-scoring hook sees both, Plasma Deck changes them)
local back_trigger = Back.trigger_effect
function Back:trigger_effect(args)
  local a, b = back_trigger(self, args)
  if args and args.context == 'final_scoring_step' then
    LAST = { chips = a or args.chips, mult = b or args.mult }
  end
  return a, b
end

-- created consumables only need to exist (they take a slot); their identity does not matter here
create_card = function(_type)
  return setmetatable({ ability = { set = _type, name = _type, consumeable = {} }, T = { x = 0, y = 0, w = 1, h = 1 },
    config = { center = { name = _type } }, states = { visible = true, drag = {} }, children = {} }, { __index = Card })
end

-- ---------------------------------------------------------------- G
G.SETTINGS.profile = G.SETTINGS.profile or 1
G.FILES = G.FILES or {}
G.PROFILES = G.PROFILES or { [1] = {} }
G:init_item_prototypes()
-- like the game, events run after the code that queued them (so e.g. a joker removed by an event is still
-- there for the rest of the scoring loop)
G.E_MANAGER = { queue = {}, add_event = function(self, e) self.queue[#self.queue + 1] = e end, clear_queue = noop }
function flush_events()
  local guard = 0
  while #G.E_MANAGER.queue > 0 and guard < 10000 do
    local e = table.remove(G.E_MANAGER.queue, 1)
    run_event(e)
    guard = guard + 1
  end
end
G.ARGS = G.ARGS or {}
G.ARGS.spin = G.ARGS.spin or { real = 0, amount = 0, eased = 0 }
G.SETTINGS = G.SETTINGS or { reduced_motion = true, SOUND = { volume = 0 } }
G.SETTINGS.GAMESPEED = 1
G.ROOM = { jiggle = 0 }
G.CONTROLLER = setmetatable({ interrupt = {}, locks = {}, focused = {} }, { __index = function() return noop end })
G.STATES = G.STATES or {}

local function area(limit)
  return {
    cards = {}, highlighted = {}, config = { card_limit = limit },
    emplace = function(self, c) self.cards[#self.cards + 1] = c; c.area = self end,
    remove_card = function(self, c)
      for i, v in ipairs(self.cards) do if v == c then table.remove(self.cards, i); break end end
    end,
    unhighlight_all = noop, add_to_highlighted = noop, change_size = noop, shuffle = noop,
  }
end

function reset_world()
  G.E_MANAGER.queue = {}
  G.GAME = G:init_game_object()
  G.GAME.pseudorandom = { seed = 'ORACLE' }
  G.GAME.round_resets.ante = 1
  G.GAME.current_round.hands_left = 4
  G.GAME.current_round.discards_left = 3
  G.GAME.dollars = 0
  G.GAME.chips = 0
  G.jokers = area(5)
  G.hand = area(8)
  G.play = area(5)
  G.deck = area(52)
  G.discard = area(500)
  G.consumeables = area(2)
  G.playing_cards = {}
  G.GAME.blind = setmetatable({}, { __index = Blind })
  G.GAME.blind.children = { animatedSprite = setmetatable({}, { __index = function() return noop end }) }
  G.GAME.blind.config = {}
  G.GAME.blind.debuff = {}
  G.GAME.blind.name = ''
  G.GAME.blind.chips = 300
  G.GAME.selected_back = setmetatable({ name = 'Red Deck', effect = { config = {} } }, { __index = Back })
  G.HUD = deep_stub()
  G.HUD_blind = deep_stub()
end

-- ---------------------------------------------------------------- cards
local SUITS = { 'Spades', 'Diamonds', 'Hearts', 'Clubs' } -- engine suit ids 0..3
local VALUES = { [1] = 'Ace', [11] = 'Jack', [12] = 'Queen', [13] = 'King' }
local SUIT_LETTER = { Spades = 'S', Diamonds = 'D', Hearts = 'H', Clubs = 'C' }
local VALUE_LETTER = { Ace = 'A', King = 'K', Queen = 'Q', Jack = 'J', ['10'] = 'T' }

local uid = 0
local function blank_card(x)
  uid = uid + 1
  local c = setmetatable({ T = { x = x or 0, y = 0, w = 1, h = 1, r = 0 }, VT = {}, params = {}, config = { card = {} },
    states = { visible = true, drag = {}, hover = {}, collide = {}, click = {}, focus = {} },
    children = { center = { pinch = {} } }, unique_val = uid * 1e-6 }, { __index = Card })
  return c
end

-- copies (DNA) only need the same rank / suit / enhancement for scoring purposes
copy_card = function(other)
  local c = blank_card(0)
  c.base = {}; for k, v in pairs(other.base) do c.base[k] = v end
  c.ability = {}; for k, v in pairs(other.ability) do c.ability[k] = v end
  c.config = { center = other.config.center, card = other.config.card }
  c.edition = other.edition; c.seal = other.seal
  return c
end

-- spec: {rank=1..13, suit=0..3, enh='m_bonus'|nil, edition='foil'|'holo'|'polychrome'|nil, seal='Red'|nil, debuff=bool}
function make_card(spec, x)
  local c = blank_card(x)
  local v = VALUES[spec.rank] or tostring(spec.rank)
  local s = SUITS[spec.suit + 1]
  local key = SUIT_LETTER[s] .. '_' .. (VALUE_LETTER[v] or v)
  c:set_base(G.P_CARDS[key], true)
  c:set_ability(G.P_CENTERS[spec.enh or 'c_base'], true)
  if spec.edition then c.edition = nil; c:set_edition({ [spec.edition] = true }, true, true) end
  if spec.seal then c.seal = spec.seal end
  if spec.perma then c.ability.perma_bonus = spec.perma end
  c.debuff = spec.debuff and true or false
  c.playing_card = uid
  G.playing_cards[#G.playing_cards + 1] = c
  return c
end

function make_joker(spec, x)
  local c = blank_card(x)
  c:set_base(G.P_CARDS.empty or {}, true)
  c:set_ability(G.P_CENTERS[spec.key], true)
  if spec.edition then c:set_edition({ [spec.edition] = true }, true, true) end
  if spec.ability then for k, v in pairs(spec.ability) do c.ability[k] = v end end
  if spec.extra then
    if type(c.ability.extra) == 'table' then for k, v in pairs(spec.extra) do c.ability.extra[k] = v end
    else c.ability.extra = spec.extra end
  end
  c.debuff = spec.debuff and true or false
  c:set_cost()
  return c
end

-- The game recomputes some joker values every frame (Card:update). Headless there are no frames, so do the
-- same counting here before scoring.
function refresh_live_values()
  for _, j in ipairs(G.jokers.cards) do
    local a, name = j.ability, j.ability.name
    local function count(pred) local n = 0; for _, c in ipairs(G.playing_cards) do if pred(c) then n = n + 1 end end; return n end
    if name == 'Throwback' then a.x_mult = 1 + (G.GAME.skips or 0) * a.extra end
    if name == "Driver's License" then a.driver_tally = count(function(c) return c.config.center.name ~= 'Default Base' end) end
    if name == 'Steel Joker' then a.steel_tally = count(function(c) return c.config.center.name == 'Steel Card' end) end
    if name == 'Stone Joker' then a.stone_tally = count(function(c) return c.config.center.name == 'Stone Card' end) end
    if name == 'Cloud 9' then a.nine_tally = count(function(c) return c:get_id() == 9 end) end
    if name == 'Joker Stencil' then
      a.x_mult = G.jokers.config.card_limit - #G.jokers.cards
      for _, o in ipairs(G.jokers.cards) do if o.ability.name == 'Joker Stencil' then a.x_mult = a.x_mult + 1 end end
    end
    if name == 'Swashbuckler' then
      a.mult = 0
      for _, o in ipairs(G.jokers.cards) do if o ~= j then a.mult = a.mult + (o.sell_cost or 0) end end
    end
  end
end

-- ---------------------------------------------------------------- one play
-- play: list of card specs (in order), held: list of card specs, jokers: list of joker specs
-- opts: {levels = {['Pair']=2}, dollars=, hands_left=, discards_left=, blind=, roll=}
function score_play(play, held, jokers, opts)
  opts = opts or {}
  reset_world()
  if opts.dollars then G.GAME.dollars = opts.dollars end
  if opts.hands_left then G.GAME.current_round.hands_left = opts.hands_left end
  if opts.discards_left then G.GAME.current_round.discards_left = opts.discards_left end
  if opts.levels then for h, l in pairs(opts.levels) do level_up_hand(nil, h, true, l - 1) end end
  if opts.roll then
    pseudorandom = function(seed, min, max)
      if min and max then return math.min(max, min + math.floor(opts.roll * (max - min + 1))) end
      return opts.roll
    end
  end
  if opts.targets then
    local t = opts.targets
    local SN = { 'Spades', 'Diamonds', 'Hearts', 'Clubs' }
    G.GAME.current_round.ancient_card = { suit = SN[(t.ancient_suit or 0) + 1] }
    G.GAME.current_round.castle_card = { suit = SN[(t.castle_suit or 0) + 1] }
    local ir = t.idol_rank or 1
    G.GAME.current_round.idol_card = { id = (ir == 1) and 14 or ir, suit = SN[(t.idol_suit or 0) + 1] }
    local mr = t.mail_rank or 1
    G.GAME.current_round.mail_card = { id = (mr == 1) and 14 or mr }
  end
  if opts.hands_played then G.GAME.hands_played = opts.hands_played end
  if opts.tarots_used then G.GAME.consumeable_usage_total = { tarot = opts.tarots_used } end
  if opts.skips then G.GAME.skips = opts.skips end
  for i, j in ipairs(jokers or {}) do G.jokers:emplace(make_joker(j, i)) end
  -- Oops! All 6s doubles the base probability while it is in play and not debuffed (add_to_deck is stubbed)
  G.GAME.probabilities.normal = 1
  for _, j in ipairs(G.jokers.cards) do
    if j.config.center.key == 'j_oops' and not j.debuff then G.GAME.probabilities.normal = G.GAME.probabilities.normal * 2 end
  end
  for i, s in ipairs(held or {}) do G.hand:emplace(make_card(s, i)) end
  for i, s in ipairs(play) do G.play:emplace(make_card(s, i)) end
  if opts.deck then
    local b = G.P_CENTERS[opts.deck]
    G.GAME.selected_back = setmetatable({ name = b.name, effect = { config = b.config, center = b } }, { __index = Back })
  end
  if opts.blind then
    G.GAME.blind:set_blind(G.P_BLINDS[opts.blind])
    flush_events()
  end
  refresh_live_values()
  LAST = { chips = 0, mult = 0 }
  local text = G.FUNCS.get_poker_hand_info(G.play.cards)
  flush_events()
  G.FUNCS.evaluate_play()
  flush_events()
  return { score = G.GAME.chips, hand = text, dollars = G.GAME.dollars }
end

-- poker hand info for a list of cards (with optional jokers such as Four Fingers / Shortcut / Smeared)
function poker_info(cards, jokers)
  reset_world()
  for i, j in ipairs(jokers or {}) do G.jokers:emplace(make_joker(j, i)) end
  local list = {}
  for i, s in ipairs(cards) do list[i] = make_card(s, i) end
  local text, _, hands, scoring = G.FUNCS.get_poker_hand_info(list)
  local contains = {}
  for name, v in pairs(hands) do if name ~= 'top' then contains[name] = next(v) ~= nil end end
  local idx = {}
  for _, c in ipairs(scoring) do
    for i, v in ipairs(list) do if v == c then idx[#idx + 1] = i end end
  end
  return { hand = text, contains = contains, scoring = idx }
end

-- discard `discard` (card specs) from a hand that also holds `held`; returns money / joker state / levels / tarots
function discard_play(discard, held, jokers, opts)
  opts = opts or {}
  reset_world()
  if opts.dollars then G.GAME.dollars = opts.dollars end
  if opts.discards_used then G.GAME.current_round.discards_used = opts.discards_used end
  if opts.roll then pseudorandom = function() return opts.roll end end
  if opts.targets then
    local t = opts.targets
    local SN = { 'Spades', 'Diamonds', 'Hearts', 'Clubs' }
    G.GAME.current_round.castle_card = { suit = SN[(t.castle_suit or 0) + 1] }
    local mr = t.mail_rank or 1
    G.GAME.current_round.mail_card = { id = (mr == 1) and 14 or mr }
  end
  for i, j in ipairs(jokers or {}) do G.jokers:emplace(make_joker(j, i)) end
  for i, s in ipairs(held or {}) do G.hand:emplace(make_card(s, i)) end
  local hl = {}
  for i, s in ipairs(discard) do
    local c = make_card(s, #G.hand.cards + i)
    G.hand:emplace(c)
    hl[#hl + 1] = c
  end
  G.hand.highlighted = hl
  G.STATES = G.STATES or {}
  local destroyed_before = #G.playing_cards
  G.FUNCS.discard_cards_from_highlighted(nil, opts.hook)
  flush_events()
  local js = {}
  for i, j in ipairs(G.jokers.cards) do
    local a = j.ability
    js[i] = { key = j.config.center.key or j.config.center_key, mult = a.mult, x_mult = a.x_mult,
              chips = type(a.extra) == 'table' and a.extra.chips or nil, yorick = a.yorick_discards }
  end
  local levels = {}
  for k, v in pairs(G.GAME.hands) do levels[k] = v.level end
  local removed = 0
  for _, c in ipairs(hl) do if not c.ability.discarded then removed = removed + 1 end end
  return { dollars = G.GAME.dollars, jokers = js, levels = levels, tarots = #G.consumeables.cards, removed = removed }
end
