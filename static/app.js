/* Stratego web client.
 *
 * The browser is an untrusted observer, so this file never reconstructs game
 * rules. It renders exactly what the server sends and asks the server whether
 * a move is legal by attempting it. `state.game.legal` is a rendering hint for
 * highlights, not an authority: the engine remains the only thing that decides
 * what is allowed.
 *
 * The board is a CSS 3D scene. `--pitch` and `--yaw` on :root drive the whole
 * table; pieces stand upright by hinging -90deg out of the board plane, and an
 * opponent's piece is turned to face away from you, which is the same reason
 * you cannot read it across a real table.
 *
 * There are two modes and one renderer. A solo game asks the server for a
 * position and gets the opponent's reply in the same response; a two-player
 * match asks for a position and *waits* for the other person, on a long poll
 * that returns the moment the server has something new. Everything downstream
 * of that -- the board, the trays, the log -- is the same code, because both
 * modes hand it the same observer-scoped payload. `app.game.mode` is the only
 * thing that differs, and only where the difference is real: who the opponent
 * is, whether a takeback is a command or a request, and what "new game" means.
 */
(() => {
  "use strict";

  // ------------------------------------------------------------------ dom

  const $ = (id) => document.getElementById(id);
  const make = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
  const coarsePointer = () => window.matchMedia("(pointer: coarse)").matches;
  const tapWord = () => (coarsePointer() ? "tap" : "click");
  const cap = (word) => String(word || "").replace(/^./, (c) => c.toUpperCase());
  const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  const SCREENS = [
    "screen-setup", "screen-lobby", "screen-watch", "screen-games", "screen-wait", "screen-game",
  ];
  function showScreen(id) {
    for (const name of SCREENS) $(name).hidden = name !== id;
  }

  // ---------------------------------------------------------------- state

  const app = {
    meta: null,
    side: "red",
    setupSource: "library",
    placements: new Map(), // absolute square -> piece type
    trayType: null,
    // The exact deal the preview shows: {source, seed, split}, captured from
    // the server's provenance at roll time. startGame replays it verbatim, so
    // the arrangement you studied is the arrangement you get.
    rolled: null,
    // Incremented by "New game"; a start request that resolves after the
    // player already left for the setup screen must not drag them back.
    startEpoch: 0,
    // Watching two opponents: {playing, plies, epoch}. `plies` is how many
    // plies one advance request asks for, which is what "speed" means here.
    watch: { playing: false, plies: 16, epoch: 0 },
    // Snapshot of the placements as the roll delivered them, for Revert.
    rolledPlacements: null,
    // True once the player rearranges a rolled setup by hand; the game is
    // then started from the placements themselves, not the seed.
    setupDirty: false,
    // Square whose piece is picked up in the setup editor, or null.
    setupSelected: null,
    game: null,
    selected: null,
    legalTargets: [],
    showBehavior: false,
    reviewing: false,
    busy: false,
    chromeSide: null, // which orientation the static board furniture was built for
    // "solo" plays the AI; "lan" plays a person on this network.
    mode: "solo",
    // What's in the server's ai_versions folder, as of the last look.
    versions: [],
    // A solo game this browser was in the middle of when the page was reloaded.
    unfinished: null,
    lan: {
      hostSide: "red",
      // The seat: a match code and the bearer token that proves this browser
      // owns one of its two places. Persisted, so a reload rejoins the game
      // instead of stranding the other player.
      code: null,
      token: null,
      match: null,      // the last match payload the server sent
      polling: false,
      abort: null,      // the in-flight long poll, so leaving can cut it short
      wake: null,       // ends a retry pause early, so a returning tab asks now
      lobbyTimer: null,
    },
  };

  /* Where the seat lives between page loads. `sessionStorage`, not
     `localStorage`, and the distinction is load-bearing: a seat belongs to one
     *tab*. Session storage survives a reload and a phone locking its screen,
     which is what has to keep working, while still letting two windows on one
     computer be two different players. Shared storage would silently make the
     second window a second view of the first player's seat.

     The chosen name is a preference rather than a credential, so that one is
     shared across tabs. */
  const SEAT_KEY = "stratego.match.seat";
  const NAME_KEY = "stratego.match.name";
  // The solo game in progress, so a reload can pick it up again, and the AI
  // versions whose "new" card has been read.
  const SOLO_KEY = "stratego.solo.game";
  const SEEN_KEY = "stratego.versions.seen";

  const stored = (key, fallback) => {
    try {
      return JSON.parse(localStorage.getItem(key)) || fallback;
    } catch (error) {
      return fallback;
    }
  };
  function store(key, value) {
    try {
      if (value === null) localStorage.removeItem(key);
      else localStorage.setItem(key, JSON.stringify(value));
    } catch (error) { /* private browsing; the page works without it */ }
  }

  /* rotateX(pitch) is the angle the table is tipped away from screen-parallel,
     so it reads as camera elevation of (90 - pitch): 25deg is a steep overhead
     look, 70deg is almost sitting at the table. */
  const PITCH = { min: 30, max: 68, start: 46 };
  const YAW = { min: -45, max: 45, start: 0 };
  const view = { pitch: PITCH.start, yaw: YAW.start, flat: true };

  const pieceByType = (type) => app.meta.pieces[type];
  const pieceByName = (name) => app.meta.pieces.find((piece) => piece.name === name);

  // --------------------------------------------------------------- server

  async function call(method, path, body, options) {
    const settings = options || {};
    const init = { method, headers: {} };
    if (body !== undefined) {
      init.headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(body);
    }
    // The seat token goes in a header, never the query string: the server
    // echoes the request line to its terminal, and a bearer token has no
    // business being written there.
    if (settings.token) init.headers["X-Match-Token"] = settings.token;
    if (settings.signal) init.signal = settings.signal;
    const response = await fetch(path, init);
    const payload = await response.json().catch(() => ({
      error: `${response.status} ${response.statusText}`,
    }));
    if (!response.ok) {
      const error = new Error(payload.error || "request failed");
      // The status is what tells a poll whether to retry or go home: 403 means
      // this seat is gone, a network blip means try again.
      error.status = response.status;
      throw error;
    }
    return payload;
  }

  /* Every request about the current match, with the seat token attached. */
  const lanCall = (method, suffix, body, signal) =>
    call(method, `/api/matches/${app.lan.code}${suffix}`, body, {
      token: app.lan.token,
      signal,
    });

  let toastTimer = null;
  function toast(message, bad) {
    const node = $("toast");
    node.textContent = message;
    node.className = bad ? "toast bad" : "toast";
    node.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { node.hidden = true; }, bad ? 4200 : 2200);
  }

  // ---------------------------------------------------------- orientation

  /* Board squares in on-screen order, own side always at the near edge. Red is
     already oriented that way; blue gets the engine's 180 degree rotation, so
     what a blue player sees here matches the blue perspective the engine
     normalizes observations into. */
  function displayOrder(side) {
    const order = [];
    const isRed = side === "red";
    for (let row = 0; row < 10; row++) {
      for (let column = 0; column < 10; column++) {
        order.push(isRed ? (9 - row) * 10 + column : row * 10 + (9 - column));
      }
    }
    return order;
  }

  const FILES = "abcdefghij".split("");
  const fileLabels = (side) => (side === "red" ? FILES : FILES.slice().reverse());
  const rankLabels = (side) => {
    const ranks = [];
    for (let i = 0; i < 10; i++) ranks.push(side === "red" ? 10 - i : i + 1);
    return ranks;
  };

  // ------------------------------------------------------------ the camera

  function applyView() {
    const root = document.documentElement.style;
    root.setProperty("--pitch", `${view.flat ? 0 : view.pitch}deg`);
    root.setProperty("--yaw", `${view.flat ? 0 : view.yaw}deg`);
    $("scene").classList.toggle("flat", view.flat);
    $("flat-btn").classList.toggle("on", !view.flat);
    $("flat-btn").textContent = view.flat ? "3D view" : "2D view";
    $("resetview-btn").hidden = view.flat;
  }

  /* Straighten the 3D camera. Does not change the 2D/3D choice - that is the
     toggle's job, and the reset button only shows while the table is 3D. */
  function resetView() {
    view.pitch = PITCH.start;
    view.yaw = YAW.start;
    applyView();
  }

  /* One pointer pipeline for the board: a drag turns the table, a press that
     does not travel is a click on whatever square it started and ended on.
     Doing both from the same handler is what stops a turn of the board from
     also moving a piece. */
  function wireBoardPointer() {
    const scene = $("scene");
    const table = $("table");
    const deadZone = () => (coarsePointer() ? 14 : 6);
    let active = false;
    let travelled = false;
    let startX = 0;
    let startY = 0;
    let startPitch = 0;
    let startYaw = 0;
    let startSquare = null;

    const squareAt = (target) => {
      const cell = target && target.closest ? target.closest(".sq") : null;
      return cell ? Number(cell.dataset.square) : null;
    };

    scene.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      active = true;
      travelled = false;
      startX = event.clientX;
      startY = event.clientY;
      startPitch = view.pitch;
      startYaw = view.yaw;
      startSquare = squareAt(event.target);
      if (event.pointerType === "touch") event.preventDefault();
    }, { passive: false });

    window.addEventListener("pointermove", (event) => {
      if (!active) return;
      // In 2D there is nothing to orbit; presses stay presses. The 3D toggle
      // in the topbar is the only way in and out of the flat view.
      if (view.flat) return;
      const dx = event.clientX - startX;
      const dy = event.clientY - startY;
      if (!travelled) {
        if (Math.hypot(dx, dy) < deadZone()) return;
        travelled = true;
        scene.classList.add("dragging");
        table.classList.add("free");
      }
      view.yaw = clamp(startYaw + dx * 0.22, YAW.min, YAW.max);
      view.pitch = clamp(startPitch + dy * 0.22, PITCH.min, PITCH.max);
      applyView();
    });

    window.addEventListener("pointerup", (event) => {
      if (!active) return;
      active = false;
      scene.classList.remove("dragging");
      table.classList.remove("free");
      if (travelled) return;
      const endSquare = squareAt(event.target);
      if (endSquare !== null && endSquare === startSquare) onBoardClick(endSquare);
      else clearSelection();
    });

    window.addEventListener("pointercancel", () => {
      active = false;
      scene.classList.remove("dragging");
      table.classList.remove("free");
    });
  }

  // ------------------------------------------------------------ the piece

  const slotOf = (pieceId) => {
    const parts = String(pieceId).split(":");
    return parts.length > 1 ? parts[1] : pieceId;
  };

  /* One standing piece. A known type gets the portrait face: rank emblem, the
     combat rank in the corner, and the name. A concealed opponent piece is
     turned away and shows only its regimental back - there is no type in this
     markup to hide, because the server never sent one. */
  function pieceCard(piece, options) {
    const settings = options || {};
    const card = make("div", `card ${piece.owner}`);
    const front = make("div", "face front");
    const back = make("div", "face back");
    back.innerHTML = window.StrategoArt.back();

    if (piece.piece_type) {
      const info = pieceByName(piece.piece_type);
      const art = make("div", "pc-art");
      art.innerHTML = window.StrategoArt.emblem(info.name);
      front.appendChild(art);
      front.appendChild(make("div", "pc-rank", info.glyph));
      front.appendChild(make("div", "pc-name", info.short));
      card.title = `${info.label}${info.rank ? ` - rank ${info.rank}` : ""}. ${info.blurb}`;
      if (settings.revealedToYou) {
        card.classList.add("revealed");
        // A watcher has not identified anything: they are shown both armies
        // because no player is being protected, which is a different fact.
        card.title += app.game && app.game.mode === "watch"
          ? " Shown because nobody is playing this side."
          : " You have identified this piece.";
      }
      if (settings.exposed) {
        card.classList.add("exposed");
        card.title += " The opponent has identified this piece.";
      }
    } else {
      // faced away from you, exactly as it would be across a real table
      card.classList.add("away");
      card.title = piece.has_moved
        ? `Unknown ${piece.owner} piece ${piece.piece_id}. It has moved, so it is neither a Flag nor a Bomb.`
        : `Unknown ${piece.owner} piece ${piece.piece_id}. It has never moved.`;
    }

    card.appendChild(front);
    card.appendChild(back);
    return card;
  }

  function standing(card) {
    const stand = make("div", "stand");
    stand.appendChild(card);
    return stand;
  }

  // ==================================================================
  //  SETUP SCREEN
  // ==================================================================

  const ownSetupSquares = () => displayOrder(app.side).slice(60);

  function remainingOf(type) {
    let placed = 0;
    for (const value of app.placements.values()) if (value === type) placed += 1;
    return pieceByType(type).count - placed;
  }

  function renderSetupBoard() {
    const field = $("setup-field");
    let terrain = field.querySelector(".terrain-art");
    if (!terrain) {
      field.insertAdjacentHTML("afterbegin", window.StrategoArt.terrain());
    }

    const board = $("setup-board");
    board.textContent = "";
    const lakes = new Set(app.meta.board.lake_squares);
    const own = new Set(ownSetupSquares());
    for (const square of displayOrder(app.side)) {
      const cell = make("div", "sq");
      cell.dataset.square = String(square);
      cell.appendChild(make("div", "tile"));

      if (lakes.has(square)) {
        cell.classList.add("lake");
        board.appendChild(cell);
        continue;
      }
      if (!own.has(square)) {
        // the opponent's half and no-man's-land: context, not editable space
        board.appendChild(cell);
        continue;
      }

      cell.classList.add("own-area");
      if (square === app.setupSelected) cell.classList.add("selected");
      const type = app.placements.get(square);
      if (type !== undefined) {
        const info = pieceByType(type);
        cell.appendChild(make("div", "cast"));
        const card = pieceCard({ owner: app.side, piece_type: info.name, piece_id: "" });
        card.classList.add("editable");
        cell.appendChild(standing(card));
      }
      board.appendChild(cell);
    }
    updateSetupStatus();
  }

  /* Move or swap between two setup squares. Swapping permutes the fixed
     40-piece inventory over the same squares, so the result is legal whenever
     the source arrangement was - the server's validate_setup_placement remains
     the authority and re-checks on start. */
  function moveSetupPiece(from, to) {
    const moving = app.placements.get(from);
    if (moving === undefined || from === to) return;
    const displaced = app.placements.get(to);
    app.placements.set(to, moving);
    if (displaced !== undefined) app.placements.set(from, displaced);
    else app.placements.delete(from);
    app.setupSelected = null;
    if (app.setupSource !== "manual") app.setupDirty = true;
    renderSetupBoard();
  }

  function onSetupSquareClick(square) {
    // Manual mode with a tray piece in hand: place it. A displaced piece
    // returns to the tray, exactly as before.
    if (app.setupSource === "manual" && app.trayType !== null && remainingOf(app.trayType) > 0) {
      app.setupSelected = null;
      app.placements.set(square, app.trayType);
      if (remainingOf(app.trayType) === 0) app.trayType = null;
      renderSetupBoard();
      renderTray();
      return;
    }

    if (app.setupSelected !== null) {
      if (square === app.setupSelected) {
        // Second tap on the same piece: manual lifts it back to the tray,
        // a rolled setup (fixed inventory, nowhere to lift to) just deselects.
        if (app.setupSource === "manual") {
          app.trayType = app.placements.get(square);
          app.placements.delete(square);
          app.setupSelected = null;
          renderSetupBoard();
          renderTray();
        } else {
          app.setupSelected = null;
          renderSetupBoard();
        }
        return;
      }
      moveSetupPiece(app.setupSelected, square);
      return;
    }

    if (app.placements.has(square)) {
      app.setupSelected = square;
      renderSetupBoard();
    }
  }

  /* Pointer pipeline for the setup board, mirroring the game board's: a press
     that travels is a drag (live drop highlight, swap on release), a press
     that stays put is a click. One pipeline for both means a drag can never
     double as an accidental click. */
  function wireSetupPointer() {
    const board = $("setup-board");
    const deadZone = () => (coarsePointer() ? 12 : 5);
    let active = false;
    let travelled = false;
    let startX = 0;
    let startY = 0;
    let fromSquare = null;
    let draggedCard = null;

    const squareUnder = (x, y) => {
      const el = document.elementFromPoint(x, y);
      const cell = el && el.closest ? el.closest("#setup-board .sq.own-area") : null;
      return cell ? Number(cell.dataset.square) : null;
    };
    const clearDropMarks = () => {
      for (const cell of board.querySelectorAll(".sq.drop-target")) {
        cell.classList.remove("drop-target");
      }
    };

    board.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      const cell = event.target.closest(".sq.own-area");
      if (!cell) return;
      active = true;
      travelled = false;
      startX = event.clientX;
      startY = event.clientY;
      fromSquare = Number(cell.dataset.square);
      draggedCard = cell.querySelector(".card");
      event.preventDefault();
    });

    window.addEventListener("pointermove", (event) => {
      if (!active) return;
      if (!travelled) {
        if (Math.hypot(event.clientX - startX, event.clientY - startY) < deadZone()) return;
        travelled = true;
        if (draggedCard && app.placements.has(fromSquare)) draggedCard.classList.add("dragging");
      }
      clearDropMarks();
      if (!app.placements.has(fromSquare)) return;
      const over = squareUnder(event.clientX, event.clientY);
      if (over !== null && over !== fromSquare) {
        const cell = board.querySelector(`.sq[data-square="${over}"]`);
        if (cell) cell.classList.add("drop-target");
      }
    });

    const finish = (event, cancelled) => {
      if (!active) return;
      active = false;
      clearDropMarks();
      if (draggedCard) draggedCard.classList.remove("dragging");
      const from = fromSquare;
      draggedCard = null;
      fromSquare = null;
      if (cancelled || from === null) return;
      if (travelled) {
        // only a drag needs hit-testing, to find the drop square
        const to = squareUnder(event.clientX, event.clientY);
        if (to !== null && to !== from && app.placements.has(from)) moveSetupPiece(from, to);
      } else {
        // a press that never left the dead zone is a click on the square it
        // started on; the press already told us which one that is
        onSetupSquareClick(from);
      }
    };
    window.addEventListener("pointerup", (event) => finish(event, false));
    window.addEventListener("pointercancel", (event) => finish(event, true));
  }

  function renderTray() {
    const tray = $("setup-tray");
    tray.textContent = "";
    $("tray-hint").hidden = false;
    if (app.setupSource !== "manual") {
      $("tray-hint").textContent =
        `Drag a piece onto another square to swap them - or ${tapWord()} one, then the other.`;
      return;
    }
    $("tray-hint").textContent =
      `Pick a piece from the tray, then ${tapWord()} a square. ${tapWord().replace(/^./, (c) => c.toUpperCase())} a placed piece twice to lift it. ` +
      "Drag between squares to swap.";

    for (const info of app.meta.pieces) {
      const left = remainingOf(info.type);
      const item = make("div", `tray-item ${app.side}`);
      if (left === 0) item.classList.add("exhausted");
      if (app.trayType === info.type) item.classList.add("active");
      item.innerHTML = window.StrategoArt.emblem(info.name);
      item.appendChild(make("div", "tray-code", info.glyph));
      item.appendChild(make("div", "tray-name", info.short));
      item.appendChild(make("div", "tray-left", String(left)));
      item.title = `${info.label} - ${info.blurb}`;
      item.addEventListener("click", () => {
        if (left === 0) return;
        app.trayType = app.trayType === info.type ? null : info.type;
        renderTray();
      });
      tray.appendChild(item);
    }
  }

  function updateSetupStatus() {
    const count = app.placements.size;
    const chip = $("placed-chip");
    chip.textContent = `${count} / 40 placed`;
    chip.classList.toggle("done", count === 40);
    $("start-btn").disabled = app.setupSource === "manual" && count !== 40;
    $("revert-btn").hidden = !app.setupDirty || !app.rolledPlacements;
    $("setup-status").textContent = app.setupDirty
      ? "Rearranged by hand - the game starts exactly as shown."
      : "";
  }

  /* Change color. An army you arranged yourself turns around with you, so it
     looks the same from your side. A rolled one is dealt again for that side. */
  function setSide(side) {
    if (side === app.side) return;
    app.side = side;
    for (const seg of $("side-picker").children) {
      seg.classList.toggle("active", seg.dataset.side === side);
    }
    app.trayType = null;
    app.setupSelected = null;
    if ((app.setupSource === "manual" || app.setupDirty) && app.placements.size) {
      app.placements = new Map([...app.placements].map(([square, type]) => [99 - square, type]));
      // The roll it started from belonged to the other side.
      app.rolledPlacements = null;
      renderSetupBoard();
      renderTray();
    } else if (app.setupSource === "manual") {
      renderSetupBoard();
      renderTray();
    } else {
      app.placements = new Map();
      rollSetup();
    }
  }

  function revertEdits() {
    if (!app.rolledPlacements) return;
    app.placements = new Map(app.rolledPlacements);
    app.setupDirty = false;
    app.setupSelected = null;
    renderSetupBoard();
    toast("Back to the rolled arrangement");
  }

  function autofill() {
    const pool = [];
    for (const info of app.meta.pieces) {
      for (let i = 0; i < remainingOf(info.type); i++) pool.push(info.type);
    }
    for (let i = pool.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [pool[i], pool[j]] = [pool[j], pool[i]];
    }
    for (const square of ownSetupSquares()) {
      if (app.placements.has(square)) continue;
      const type = pool.pop();
      if (type === undefined) break;
      app.placements.set(square, type);
    }
    app.trayType = null;
    renderSetupBoard();
    renderTray();
  }

  function mirror() {
    const mirrored = new Map();
    for (const [square, type] of app.placements) {
      const row = Math.floor(square / 10);
      mirrored.set(row * 10 + (9 - (square % 10)), type);
    }
    app.placements = mirrored;
    renderSetupBoard();
  }

  async function rollSetup() {
    const seedText = $("seed-input").value.trim();
    const source = app.setupSource === "manual" ? "library" : app.setupSource;
    try {
      const result = await call("POST", "/api/setups", {
        source,
        player: app.side,
        seed: seedText === "" ? null : Number(seedText),
      });
      app.placements = new Map(
        Object.entries(result.placements).map(([square, type]) => [Number(square), type])
      );
      // The server picks a random seed when the box is blank and reports the
      // one it actually used; keeping it is what lets the game re-deal this
      // identical arrangement instead of a fresh one.
      app.rolled = {
        source,
        seed: result.provenance.seed,
        split: result.provenance.split || "train",
        label: result.provenance.label,
      };
      app.rolledPlacements = new Map(app.placements);
      app.setupDirty = false;
      app.setupSelected = null;
      app.trayType = null;
      renderSetupBoard();
      renderTray();
      toast(`Loaded ${result.provenance.label}`);
    } catch (error) {
      showSetupError(error.message);
    }
  }

  function showSetupError(message) {
    const node = $("setup-error");
    node.textContent = message;
    node.hidden = false;
  }
  const clearSetupError = () => { $("setup-error").hidden = true; };

  /* How to describe the arrangement now on the preview board, in the shape both
     the solo start and a match seat's submission take. Whichever branch wins,
     the server re-validates: this only decides *what* is claimed, never
     whether it is legal. */
  function setupBody() {
    const seedText = $("seed-input").value.trim();
    const body = {};
    if (app.setupSource === "manual") {
      body.placements = Object.fromEntries(app.placements);
    } else if (app.setupDirty) {
      // A rearranged roll can no longer be reproduced from its seed, so the
      // placements themselves become the authority.
      body.placements = Object.fromEntries(app.placements);
      body.setup_label = `${(app.rolled && app.rolled.label) || "rolled setup"} (edited)`;
    } else if (app.rolled && app.rolled.source === app.setupSource) {
      body.setup_source = app.rolled.source;
      body.seed = app.rolled.seed;
      body.split = app.rolled.split;
    } else {
      // no preview to honour (the roll failed); fall back to the raw inputs
      body.setup_source = app.setupSource;
      if (seedText !== "") body.seed = Number(seedText);
    }
    return body;
  }

  async function startGame() {
    clearSetupError();
    $("start-btn").disabled = true;
    $("start-btn").textContent = "Dealing...";

    const body = Object.assign(
      {
        human_player: app.side,
        opponent_policy: $("opponent-select").value,
        rules: $("rules-select").value,
        practice: $("practice-check").checked,
      },
      setupBody()
    );

    const epoch = app.startEpoch;
    try {
      const payload = await call("POST", "/api/games", body);
      if (epoch === app.startEpoch) enterGame(payload);
    } catch (error) {
      showSetupError(error.message);
    } finally {
      $("start-btn").disabled = false;
      $("start-btn").textContent = "Start game";
      updateSetupStatus();
    }
  }

  // ==================================================================
  //  TWO PLAYERS ON ONE NETWORK
  // ==================================================================

  const LOBBY_STATUS = {
    open: "waiting for a second player",
    arranging: "both here, arranging",
    playing: "in progress",
    finished: "finished",
    abandoned: "abandoned",
  };

  // ------------------------------------------------------------ the seat

  function saveSeat() {
    try {
      sessionStorage.setItem(
        SEAT_KEY,
        JSON.stringify({ code: app.lan.code, token: app.lan.token })
      );
    } catch (error) {
      // Private browsing refuses storage. The seat then simply does not
      // survive a reload, which costs a rejoin and nothing else.
    }
  }

  function loadSeat() {
    try {
      return JSON.parse(sessionStorage.getItem(SEAT_KEY) || "null");
    } catch (error) {
      return null;
    }
  }

  function forgetSeat() {
    app.lan.code = null;
    app.lan.token = null;
    app.lan.match = null;
    try {
      sessionStorage.removeItem(SEAT_KEY);
    } catch (error) { /* nothing was stored */ }
  }

  function lanName() {
    const name = $("lan-name").value.trim().slice(0, 24);
    try {
      localStorage.setItem(NAME_KEY, name);
    } catch (error) { /* not worth failing a join over */ }
    return name || "Player";
  }

  // ------------------------------------------------------------ the mode

  const modePickers = () =>
    ["mode-picker", "mode-picker-lobby", "mode-picker-watch", "mode-picker-games"].map($);

  function setModeButtons(mode) {
    for (const picker of modePickers()) {
      for (const seg of picker.children) {
        seg.classList.toggle("active", seg.dataset.mode === mode);
      }
    }
  }

  function setMode(mode) {
    if (mode === app.mode && mode === "solo") return;
    app.mode = mode;
    setModeButtons(mode);
    if (mode === "solo") {
      stopLobbyRefresh();
      stopWatching();
      applySoloChrome();
      showScreen("screen-setup");
      return;
    }
    if (mode === "watch") {
      stopLobbyRefresh();
      openWatch();
      return;
    }
    stopWatching();
    if (mode === "games") {
      stopLobbyRefresh();
      openMyGames();
      return;
    }
    // Coming back to a seat this browser still holds resumes it rather than
    // showing a lobby the player is already past.
    if (app.lan.token && app.lan.match) applyMatch(app.lan.match);
    else openLobby();
  }

  /* The setup screen serves both modes. These two functions are the whole
     difference: in a match the opponent and the rules are not this player's to
     choose, and the side was decided when the seat was taken. */
  function applySoloChrome() {
    $("match-banner").hidden = true;
    $("opponent-field").hidden = false;
    $("rules-field").hidden = false;
    $("practice-row").hidden = false;
    for (const seg of $("side-picker").children) seg.disabled = false;
    $("start-btn").textContent = "Start game";
    renderOpponentDetails();
    refreshVersions();
  }

  function applyMatchChrome(payload) {
    const seat = payload.you.player;
    const other = payload.opponent;
    $("match-banner").hidden = false;
    $("banner-code").textContent = payload.match_id;
    $("banner-text").textContent =
      `You play ${cap(seat)}. ` +
      (other
        ? other.ready
          ? `${other.name} has sent their side already. `
          : `${other.name} is arranging the other side. `
        : "Waiting for a second player to join. ") +
      "Nothing you place here is sent to them.";
    $("opponent-field").hidden = true;
    $("rules-field").hidden = true;
    $("practice-row").hidden = true;
    $("series-box").hidden = true;
    $("count-line").textContent = "";
    $("arrivals").textContent = "";
    for (const seg of $("side-picker").children) {
      seg.classList.toggle("active", seg.dataset.side === seat);
      seg.disabled = true;
    }
    $("start-btn").textContent = "Send your setup";
  }

  // ----------------------------------------------------------- the lobby

  function openLobby() {
    app.mode = "lan";
    setModeButtons("lan");
    clearLobbyError();
    renderReach();
    showScreen("screen-lobby");
    refreshLobby();
    startLobbyRefresh();
  }

  function startLobbyRefresh() {
    stopLobbyRefresh();
    app.lan.lobbyTimer = setInterval(() => {
      if ($("screen-lobby").hidden) {
        stopLobbyRefresh();
        return;
      }
      refreshLobby();
    }, 2500);
  }

  function stopLobbyRefresh() {
    if (app.lan.lobbyTimer) {
      clearInterval(app.lan.lobbyTimer);
      app.lan.lobbyTimer = null;
    }
  }

  function showLobbyError(message) {
    const node = $("lobby-error");
    node.textContent = message;
    node.hidden = false;
  }
  const clearLobbyError = () => { $("lobby-error").hidden = true; };

  /* What the other player has to type into their own browser, and the honest
     caveat: on a network anyone can reach, anyone can reach this. */
  const shareTargets = () => (app.meta.network && app.meta.network.share_targets) || [];

  /* The addresses to read out, and the honest caveat about who else can reach
     them. Every one is a whole URL with its port: a bare address sends the
     browser to port 80 and the other player just sees "cannot connect". */
  function renderReach() {
    const network = app.meta.network || {};
    const targets = shareTargets();
    const line = $("reach-line");
    line.textContent = "";

    if (network.lan_enabled && targets.length) {
      const primary = targets.find((target) => target.primary) || targets[0];
      const others = targets.filter((target) => target !== primary);
      const reachRow = (target, extraClass) => {
        const row = make("div", extraClass ? `reach-row ${extraClass}` : "reach-row");
        row.appendChild(make("code", null, target.url));
        row.appendChild(make("span", "reach-label", target.label));
        return row;
      };
      line.appendChild(
        make(
          "div",
          null,
          "On the other player's phone or laptop, on this wi-fi, type exactly this - "
            + "the :port is part of the address:"
        )
      );
      const list = make("div", "reach-list");
      list.appendChild(reachRow(primary, "reach-primary"));
      line.appendChild(list);
      if (others.length) {
        // The tunnel and bridge addresses are real, but from a phone on the
        // wi-fi most of them go nowhere and look exactly like the one that
        // works. They stay one tap away rather than in the list read out
        // across the room.
        const toggle = make("button", "reach-more", `Other ways in (${others.length})`);
        toggle.type = "button";
        const more = make("div", "reach-list");
        more.hidden = true;
        for (const target of others) more.appendChild(reachRow(target));
        toggle.addEventListener("click", () => {
          more.hidden = !more.hidden;
          toggle.textContent = more.hidden ? `Other ways in (${others.length})` : "Fewer";
        });
        line.appendChild(toggle);
        line.appendChild(more);
      }
      line.appendChild(
        make(
          "div",
          "reach-note",
          "A seat needs its code, but anyone who can open that page can take a free one - so keep this to a network you trust."
        )
      );
      return;
    }

    line.appendChild(
      make("span", "warn-text", "This server is listening on loopback only, so no other device can reach it. ")
    );
    line.appendChild(
      document.createTextNode("Two windows on this computer can still play each other. To let a phone or laptop join, restart it with ")
    );
    line.appendChild(make("code", null, "./run.sh --lan"));
    line.appendChild(document.createTextNode("."));
  }

  async function refreshLobby() {
    let payload;
    try {
      payload = await call("GET", "/api/matches");
    } catch (error) {
      showLobbyError(error.message);
      return;
    }
    renderMatchList(payload.matches || []);
  }

  function renderMatchList(matches) {
    const host = $("match-list");
    host.textContent = "";
    if (!matches.length) {
      host.appendChild(
        make("p", "hint", "Nothing here yet. Open a match, or wait for the other player to open one.")
      );
      return;
    }
    for (const entry of matches) {
      const row = make("button", "lobby-row");
      row.type = "button";
      const main = make("div", "lobby-main");
      main.appendChild(make("div", "lobby-name", entry.label));
      const names = entry.players.map((seat) => seat.name).join(" v ");
      main.appendChild(
        make(
          "div",
          "lobby-meta",
          `${entry.match_id} - ${names || "empty"} - ${entry.rules} rules - ` +
            `${LOBBY_STATUS[entry.status] || entry.status}`
        )
      );
      row.appendChild(main);

      // The server decides whether a stranded seat is worth offering: only
      // while somebody is still sitting on the other side of it.
      const stranded = entry.reclaim_player
        ? entry.players.find((seat) => seat.player === entry.reclaim_player)
        : null;
      if (entry.open_player) {
        row.appendChild(
          make("span", `side-tag lobby-side ${entry.open_player}`, `Join as ${cap(entry.open_player)}`)
        );
        row.addEventListener("click", () => joinMatch(entry.match_id));
      } else if (stranded) {
        // Somebody's browser stopped answering for that seat. The position is
        // still on the board, so the seat is re-enterable - named, so nobody
        // takes one over by accident.
        row.appendChild(
          make("span", `side-tag lobby-side ${stranded.player}`, `Take over ${cap(stranded.player)}`)
        );
        row.querySelector(".lobby-meta").textContent +=
          ` - ${stranded.name} ${stranded.left ? "left" : `has been away ${awayFor(stranded.silent_seconds)}`}`;
        row.addEventListener("click", () => reclaimSeat(entry.match_id, stranded.player, stranded.name));
      } else {
        row.disabled = true;
        row.appendChild(make("span", "lobby-meta lobby-side", "both seats taken"));
      }
      host.appendChild(row);
    }
  }

  const awayFor = (seconds) => {
    const minutes = Math.round(Number(seconds || 0) / 60);
    return minutes >= 1 ? `${minutes} min` : "under a minute";
  };

  async function reclaimSeat(code, side, previousName) {
    clearLobbyError();
    const confirmed = window.confirm(
      `Take over the ${side} seat from ${previousName}?\n\n` +
        "You get their position and their pieces, and their browser loses the seat. " +
        "Only do this if they are not coming back."
    );
    if (!confirmed) return;
    try {
      const payload = await call("POST", `/api/matches/${encodeURIComponent(code)}/reclaim`, {
        side,
        name: lanName(),
      });
      app.lan.token = payload.token;
      app.lan.code = payload.match_id;
      saveSeat();
      applyMatch(payload);
      toast(`You are now ${cap(side)} in match ${payload.match_id}`);
    } catch (error) {
      showLobbyError(error.message);
    }
  }

  async function hostMatch() {
    clearLobbyError();
    $("host-btn").disabled = true;
    try {
      const payload = await call("POST", "/api/matches", {
        name: lanName(),
        side: app.lan.hostSide,
        rules: $("lan-rules").value,
      });
      app.lan.token = payload.token;
      await enterArrange(payload);
      toast(`Match ${payload.match_id} is open`);
    } catch (error) {
      showLobbyError(error.message);
    } finally {
      $("host-btn").disabled = false;
    }
  }

  async function joinMatch(code) {
    clearLobbyError();
    const cleaned = String(code || "").trim().toUpperCase();
    if (!cleaned) {
      showLobbyError("Type the code the other player read out.");
      return;
    }
    try {
      const payload = await call(
        "POST",
        `/api/matches/${encodeURIComponent(cleaned)}/join`,
        { name: lanName() }
      );
      app.lan.token = payload.token;
      await enterArrange(payload);
    } catch (error) {
      showLobbyError(error.message);
    }
  }

  // -------------------------------------------------------- arranging

  /* Take the setup screen over for this seat. The side is not a choice any
     more, and a setup built for the other colour cannot be reinterpreted for
     this one, so a colour change re-deals. */
  async function enterArrange(payload) {
    app.mode = "lan";
    app.lan.code = payload.match_id;
    app.lan.match = payload;
    saveSeat();
    stopLobbyRefresh();
    setModeButtons("lan");
    clearSetupError();

    const seat = payload.you.player;
    const changedSide = app.side !== seat;
    app.side = seat;

    showScreen("screen-setup");
    applyMatchChrome(payload);

    if (changedSide || app.placements.size === 0) {
      app.placements = new Map();
      app.trayType = null;
      app.setupSelected = null;
      if (app.setupSource === "manual") {
        renderSetupBoard();
        renderTray();
      } else {
        await rollSetup();
      }
    } else {
      renderSetupBoard();
      renderTray();
    }
    startPolling();
  }

  async function sendSetup() {
    clearSetupError();
    $("start-btn").disabled = true;
    $("start-btn").textContent = "Sending...";
    try {
      const payload = await lanCall("POST", "/setup", setupBody());
      applyMatch(payload);
    } catch (error) {
      showSetupError(error.message);
      if (error.status === 403) dropSeat("That seat is no longer yours.");
    } finally {
      $("start-btn").textContent = "Send your setup";
      $("start-btn").disabled = false;
      updateSetupStatus();
    }
  }

  // ------------------------------------------------------ waiting room

  function seatRow(seat, isYou) {
    const row = make("div", `seat-row${seat.ready ? " ready" : ""}`);
    const state = seat.left ? "gone" : seat.present ? "on" : "off";
    row.appendChild(make("span", `presence ${state}`));
    row.appendChild(make("span", `side-tag ${seat.player}`, cap(seat.player)));
    row.appendChild(make("span", null, isYou ? `${seat.name} (you)` : seat.name));
    row.appendChild(
      make("span", "seat-state", seat.left ? "left" : seat.ready ? "setup sent" : "arranging")
    );
    return row;
  }

  function showWait(payload) {
    showScreen("screen-wait");
    $("wait-code").textContent = payload.match_id;

    const other = payload.opponent;
    const targets = shareTargets();

    if (!other) {
      $("wait-title").textContent = "Waiting for a second player";
      $("wait-detail").textContent =
        `Read the code out, or have them pick "${payload.label}" from the list on their own screen.`;
    } else if (other.left) {
      $("wait-title").textContent = `${other.name} left`;
      $("wait-detail").textContent = "Nobody is sitting on the other side any more.";
    } else if (other.ready) {
      $("wait-title").textContent = "Both sides are in";
      $("wait-detail").textContent = "Dealing the position...";
    } else {
      $("wait-title").textContent = `Waiting for ${other.name}`;
      $("wait-detail").textContent = `${other.name} is still arranging their side.`;
    }

    const share = $("wait-share");
    share.textContent = "";
    if (!other && targets.length) {
      share.appendChild(
        make("div", "hint", "They open one of these, port included, then enter the code:")
      );
      for (const target of targets) {
        const row = make("div", "share-url");
        row.appendChild(make("div", null, target.url));
        row.appendChild(make("div", "reach-label", target.label));
        share.appendChild(row);
      }
    }

    const seats = $("wait-seats");
    seats.textContent = "";
    seats.appendChild(
      seatRow(Object.assign({}, payload.you, { present: true, left: false }), true)
    );
    if (other) {
      seats.appendChild(seatRow(other, false));
    } else {
      const empty = make("div", "seat-row");
      empty.appendChild(make("span", "presence"));
      if (payload.open_player) {
        empty.appendChild(make("span", `side-tag ${payload.open_player}`, cap(payload.open_player)));
      }
      empty.appendChild(make("span", null, "Open seat"));
      empty.appendChild(make("span", "seat-state", "nobody yet"));
      seats.appendChild(empty);
    }
  }

  // ----------------------------------------------------- the long poll

  /* Longest one poll may stay open before the client gives up on it and asks
     again. The server answers within MAX_WAIT_SECONDS (25 s) whether or not
     anything changed, so a request still unanswered well past that is sitting
     on a connection the network quietly dropped - a phone that hopped to
     cellular and back, a wi-fi hiccup - and a browser can hold one of those
     open for minutes before it gives up on its own. */
  const POLL_TIMEOUT_MS = 40000;
  /* Retry spacing after a failed poll: quick first, then backing off, so a
     server that is genuinely down is not hammered by a phone in a pocket. */
  const RETRY_MIN_MS = 1500;
  const RETRY_MAX_MS = 8000;

  function startPolling() {
    if (app.lan.polling) return;
    app.lan.polling = true;
    pollMatch();
  }

  function stopPolling() {
    if (app.lan.abort) {
      app.lan.abort.abort();
      app.lan.abort = null;
    }
    if (app.lan.wake) app.lan.wake();
  }

  /* Ask again *now*, without leaving the loop: a tab coming back to the
     foreground, or a phone whose wi-fi just returned, wants the current
     position immediately rather than when its stale request finally fails. */
  function restartPolling() {
    if (!app.lan.token) return;
    if (!app.lan.polling) {
      startPolling();
      return;
    }
    if (app.lan.abort) {
      app.lan.abort.again = true;
      app.lan.abort.abort();
    }
    if (app.lan.wake) app.lan.wake();
  }

  /* A retry pause that `restartPolling` can cut short. */
  function retryPause(ms) {
    return new Promise((resolve) => {
      const timer = setTimeout(finish, ms);
      function finish() {
        clearTimeout(timer);
        if (app.lan.wake === finish) app.lan.wake = null;
        resolve();
      }
      app.lan.wake = finish;
    });
  }

  /* One request in flight at a time, held open by the server until the match
     changes. That is what makes the opponent's move land immediately without
     asking every second for the whole game. */
  async function pollMatch() {
    let failures = 0;
    while (app.lan.token && app.lan.code) {
      const since = app.lan.match ? app.lan.match.version : 0;
      const controller = new AbortController();
      app.lan.abort = controller;
      // An overdue answer means the request is presumed lost: abandon it and
      // ask again. `stopPolling` also aborts, but to leave; `again` is what
      // tells the two apart.
      const watchdog = setTimeout(() => {
        controller.again = true;
        controller.abort();
      }, POLL_TIMEOUT_MS);
      let payload = null;
      try {
        payload = await lanCall("GET", `?since=${since}`, undefined, controller.signal);
      } catch (error) {
        if (error.name === "AbortError") {
          if (controller.again && app.lan.token) continue;
          break;
        }
        if (!app.lan.token) break;
        if (error.status === 403 || error.status === 400) {
          dropSeat(
            error.status === 403 ? "That seat is no longer yours." : "That match has ended."
          );
          break;
        }
        // A wi-fi hiccup is the ordinary case here, not a lost game.
        failures += 1;
        toast("Lost touch with the server - retrying", true);
        await retryPause(Math.min(RETRY_MAX_MS, RETRY_MIN_MS * 2 ** (failures - 1)));
        continue;
      } finally {
        clearTimeout(watchdog);
        if (app.lan.abort === controller) app.lan.abort = null;
      }
      failures = 0;
      if (!app.lan.token) break;
      applyMatch(payload);
      // Nothing further can change a finished game, and stopping frees the
      // match to expire on the server instead of being held open forever.
      if (payload.status === "finished") break;
    }
    app.lan.polling = false;
  }

  // ------------------------------------------------- applying an update

  /* Fold a match payload into the shape the renderers already read. `observer`
     is the seat the server built this for, which is exactly what
     `human_player` means to everything downstream. */
  function adoptMatchGame(payload) {
    const game = payload.game;
    const previous = app.game;
    const advanced =
      !previous || !previous.board || previous.board.total_moves !== game.board.total_moves;
    if (advanced) {
      // A selection made against the previous position is meaningless now.
      app.selected = null;
      app.legalTargets = [];
    }
    app.game = Object.assign({}, game, {
      mode: "match",
      human_player: game.observer,
      can_undo: payload.can_undo,
      match: payload,
    });
    // An accepted takeback can un-finish a game, which has to close the review.
    if (!game.board.terminal) app.reviewing = false;
  }

  function applyMatch(payload) {
    // Two requests can be in flight at once - a move and a waiting poll - and
    // they can land out of order. `version` is monotonic within a match, so an
    // older payload is simply not news; dropping it costs one round trip and
    // saves showing a board that has already been played past.
    const known = app.lan.match;
    if (known && known.match_id === payload.match_id && payload.version < known.version) {
      startPolling();
      return;
    }
    app.mode = "lan";
    app.lan.match = payload;
    app.lan.code = payload.match_id;
    saveSeat();

    if (payload.game) {
      const arriving = $("screen-game").hidden;
      adoptMatchGame(payload);
      if (arriving) {
        showScreen("screen-game");
        renderStaticChrome();
        resetView();
      }
      renderGame(arriving);
    } else if (payload.you.ready) {
      showWait(payload);
    } else if (
      !$("screen-setup").hidden
      && app.side === payload.you.player
      && app.placements.size > 0
    ) {
      // Already arranging for this seat, so only the banner can have changed.
      // Rebuilding the setup board here would drop a drag in progress.
      applyMatchChrome(payload);
    } else {
      enterArrange(payload);
    }
    startPolling();
  }

  // ------------------------------------------------------- the notices

  /* The strip under the topbar. Only one thing at a time, most urgent first:
     a question you have to answer, then a question you asked, then the news
     that there is nobody on the other side. */
  function renderNotice() {
    const bar = $("notice");
    const text = $("notice-text");
    const actions = $("notice-actions");
    actions.textContent = "";

    if (!app.game || app.game.mode !== "match") {
      bar.hidden = true;
      return;
    }
    const match = app.game.match;
    const other = match.opponent;
    const request = match.undo_request;

    const button = (label, primary, handler) => {
      const node = make("button", `btn small${primary ? " primary" : ""}`, label);
      node.type = "button";
      node.addEventListener("click", handler);
      actions.appendChild(node);
    };

    if (request && !request.mine) {
      bar.className = "notice";
      text.textContent = `${request.by_name} asks to take back their last move.`;
      button("Allow it", true, () => answerTakeback("accept"));
      button("Decline", false, () => answerTakeback("decline"));
    } else if (request && request.mine) {
      bar.className = "notice";
      text.textContent = `Waiting for ${other ? other.name : "the other player"} to answer your takeback.`;
      button("Withdraw", false, () => answerTakeback("cancel"));
    } else if (other && other.left) {
      bar.className = "notice bad";
      text.textContent = `${other.name} has left. The position stays exactly as it is - the engine, not a button, decides a game.`;
      button("Back to the lobby", false, () => leaveMatch());
    } else if (other && !other.present) {
      bar.className = "notice quiet";
      text.textContent =
        `${other.name}'s device has gone quiet. Their move arrives when it comes back - ` +
        "or, if it does not, their seat can be taken over from the lobby.";
    } else {
      bar.hidden = true;
      return;
    }
    bar.hidden = false;
  }

  // ------------------------------------------------------- the takeback

  async function requestTakeback() {
    if (app.busy) return;
    app.busy = true;
    let payload = null;
    try {
      payload = await lanCall("POST", "/undo", { action: "request" });
    } catch (error) {
      toast(error.message, true);
    }
    app.busy = false;
    if (payload) {
      applyMatch(payload);
      toast("Asked for a takeback - your opponent has to agree");
    } else {
      renderGame(false);
    }
  }

  async function answerTakeback(action) {
    if (app.busy) return;
    app.busy = true;
    let payload = null;
    try {
      payload = await lanCall("POST", "/undo", { action });
    } catch (error) {
      toast(error.message, true);
    }
    app.busy = false;
    if (payload) {
      applyMatch(payload);
      if (action === "accept") toast("Takeback allowed");
      else if (action === "decline") toast("Takeback declined");
    } else {
      renderGame(false);
    }
  }

  // --------------------------------------------------------- leaving

  async function leaveMatch() {
    const code = app.lan.code;
    const token = app.lan.token;
    stopPolling();
    forgetSeat();
    $("notice").hidden = true;
    $("overlay").hidden = true;
    if (code && token) {
      try {
        await call("DELETE", `/api/matches/${code}`, undefined, { token });
      } catch (error) {
        // Already gone, or the server forgot it. Either way the seat is free.
      }
    }
    openLobby();
  }

  function dropSeat(message) {
    stopPolling();
    forgetSeat();
    $("notice").hidden = true;
    $("overlay").hidden = true;
    if (message) toast(message, true);
    openLobby();
  }

  // ==================================================================
  //  GAME SCREEN
  // ==================================================================

  function applyGameChrome() {
    const watching = app.game.mode === "watch";
    $("watch-controls").hidden = !watching;
    $("undo-btn").hidden = watching;
    $("newgame-btn").hidden = watching;
    if (watching) setWatchPlaying(app.watch.playing);
  }

  function enterGame(payload) {
    app.game = payload;
    app.unfinished = null;
    if (payload.mode === "solo") store(SOLO_KEY, payload.game_id);
    app.selected = null;
    app.legalTargets = [];
    app.reviewing = false;
    showScreen("screen-game");
    applyGameChrome();
    renderStaticChrome();
    resetView();
    renderGame(true);
  }

  /* Board furniture that only changes when the side does: terrain, the
     coordinate rails, and the rank strip printed along each player's edge. */
  function renderStaticChrome() {
    const side = app.game.human_player;
    const other = app.game.opponent_player;
    if (app.chromeSide === side) return;
    app.chromeSide = side;

    const playfield = $("playfield");
    const existing = playfield.querySelector(".terrain-art");
    if (existing) existing.remove();
    playfield.insertAdjacentHTML("afterbegin", window.StrategoArt.terrain());

    const files = $("rail-files");
    files.textContent = "";
    fileLabels(side).forEach((letter) => files.appendChild(make("span", null, letter)));

    const ranks = $("rail-ranks");
    ranks.textContent = "";
    rankLabels(side).forEach((rank) => ranks.appendChild(make("span", null, String(rank))));

    const ovals = window.StrategoArt.rankStrip(app.meta.pieces);
    $("strip-near").className = `strip near ${side}`;
    $("strip-near").innerHTML = ovals;
    $("strip-far").className = `strip far ${other}`;
    $("strip-far").innerHTML = ovals;

    renderKey();
  }

  function renderKey() {
    const host = $("key-list");
    host.textContent = "";
    for (const info of app.meta.pieces) {
      const row = make("div", "key-row");
      const badge = make("div", "key-badge");
      badge.innerHTML = window.StrategoArt.emblem(info.name);
      badge.appendChild(make("div", "key-rank", info.glyph));
      const body = make("div");
      const title = make("div", "key-title", info.label);
      title.appendChild(
        make("span", "key-meta", `${info.rank ? `rank ${info.rank}` : "immovable"} - ${info.count}x`)
      );
      body.appendChild(title);
      body.appendChild(make("div", "key-blurb", info.blurb));
      row.appendChild(badge);
      row.appendChild(body);
      host.appendChild(row);
    }
  }

  // ---------------------------------------------------------------- board

  function revealMap() {
    const map = new Map();
    if (!app.reviewing || !app.game.reveal) return map;
    for (const entry of app.game.reveal) map.set(entry.square, entry.piece_type);
    return map;
  }

  function renderBoard() {
    const board = $("board");
    const view3d = app.game.board;
    const last = app.game.last_move;
    const revealed = revealMap();
    board.textContent = "";

    for (const square of displayOrder(app.game.human_player)) {
      const data = view3d.squares[square];
      const cell = make("div", "sq");
      cell.dataset.square = String(square);
      cell.appendChild(make("div", "tile"));

      if (data.lake) {
        cell.classList.add("lake");
        cell.title = `${data.name} - lake, impassable`;
        board.appendChild(cell);
        continue;
      }
      cell.title = data.name;

      if (last) {
        if (square === last.source) cell.classList.add("last-from");
        if (square === last.destination) cell.classList.add("last-to");
      }
      if (square === app.selected) cell.classList.add("selected");
      if (app.legalTargets.includes(square)) {
        cell.classList.add(data.piece ? "attack-target" : "move-target");
        cell.appendChild(make("div", "pin"));
      } else if (app.selected !== null && (blockedFrom(app.selected) || {})[String(square)]) {
        cell.classList.add("blocked-target");
        cell.title = blockedReason(app.selected, square);
      }

      const piece = data.piece;
      if (piece) {
        const shown = { ...piece };
        if (!shown.piece_type && revealed.has(square)) shown.piece_type = revealed.get(square);
        const isMine = piece.owner === app.game.human_player;
        const card = pieceCard(shown, {
          revealedToYou: !isMine && Boolean(shown.piece_type),
          exposed: isMine && app.game.exposed_squares.includes(square),
        });
        if (app.game.your_turn && isMine && app.game.legal[String(square)] && !app.busy) {
          card.classList.add("liftable");
        }
        if (last && square === last.destination) card.classList.add("landing");
        cell.appendChild(make("div", "cast"));
        cell.appendChild(standing(card));
      }

      board.appendChild(cell);
    }
  }

  function selectSquare(square) {
    app.selected = square;
    app.legalTargets = app.game.legal[String(square)] || [];
    renderBoard();
    if (blockedFrom(square)) setStatus(blockedReason(square));
  }

  /* Squares the no-shuffling and no-chasing rules close for this piece this turn. */
  const blockedFrom = (square) => (app.game.blocked || {})[String(square)] || null;

  function blockedReason(square, target) {
    const blocked = blockedFrom(square);
    const reason = target === undefined ? Object.values(blocked)[0] : blocked[String(target)];
    return reason === "chasing"
      ? "Chasing in circles isn't allowed: the marked square would repeat an earlier position."
      : "That piece has crossed this line 3 turns in a row. Move another piece first, or go a different way.";
  }

  function clearSelection() {
    if (app.selected === null && !app.legalTargets.length) return;
    app.selected = null;
    app.legalTargets = [];
    renderBoard();
  }

  function onBoardClick(square) {
    if (app.busy || !app.game || !app.game.your_turn) return;

    if (app.selected !== null && app.legalTargets.includes(square)) {
      submitMove(app.selected, square);
      return;
    }
    if (app.game.legal[String(square)]) {
      if (square === app.selected) clearSelection();
      else selectSquare(square);
      return;
    }
    if (blockedFrom(square)) {
      selectSquare(square); // nowhere to go this turn, but show why
      return;
    }
    if (app.selected !== null && (blockedFrom(app.selected) || {})[String(square)]) {
      setStatus(blockedReason(app.selected, square));
      return;
    }
    clearSelection();
  }

  /* `app.busy` gates the board and the toolbar, so it has to be cleared before
     the re-render rather than in a `finally` that runs after it - otherwise
     every render during a request leaves the buttons disabled. */
  async function submitMove(source, destination) {
    if (app.busy || !app.game) return;
    const isMatch = app.game.mode === "match";
    app.busy = true;
    app.selected = null;
    app.legalTargets = [];
    setStatus(isMatch ? "Sending your move..." : "Opponent is thinking...");
    renderBoard();

    let payload = null;
    try {
      payload = isMatch
        ? await lanCall("POST", "/move", { source, destination })
        : await call("POST", `/api/games/${app.game.game_id}/move`, { source, destination });
    } catch (error) {
      toast(error.message, true);
      if (isMatch && error.status === 403) {
        app.busy = false;
        dropSeat("That seat is no longer yours.");
        return;
      }
    }
    app.busy = false;
    if (isMatch) {
      if (payload) applyMatch(payload);
      else renderGame(false);
      return;
    }
    if (payload) app.game = payload;
    renderGame(Boolean(payload));
  }

  async function undo() {
    if (app.busy || !app.game) return;
    // In a match the move being unplayed is on a board the other player has
    // already seen, so a takeback is a request to them, not a command here.
    if (app.game.mode === "match") {
      requestTakeback();
      return;
    }
    if (!app.game.can_undo) return;
    if (app.game.recording.counts && !window.confirm(
      "Take back your last move? The game is still saved at the end, but it won't count toward the score."
    )) return;
    app.busy = true;

    let payload = null;
    try {
      payload = await call("POST", `/api/games/${app.game.game_id}/undo`);
    } catch (error) {
      toast(error.message, true);
    }
    app.busy = false;
    if (payload) {
      app.game = payload;
      app.reviewing = false;
      app.selected = null;
      app.legalTargets = [];
      $("overlay").hidden = true;
      toast("Took back your last move");
    }
    renderGame(false);
  }

  // --------------------------------------------------------------- panels

  function forceRow(info, count, colour) {
    const row = make("div", `force-row${count === 0 ? " empty" : ""}`);
    row.appendChild(make("div", `force-badge ${colour}`, info.glyph));
    row.appendChild(make("div", "force-name", info.label));
    row.appendChild(make("div", `force-count${count === 0 ? " zero" : ""}`, String(count)));
    row.title = info.blurb;
    return row;
  }

  function renderForceList(hostId, counts, colour, options) {
    const settings = options || {};
    const host = $(hostId);
    host.textContent = "";
    for (const info of app.meta.pieces) {
      const count = counts[info.type];
      if (count === 0 && settings.hideEmpty) continue;
      host.appendChild(forceRow(info, count, colour));
    }
    if (!host.childElementCount) {
      host.appendChild(make("p", "hint", settings.emptyText || "Nothing yet."));
    }
  }

  function renderPanels() {
    const force = app.game.force;
    const you = app.game.human_player;
    const them = app.game.opponent_player;

    renderForceList("own-force", force.own.alive, you);
    renderForceList("own-lost", force.own.lost, you, {
      hideEmpty: true, emptyText: "You have not lost a piece.",
    });
    renderForceList("intel-unaccounted", force.opponent.unaccounted, them, {
      hideEmpty: true, emptyText: "Every opponent piece is accounted for.",
    });
    renderForceList("intel-known", force.opponent.known_alive, them, {
      hideEmpty: true, emptyText: "Nothing revealed yet.",
    });
    renderForceList("intel-lost", force.opponent.known_lost, them, {
      hideEmpty: true, emptyText: "You have not taken a piece.",
    });
  }

  function renderLog() {
    const host = $("log");
    host.textContent = "";
    for (const entry of app.game.log.slice().reverse()) {
      if (entry.kind === "behavior" && !app.showBehavior) continue;
      const row = make("li", `log-row ${entry.kind}${entry.player ? ` ${entry.player}` : ""}`);
      row.appendChild(make("div", "log-ply", String(entry.ply)));
      const body = make("div", "log-body");
      body.appendChild(make("div", "log-text", entry.text));
      if (entry.detail) body.appendChild(make("div", "log-detail", entry.detail));
      row.appendChild(body);
      host.appendChild(row);
    }
    if (!host.childElementCount) host.appendChild(make("li", "hint", "No moves yet."));
  }

  const setStatus = (text) => { $("board-status").textContent = text; };

  /* Who is on the other side of the table, in the words this mode uses. */
  function opponentLabel() {
    if (app.game.mode === "watch") return app.game.blue.name;
    if (app.game.mode !== "match") return app.game.opponent.name;
    const other = app.game.match.opponent;
    return other ? other.name : "the other player";
  }

  function renderTopbar() {
    const board = app.game.board;
    const isMatch = app.game.mode === "match";
    const dot = $("turn-dot");
    dot.className = `turn-dot ${board.acting_player}${board.terminal ? "" : " live"}`;

    const watching = app.game.mode === "watch";
    $("turn-text").textContent = board.terminal
      ? board.is_draw ? "Game over - draw" : `Game over - ${board.winner} wins`
      : watching ? `${cap(board.acting_player)} to move`
      : app.game.your_turn ? "Your move"
      : isMatch ? `Waiting for ${opponentLabel()}` : "Opponent to move";

    $("ply-value").textContent = String(board.total_moves);
    const used = board.moves_since_last_combat;
    const limit = board.battleless_move_limit;
    $("battleless-value").textContent = `${used} / ${limit}`;
    const ratio = Math.min(1, used / limit);
    const fill = $("battleless-fill");
    fill.style.width = `${ratio * 100}%`;
    fill.style.background = ratio > 0.8 ? "var(--danger)" : ratio > 0.5 ? "var(--warn)" : "var(--ok)";

    if (watching) {
      $("opponent-caption").textContent = "Red vs blue";
      $("opponent-value").textContent =
        `${app.game.red.name} vs ${app.game.blue.name}`;
      $("opponent-value").title =
        `Red: ${app.game.red.description}\nBlue: ${app.game.blue.description}`;
    } else if (isMatch) {
      $("opponent-caption").textContent = "Opponent";
      const match = app.game.match;
      $("opponent-value").textContent = `${opponentLabel()} (${app.game.opponent_player})`;
      $("opponent-value").title = `Match ${match.match_id}, ${match.label}`;
      $("undo-btn").textContent = "Ask for takeback";
      $("undo-btn").title = "Only your own last move, and only if your opponent agrees.";
      $("newgame-btn").textContent = "Leave match";
      $("undo-btn").disabled = !app.game.can_undo || app.busy;
    } else {
      // Reset rather than assume: the caption is one element shared by all
      // three modes, and watching rewrites it.
      $("opponent-caption").textContent = "Opponent";
      $("opponent-value").textContent = app.game.opponent.name;
      $("opponent-value").title = app.game.opponent.description;
      $("undo-btn").textContent = "Take back";
      $("undo-btn").title = "";
      $("newgame-btn").textContent = "New game";
      $("undo-btn").disabled = !app.game.can_undo || app.busy;
    }
    renderCounter();
  }

  /* "Game 4 of 10", or why this one won't count. */
  function renderCounter() {
    const recording = app.game.mode === "solo" ? app.game.recording : null;
    $("count-counter").hidden = !recording;
    if (!recording) return;
    const value = $("count-value");
    const { score, games_to_play: target } = recording;
    const saved = recording.saved && recording.saved.saved;
    const number = score.counted + (saved ? 0 : 1);
    const total = recording.total;
    $("count-total").textContent = total ? `${total.games} played in total` : "";
    if (recording.already_saved || (saved && !recording.this_ending)) {
      value.textContent = "Already saved";
      value.title = "The first ending was saved. What you play now isn't.";
    } else if (recording.why_not.length) {
      value.textContent = "Doesn't count";
      value.title = `Saved when it ends, but not counted: ${recording.why_not.join(", ")}.`;
    } else {
      value.textContent = number > target ? `Extra game ${number}` : `Game ${number} of ${target}`;
      value.title = "Saved when it ends, and counts toward the score.";
    }
  }

  /* What happened to the finished game: saved and counted, saved only, or not
     saved, with a way to try again. */
  function renderSaved() {
    const line = $("result-saved");
    const recording = app.game.mode === "solo" ? app.game.recording : null;
    const saved = recording && recording.saved;
    line.hidden = !saved;
    if (!saved) return;
    line.className = saved.saved ? "result-saved" : "result-saved bad";
    if (!saved.saved) {
      line.textContent = `This game isn't saved yet: ${saved.problem}. `;
      const again = make("button", "btn small", "Try again");
      again.type = "button";
      again.addEventListener("click", async () => {
        try {
          app.game = await call("GET", `/api/games/${app.game.game_id}`);
        } catch (error) {
          toast(error.message, true);
        }
        renderGame(false);
      });
      line.appendChild(again);
      return;
    }
    if (!recording.this_ending) {
      line.textContent = `The first ending was saved as game ${saved.number}. This one isn't.`;
    } else if (!saved.counts) {
      line.textContent = `Saved as game ${saved.number}. It doesn't count: ${saved.why_not.join(", ")}.`;
    } else {
      const { score, games_to_play: target } = recording;
      line.textContent = `Saved. ${tally(score, target)}`;
      if (score.counted === target) line.textContent += " That's the full set against this version.";
    }
    const total = recording.total;
    if (total) {
      line.appendChild(make("span", "result-total",
        `${total.games} ${total.games === 1 ? "game" : "games"} in total. ${wins(total)}`));
    }
  }

  function renderResult() {
    const board = app.game.board;
    const overlay = $("overlay");
    if (!board.terminal) { overlay.hidden = true; return; }
    const won = board.winner === app.game.human_player;
    $("result-title").textContent = board.is_draw
      ? "Draw"
      : app.game.mode === "watch"
        ? `${cap(board.winner)} wins`
        : won ? "You win" : "You lose";
    $("result-detail").textContent =
      app.game.mode === "watch"
        ? `${app.game.terminal_label}. ${board.total_moves} moves, `
          + `${app.game.red.name} as red against ${app.game.blue.name}.`
        : `${app.game.terminal_label}. ${board.total_moves} moves against ${opponentLabel()}.`;
    renderSaved();
    $("again-btn").textContent =
      app.game.mode === "match" ? "Back to the lobby"
      : app.game.mode === "watch" ? "Watch another"
      : "Play again";
    overlay.hidden = false;
  }

  function renderGame(announce) {
    renderTopbar();
    renderBoard();
    renderPanels();
    renderLog();
    renderResult();
    renderNotice();

    if (app.game.board.terminal) setStatus(app.game.terminal_label);
    else if (app.game.mode === "watch")
      setStatus(`${cap(app.game.board.acting_player)} to move.`);
    else if (app.game.your_turn) setStatus(announce ? "Your move." : "Select a piece to move.");
    else if (app.game.mode === "match") setStatus(`Waiting for ${opponentLabel()} to move.`);
    else setStatus("Opponent is thinking...");
  }


  // ==================================================================
  //  WATCHING TWO OPPONENTS
  // ==================================================================

  /* A watched game is the same renderer with nobody to move. The server sends
     the same payload shape a player gets, with `legal` empty and both armies
     face up, so the board, trays and log below are untouched code; the only
     additions are a launcher and a transport.

     Playback is pull, not push. Each tick asks the server to advance a burst of
     plies and renders what comes back, so closing the tab stops the game rather
     than leaving a thread playing to a terminal position nobody will read. */

  function openWatch() {
    app.mode = "watch";
    stopWatching();
    showScreen("screen-watch");
    $("watch-error").hidden = true;
  }

  function showWatchError(message) {
    const box = $("watch-error");
    box.textContent = message;
    box.hidden = false;
  }

  async function startWatching() {
    const button = $("watch-start-btn");
    $("watch-error").hidden = true;
    button.disabled = true;
    button.textContent = "Dealing...";
    const epoch = ++app.watch.epoch;
    try {
      const payload = await call("POST", "/api/spectate", {
        red_policy: $("watch-red-select").value,
        blue_policy: $("watch-blue-select").value,
        rules: $("watch-rules-select").value,
        setup_source: app.meta.library_available ? "library" : "bank",
      });
      if (epoch === app.watch.epoch) enterWatch(payload);
    } catch (error) {
      showWatchError(error.message);
    } finally {
      button.disabled = false;
      button.textContent = "Start watching";
    }
  }

  /* The renderer reads a handful of fields a seat would have. A watcher has no
     seat, so the view is taken from red's edge -- board orientation and the
     force panels -- while the board itself shows both sides. */
  function adaptWatchPayload(payload) {
    payload.human_player = "red";
    payload.opponent_player = "blue";
    payload.opponent = payload.blue;
    payload.can_undo = false;
    return payload;
  }

  function enterWatch(payload) {
    enterGame(adaptWatchPayload(payload));
  }

  function applyWatchPayload(payload) {
    app.game = adaptWatchPayload(payload);
    renderGame(false);
  }

  function setWatchPlaying(playing) {
    app.watch.playing = playing;
    $("watch-play-btn").textContent = playing ? "Pause" : "Play";
  }

  function stopWatching() {
    setWatchPlaying(false);
  }

  async function advanceWatch(plies) {
    const payload = await call("POST", `/api/spectate/${app.game.game_id}/advance`, {
      plies: plies,
    });
    applyWatchPayload(payload);
    return payload;
  }

  async function watchLoop() {
    const epoch = app.watch.epoch;
    while (app.watch.playing && epoch === app.watch.epoch) {
      let payload;
      try {
        payload = await advanceWatch(app.watch.plies);
      } catch (error) {
        // A game the server has forgotten (a restart, or eviction) is the
        // common case here, and retrying would spin on the same 400.
        setWatchPlaying(false);
        toast(error.message, true);
        return;
      }
      if (payload.finished || payload.advanced === 0) {
        setWatchPlaying(false);
        return;
      }
      // One frame between bursts: the board has just been rebuilt, and this is
      // what keeps a fast speed from starving the renderer.
      await pause(16);
    }
  }

  function toggleWatchPlay() {
    if (!app.game || app.game.mode !== "watch") return;
    if (app.watch.playing) { setWatchPlaying(false); return; }
    if (app.game.board.terminal) return;
    setWatchPlaying(true);
    watchLoop();
  }

  async function stepWatch() {
    if (!app.game || app.game.mode !== "watch" || app.game.board.terminal) return;
    setWatchPlaying(false);
    try {
      await advanceWatch(1);
    } catch (error) {
      toast(error.message, true);
    }
  }

  // ==================================================================
  //  AI VERSIONS AND THE SCORE
  // ==================================================================

  const policyById = (id) => app.meta.policies.find((p) => p.policy_id === id);

  /* "2026-12-30" as "Dec 30, 2026". Anything else is shown the way it was written. */
  function plainDay(text) {
    const parts = /^(\d{4})-(\d{2})-(\d{2})$/.exec(text);
    if (!parts) return text;
    return new Date(Number(parts[1]), Number(parts[2]) - 1, Number(parts[3]))
      .toLocaleDateString([], { month: "short", day: "numeric", year: "numeric" });
  }

  /* "7 of 10 played. You won 4, the AI won 2, 1 draw." */
  function tally(score, target) {
    const played = score.counted > target
      ? `${target} of ${target} played, plus ${score.counted - target} more`
      : `${score.counted} of ${target} played`;
    return score.counted ? `${played}. ${wins(score)}` : `${played}.`;
  }

  /* "You won 25, the AI won 6, 0 draws." */
  function wins(count) {
    const draws = count.draws === 1 ? "1 draw" : `${count.draws} draws`;
    return `You won ${count.you}, the AI won ${count.ai}, ${draws}.`;
  }

  /* Every game ever finished. This number only goes up, whoever the opponent is. */
  function renderTotal() {
    const box = $("total-box");
    const total = app.meta.total;
    box.textContent = "";
    box.hidden = !total || !total.games || app.mode !== "solo";
    if (box.hidden) return;
    box.appendChild(make("div", "total-number", String(total.games)));
    const text = box.appendChild(make("div", "total-text"));
    text.appendChild(make("b", null, total.games === 1 ? "game played in total" : "games played in total"));
    text.appendChild(document.createTextNode(wins(total)));
  }

  function renderOpponents() {
    for (const id of ["opponent-select", "watch-red-select", "watch-blue-select"]) {
      const select = $(id);
      const chosen = select.value;
      fillSelect(select, app.meta.policies, "policy_id", (p) =>
        p.state === "testing" ? `${p.label} (being tested)` : p.label);
      if (policyById(chosen)) select.value = chosen;
    }
  }

  function renderOpponentDetails() {
    const policy = policyById($("opponent-select").value);
    $("opponent-hint").textContent = policy ? policy.description : "";
    renderTotal();
    const box = $("series-box");
    box.textContent = "";
    box.hidden = !(policy && policy.score) || app.mode !== "solo";
    if (!box.hidden) {
      const { score, games_to_play: target, series } = policy;
      const start = series === "starting line";
      box.appendChild(make("div", "series-title",
        start ? "Starting line" : `Against ${policy.label}`));
      const meter = make("div", "meter");
      const fill = make("div", "meter-fill");
      fill.style.width = `${Math.min(100, (100 * score.counted) / target)}%`;
      meter.appendChild(fill);
      box.appendChild(meter);
      box.appendChild(make("div", "series-text", tally(score, target)));
      if (start && !score.counted) {
        box.appendChild(make("div", "series-text",
          "These 10 games show how you do today, so every new version has something to beat."));
      }
      // A new opponent starts at 0, which looks like a reset unless it's said.
      const done = app.meta.policies.filter((p) =>
        p !== policy && p.score && p.score.counted >= p.games_to_play);
      if (!score.counted && done.length) {
        box.appendChild(make("div", "series-text",
          "This is a different AI version, so its count starts at 0. Already finished: "
          + `${done.map((p) => `${p.label} (you won ${p.score.you} of ${p.score.counted})`).join(", ")}.`));
      }
      if (score.counted < target && score.next_color !== app.side) {
        box.appendChild(make("div", "series-text",
          `${cap(score.next_color)} is up next, to keep the colors even.`));
      }
    }
    renderCountLine();
  }

  /* One line above the start button: will the game about to start count? */
  function renderCountLine() {
    const line = $("count-line");
    if (app.mode !== "solo") { line.textContent = ""; return; }
    const policy = policyById($("opponent-select").value);
    const why = !policy || !policy.score ? "it's a rule-based bot"
      : $("practice-check").checked ? "you marked it as practice"
      : $("rules-select").value !== app.meta.standard_rules ? "counted games use the standard rules"
      : isRemoteVisitor() ? "only games on the computer running the game count"
      : null;
    line.classList.toggle("counts", !why);
    if (why) {
      line.textContent = `Will be saved, but won't count: ${why}.`;
      return;
    }
    const number = policy.score.counted + 1;
    line.textContent = number > policy.games_to_play
      ? `Will be saved as extra game ${number}.`
      : `Counts as game ${number} of ${policy.games_to_play}.`;
  }

  /* Pick the opponent and the color for the next counted game. */
  function suggestNextGame() {
    const next = app.meta.next_game;
    if (!next || !policyById(next.policy_id) || app.mode !== "solo") return;
    $("opponent-select").value = next.policy_id;
    setSide(next.color);
    renderOpponentDetails();
  }

  // ------------------------------------------------ watching the folder

  async function refreshVersions() {
    let payload;
    try {
      payload = await call("GET", "/api/versions");
    } catch (error) {
      return; // the next look will tell
    }
    const before = JSON.stringify(app.meta.policies);
    app.meta.policies = payload.policies;
    app.meta.next_game = payload.next_game;
    app.meta.total = payload.total;
    renderTotal();
    app.versions = payload.versions;
    if (payload.restart_needed) {
      $("restart-later").hidden = false;
      askForRestart();
    }
    if (JSON.stringify(payload.policies) !== before) {
      renderOpponents();
      if (app.mode === "solo") renderOpponentDetails();
    }
    renderArrivals();
  }

  function keepLookingForVersions() {
    const look = () => {
      if (!$("screen-setup").hidden && !document.hidden && app.mode === "solo") refreshVersions();
    };
    setInterval(look, 3000);
    window.addEventListener("focus", look);
    document.addEventListener("visibilitychange", look);
  }

  async function openFolder(which) {
    try {
      const answer = await call("POST", "/api/open-folder", { which });
      if (!answer.opened) toast(`It's here: ${answer.folder}`);
    } catch (error) {
      toast(error.message, true);
    }
  }

  const arrivalKey = (row) => (row.state === "problem"
    ? `${row.file}: ${row.problem}` : row.fingerprint);

  function dismissArrival(row) {
    store(SEEN_KEY, [...new Set([...stored(SEEN_KEY, []), arrivalKey(row)])].slice(-200));
    renderArrivals();
  }

  /* The cards above the setup board: a game that was left open, and every AI
     version you haven't looked at yet, with what changed. */
  function renderArrivals() {
    const host = $("arrivals");
    const seen = new Set(stored(SEEN_KEY, []));
    const cards = [];
    if (app.mode === "solo") {
      if (app.unfinished) cards.push(unfinishedCard(app.unfinished));
      for (const row of app.versions) {
        if (row.state === "copying" || row.state === "testing" || !seen.has(arrivalKey(row))) {
          cards.push(arrivalCard(row));
        }
      }
    }
    // Rebuild only when something changed, so a button isn't replaced mid-click.
    const stamp = JSON.stringify([
      app.mode, app.unfinished && app.unfinished.game_id, app.versions, [...seen], app.meta.next_game,
    ]);
    if (host.dataset.stamp === stamp && host.childElementCount === cards.length) return;
    host.dataset.stamp = stamp;
    host.textContent = "";
    for (const card of cards) host.appendChild(card);
  }

  function cardButton(label, primary, handler) {
    const button = make("button", `btn small${primary ? " primary" : ""}`, label);
    button.type = "button";
    button.addEventListener("click", handler);
    return button;
  }

  function arrivalCard(row) {
    const problem = row.state === "problem";
    const waiting = row.state === "copying" || row.state === "testing";
    const card = make("div", `arrival${problem ? " bad" : waiting ? " quiet" : ""}`);
    const head = make("div", "arrival-head");
    head.appendChild(make("span", "arrival-tag",
      problem ? "Can't be played yet" : waiting ? "On its way" : "New AI version"));
    head.appendChild(make("span", "arrival-name", row.name));
    if (row.made && !waiting) head.appendChild(make("span", "arrival-date", plainDay(row.made)));
    card.appendChild(head);

    if (waiting) {
      card.appendChild(make("p", "arrival-text", row.state === "copying"
        ? "Waiting for the copy to finish."
        : "Playing a few quick test games to make sure it works."));
      return card;
    }
    const buttons = make("div", "arrival-actions");
    if (problem) {
      card.appendChild(make("p", "arrival-text", `${row.problem}.`.replace(/\.\.$/, ".")));
      card.appendChild(make("p", "arrival-text",
        "Fix it in the ai_versions folder and it's picked up by itself."));
      buttons.appendChild(cardButton("Open the folder", true, () => openFolder("ai_versions")));
      buttons.appendChild(cardButton("Hide this", false, () => dismissArrival(row)));
      card.appendChild(buttons);
      return card;
    }

    card.appendChild(make("div", "arrival-label", "What changed"));
    // What whoever made it says first, then what the files themselves show.
    for (const [texts, kind] of [[row.said, "arrival-list"], [row.changes, "arrival-list found"]]) {
      if (!texts.length) continue;
      const list = make("ul", row.said.length ? kind : "arrival-list");
      for (const text of texts) list.appendChild(make("li", null, text));
      card.appendChild(list);
    }
    for (const warning of row.warnings) card.appendChild(make("p", "arrival-warning", warning));
    const next = app.meta.next_game;
    if (next && next.series === "starting line") {
      const left = next.games_to_play - next.score.counted;
      if (left > 0) {
        card.appendChild(make("p", "arrival-text",
          `You have ${left} starting-line ${left === 1 ? "game" : "games"} left against `
          + `${next.name}. Finish those first if you can, so there's a clean before and after.`));
      }
    }
    buttons.appendChild(cardButton("Play it", true, () => {
      dismissArrival(row);
      $("opponent-select").value = row.policy_id;
      if (row.score) setSide(row.score.next_color);
      renderOpponentDetails();
    }));
    buttons.appendChild(cardButton("Got it", false, () => dismissArrival(row)));
    card.appendChild(buttons);
    return card;
  }

  // ---------------------------------------------- a game that was left open

  async function findUnfinishedGame() {
    const id = stored(SOLO_KEY, null);
    if (!id) return;
    try {
      const game = await call("GET", `/api/games/${id}`);
      if (game.board.terminal || game.recording.already_saved) store(SOLO_KEY, null);
      else app.unfinished = game;
    } catch (error) {
      store(SOLO_KEY, null); // the server was restarted, so the game is gone
    }
  }

  function unfinishedCard(game) {
    const card = make("div", "arrival");
    const head = make("div", "arrival-head");
    head.appendChild(make("span", "arrival-tag", "Unfinished game"));
    head.appendChild(make("span", "arrival-name", `Against ${game.opponent.name}`));
    card.appendChild(head);
    card.appendChild(make("p", "arrival-text",
      `You're ${cap(game.human_player)}, ${game.board.total_moves} moves in. `
      + "It's only saved once it's finished."));
    const buttons = make("div", "arrival-actions");
    buttons.appendChild(cardButton("Continue", true, () => enterGame(game)));
    buttons.appendChild(cardButton("Drop it", false, () => {
      call("DELETE", `/api/games/${game.game_id}`).catch(() => {});
      store(SOLO_KEY, null);
      app.unfinished = null;
      renderArrivals();
    }));
    card.appendChild(buttons);
    return card;
  }

  // ------------------------------------------------------------- my games

  const ENDINGS = {
    flag_capture: "flag captured",
    opponent_no_legal_move: "no moves left",
    both_no_legal_move_draw: "neither side could move",
    battleless_move_limit_draw: "too long without a fight",
    absolute_move_limit_draw: "move limit reached",
  };
  const RESULTS = { won: "You won", lost: "The AI won", drew: "Draw" };

  async function openMyGames() {
    showScreen("screen-games");
    try {
      renderMyGames(await call("GET", "/api/my-games"));
    } catch (error) {
      toast(error.message, true);
    }
  }

  function renderMyGames(payload) {
    const board = $("scoreboard");
    board.textContent = "";
    if (!payload.scoreboard.length) {
      board.appendChild(make("p", "hint", "No games against an AI version yet. Finish one and it shows up here."));
    } else {
      const table = make("table", "score-table");
      const head = table.appendChild(make("thead")).appendChild(make("tr"));
      for (const title of ["AI version", "You won", "AI won", "Draws"]) {
        head.appendChild(make("th", null, title));
      }
      const body = table.appendChild(make("tbody"));
      for (const line of payload.scoreboard) {
        const row = body.appendChild(make("tr"));
        const name = row.appendChild(make("td", "score-name"));
        name.appendChild(make("div", null, line.name));
        const extra = line.not_counted ? ` ${line.not_counted} more didn't count.` : "";
        name.appendChild(make("div", "score-note",
          `${line.counted} of ${line.games_to_play} played. ${line.verdict.replace(/\.$/, "")}.${extra}`));
        for (const value of [line.you, line.ai, line.draws]) {
          row.appendChild(make("td", "score-number", String(value)));
        }
      }
      const { total } = payload;
      const all = body.appendChild(make("tr", "score-total"));
      const label = all.appendChild(make("td", "score-name"));
      label.appendChild(make("div", null, "Every game you've finished"));
      label.appendChild(make("div", "score-note",
        `${total.games} in total, counting practice, bots and games with a move taken back.`));
      for (const value of [total.you, total.ai, total.draws]) {
        all.appendChild(make("td", "score-number", String(value)));
      }
      board.appendChild(table);
    }
    $("goal-line").textContent =
      `The goal: over ${payload.goal.games} counted games, you win ${payload.goal.your_wins} at most.`;

    const list = $("games-list");
    list.textContent = "";
    if (!payload.games.length) list.appendChild(make("p", "hint", "Nothing saved yet."));
    for (const game of payload.games) list.appendChild(gameRow(game));

    const drive = payload.drive;
    $("games-place").textContent = !drive.found
      ? "Kept in the my_games folder on this computer."
      : drive.problem
        ? `Kept on this computer. ${drive.waiting} still to copy to Google Drive (${drive.problem}).`
        : "Kept in the my_games folder on this computer, with a copy in Google Drive for the Mac mini.";
  }

  function gameRow(game) {
    const row = make("div", "game-row");
    row.appendChild(make("div", "game-number", String(game.number)));
    const body = row.appendChild(make("div", "game-body"));
    if (game.unreadable) {
      body.appendChild(make("div", null, `${game.file} can't be read`));
      body.appendChild(make("div", "game-meta", game.unreadable));
      return row;
    }
    row.classList.add(game.you);
    body.appendChild(make("div", null, `${RESULTS[game.you]} against ${game.name}`));
    const when = new Date(game.finished_utc).toLocaleString([], {
      month: "short", day: "numeric", hour: "numeric", minute: "2-digit",
    });
    body.appendChild(make("div", "game-meta",
      `${when}. You were ${cap(game.color)}, ${game.moves} moves, ${ENDINGS[game.ending] || game.ending}.`));
    if (!game.counts) {
      body.appendChild(make("div", "game-meta", `Doesn't count: ${game.why_not.join(", ")}.`));
    }
    return row;
  }

  // ==================================================================
  //  WIRING
  // ==================================================================

  function fillSelect(select, entries, valueKey, labelFn) {
    select.textContent = "";
    const groups = new Map();
    for (const entry of entries) {
      const groupName = entry.tier || "";
      if (!groups.has(groupName)) groups.set(groupName, []);
      groups.get(groupName).push(entry);
    }
    for (const [groupName, members] of groups) {
      const host = groupName
        ? select.appendChild(Object.assign(document.createElement("optgroup"), {
            label: (app.meta.policy_groups || {})[groupName] || groupName,
          }))
        : select;
      for (const entry of members) {
        const option = document.createElement("option");
        option.value = entry[valueKey];
        option.textContent = labelFn(entry);
        option.disabled = entry.state === "testing";
        host.appendChild(option);
      }
    }
  }

  function wireSetupScreen() {
    $("side-picker").addEventListener("click", (event) => {
      const button = event.target.closest(".seg");
      if (!button || button.disabled) return;
      setSide(button.dataset.side);
      renderOpponentDetails();
    });

    $("opponent-select").addEventListener("change", renderOpponentDetails);
    $("practice-check").addEventListener("change", renderCountLine);

    $("rules-select").addEventListener("change", (event) => {
      const chosen = app.meta.rules_presets.find((r) => r.key === event.target.value);
      $("rules-hint").textContent = chosen ? chosen.note : "";
      renderCountLine();
    });

    $("setup-source").addEventListener("change", (event) => {
      app.setupSource = event.target.value;
      const source = app.meta.setup_sources.find((s) => s.key === app.setupSource);
      $("source-hint").textContent = source
        ? source.detail
        : "Place all 40 pieces yourself. Your back rows are furthest from the lakes.";
      $("editor-tools").hidden = app.setupSource !== "manual";
      $("seed-row").hidden = app.setupSource === "manual";
      if (app.setupSource === "manual") {
        app.placements = new Map();
        app.rolled = null;
        renderSetupBoard();
        renderTray();
      } else {
        // the preview must always show the source it claims to; a stale board
        // from the previous source is exactly the mismatch bug
        rollSetup();
      }
    });

    $("roll-btn").addEventListener("click", rollSetup);
    $("revert-btn").addEventListener("click", revertEdits);
    wireSetupPointer();
    $("seed-input").addEventListener("change", () => {
      if (app.setupSource !== "manual") rollSetup();
    });
    $("autofill-btn").addEventListener("click", autofill);
    $("mirror-btn").addEventListener("click", mirror);
    $("clear-btn").addEventListener("click", () => {
      app.placements = new Map();
      app.trayType = null;
      renderSetupBoard();
      renderTray();
    });
    $("start-btn").addEventListener("click", () => {
      if (app.mode === "lan" && app.lan.token) sendSetup();
      else startGame();
    });
  }

  function wireMultiplayer() {
    for (const picker of modePickers()) {
      picker.addEventListener("click", (event) => {
        const button = event.target.closest(".seg");
        if (button) setMode(button.dataset.mode);
      });
    }

    $("lan-side").addEventListener("click", (event) => {
      const button = event.target.closest(".seg");
      if (!button) return;
      app.lan.hostSide = button.dataset.side;
      for (const seg of $("lan-side").children) seg.classList.toggle("active", seg === button);
    });

    $("lan-rules").addEventListener("change", (event) => {
      const chosen = app.meta.rules_presets.find((preset) => preset.key === event.target.value);
      $("lan-rules-hint").textContent = chosen ? chosen.note : "";
    });

    $("host-btn").addEventListener("click", hostMatch);
    $("refresh-btn").addEventListener("click", refreshLobby);
    $("joincode-btn").addEventListener("click", () => joinMatch($("join-code").value));
    $("join-code").addEventListener("keydown", (event) => {
      if (event.key === "Enter") joinMatch($("join-code").value);
    });
    $("wait-leave").addEventListener("click", leaveMatch);
    $("banner-leave").addEventListener("click", leaveMatch);

    // A tab that comes back from the background may have had its poll killed
    // by the browser, or be holding one open on a connection the phone quietly
    // dropped while it was locked. Either way the current position is wanted
    // now, so the poll is restarted rather than waited for - and the same goes
    // for the network coming back and for a page restored from the back cache.
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) restartPolling();
    });
    window.addEventListener("online", () => restartPolling());
    window.addEventListener("pageshow", (event) => {
      if (event.persisted) restartPolling();
    });
  }

  function wireWatchScreen() {
    $("watch-start-btn").addEventListener("click", startWatching);
    $("watch-play-btn").addEventListener("click", toggleWatchPlay);
    $("watch-step-btn").addEventListener("click", stepWatch);
    $("watch-leave-btn").addEventListener("click", () => {
      stopWatching();
      // The server keeps a bounded table of these; dropping it on the way out
      // means a watcher who tries several pairings does not evict their own.
      if (app.game && app.game.game_id) {
        call("DELETE", `/api/spectate/${app.game.game_id}`).catch(() => {});
      }
      setMode("watch");
    });
    $("watch-speed").addEventListener("click", (event) => {
      const button = event.target.closest(".seg");
      if (!button) return;
      app.watch.plies = Number(button.dataset.plies);
      for (const seg of $("watch-speed").children) {
        seg.classList.toggle("active", seg === button);
      }
    });
  }

  function wireGameScreen() {
    wireBoardPointer();
    $("resetview-btn").addEventListener("click", resetView);
    $("flat-btn").addEventListener("click", () => { view.flat = !view.flat; applyView(); });

    $("undo-btn").addEventListener("click", undo);
    $("newgame-btn").addEventListener("click", () => {
      // In a match this button gives up the seat, which is a different thing
      // from starting another solo game: the other player has to be told.
      if (app.game && app.game.mode === "match") {
        leaveMatch();
        return;
      }
      const solo = app.game && app.game.mode === "solo" ? app.game : null;
      const open = solo && !solo.board.terminal && !solo.recording.already_saved;
      if (open && solo.board.total_moves > 1
          && !window.confirm("Leave this game? A game you don't finish isn't saved.")) return;
      if (solo) {
        store(SOLO_KEY, null);
        if (!solo.board.terminal) call("DELETE", `/api/games/${solo.game_id}`).catch(() => {});
      }
      app.startEpoch += 1;
      $("overlay").hidden = true;
      applySoloChrome();
      showScreen("screen-setup");
      clearSetupError();
      // After a game that counted, line up the next one: same opponent or the
      // newest version, and the other color.
      const saved = solo && solo.recording.saved;
      if (saved && saved.counts) refreshVersions().then(suggestNextGame);
    });
    $("again-btn").addEventListener("click", () => {
      // `newgame-btn` is hidden while watching, so the overlay is the only way
      // back and has to make the trip itself.
      if (app.game && app.game.mode === "watch") $("watch-leave-btn").click();
      else $("newgame-btn").click();
    });
    $("review-btn").addEventListener("click", () => {
      app.reviewing = true;
      $("overlay").hidden = true;
      renderBoard();
      setStatus("Every piece revealed. Nothing is hidden any more.");
    });

    $("tabs").addEventListener("click", (event) => {
      const tab = event.target.closest(".tab");
      if (!tab) return;
      for (const button of $("tabs").children) button.classList.toggle("active", button === tab);
      for (const panel of document.querySelectorAll(".tab-panel")) {
        panel.hidden = panel.dataset.panel !== tab.dataset.tab;
      }
    });

    $("show-behavior").addEventListener("change", (event) => {
      app.showBehavior = event.target.checked;
      renderLog();
    });

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") clearSelection();
      if (event.key === "r" && !event.metaKey && !event.ctrlKey && !$("screen-game").hidden) {
        if (document.activeElement === document.body) resetView();
      }
      if (event.key === "u" && (event.metaKey || event.ctrlKey)) {
        event.preventDefault();
        undo();
      }
    });
  }

  // ----------------------------------------------------------------- boot

  /* The page is read from disk each time, the program behind it isn't. After an
     update the old program keeps running until it is restarted, and it can't do
     what this page promises, so say that instead of starting a game. */
  function askForRestart() {
    if (app.askedForRestart) return;
    app.askedForRestart = true;
    $("restart").hidden = false;
    const look = setInterval(async () => {
      try {
        const meta = await call("GET", "/api/meta");
        if (meta.restart_needed === false) window.location.reload();
      } catch (error) { /* it's restarting */ }
    }, 1500);
    $("restart-later").addEventListener("click", () => {
      clearInterval(look);
      $("restart").hidden = true;
    });
  }

  async function boot() {
    try {
      app.meta = await call("GET", "/api/meta");
    } catch (error) {
      document.body.innerHTML =
        `<p style="padding:40px;color:#ffd9d5">Could not reach the server: ${error.message}</p>`;
      return;
    }
    // A program from before this check existed can't run this page at all.
    if (app.meta.restart_needed === undefined) {
      askForRestart();
      return;
    }

    // Wire before the initial change dispatches below, so those events run the
    // real handlers: they set the hint lines and roll the first preview.
    applyView();
    wireSetupScreen();
    wireGameScreen();
    wireMultiplayer();
    wireWatchScreen();
    $("open-games-btn").addEventListener("click", () => openFolder("my_games"));

    try {
      $("lan-name").value = localStorage.getItem(NAME_KEY) || "";
    } catch (error) { /* no stored name; the placeholder covers it */ }

    renderOpponents();
    // Two different sides to watch by default: the newest version against the
    // one before it. The same AI on both sides would play one fixed game.
    const pair = app.meta.policies.filter((p) => ["versions", "current", "older"].includes(p.tier));
    if (pair.length >= 2) {
      $("watch-red-select").value = pair[0].policy_id;
      $("watch-blue-select").value = pair[1].policy_id;
    }
    const next = app.meta.next_game;
    $("opponent-select").value = next ? next.policy_id : "tactical_rule_based";
    if (next) {
      app.side = next.color;
      for (const seg of $("side-picker").children) {
        seg.classList.toggle("active", seg.dataset.side === app.side);
      }
    }

    fillSelect($("rules-select"), app.meta.rules_presets, "key", (r) => r.label);
    $("rules-select").dispatchEvent(new Event("change"));
    fillSelect($("watch-rules-select"), app.meta.rules_presets, "key", (r) => r.label);
    fillSelect($("lan-rules"), app.meta.rules_presets, "key", (r) => r.label);
    $("lan-rules").value = "training"; // two people keep the rules they always had
    $("lan-rules").dispatchEvent(new Event("change"));

    if (!app.meta.library_available) {
      const option = $("setup-source").querySelector('option[value="library"]');
      if (option) option.disabled = true;
      $("setup-source").value = "bank";
      app.setupSource = "bank";
    }
    // rolls the first preview via the change handler
    $("setup-source").dispatchEvent(new Event("change"));
    renderOpponentDetails();
    await findUnfinishedGame();
    await refreshVersions();
    keepLookingForVersions();

    await resumeSeat();

    // A second device on a `--lan` server is here to play the person who
    // started it, so it opens on the lobby rather than on a game against the
    // engine that its owner would have to notice and back out of. The host
    // machine keeps the solo screen it always had, and a seat resumed above
    // has already put the page where it belongs.
    if (!app.lan.token && app.meta.network && app.meta.network.lan_enabled && isRemoteVisitor()) {
      setMode("lan");
    }
  }

  /* Whether this page was opened from another device: anything but the
     loopback names is a phone or laptop that dialled the address the host
     read out. The host opening its own LAN address counts too, which is
     harmless - the lobby is one tap from the solo screen either way. */
  function isRemoteVisitor() {
    return !["localhost", "127.0.0.1", "[::1]", ""].includes(location.hostname);
  }

  /* A reload, a locked phone or a closed lid must not cost the game. If this
     browser still holds a seat token, ask the server whether that seat is
     still real and sit straight back down; if it is not, forget it quietly and
     leave the player on the setup screen. */
  async function resumeSeat() {
    const saved = loadSeat();
    if (!saved || !saved.code || !saved.token) return;
    app.lan.code = saved.code;
    app.lan.token = saved.token;
    try {
      const payload = await lanCall("GET", "");
      applyMatch(payload);
      toast(`Back in match ${payload.match_id}`);
    } catch (error) {
      forgetSeat();
    }
  }

  boot();
})();
