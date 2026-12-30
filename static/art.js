/* Board and piece artwork, drawn as inline SVG.
 *
 * Everything here is generated geometry - no external images, no fonts beyond
 * the system stack, nothing fetched. That keeps the page self-contained and
 * keeps the artwork a pure function of the piece type, so a hidden piece
 * cannot accidentally be drawn from data the client was never given.
 *
 * The rank emblems are original silhouettes in the Napoleonic register the
 * game is set in. They are decoration: the number in the corner is the piece's
 * combat rank and is the authoritative reading.
 */
(() => {
  "use strict";

  const svg = (viewBox, body, extra) =>
    `<svg viewBox="${viewBox}" xmlns="http://www.w3.org/2000/svg" ${extra || ""}>${body}</svg>`;

  // ------------------------------------------------------------- emblems

  /* Each emblem is drawn in a 64x64 box. `.ink` is the silhouette and takes
     the card's foreground colour; `.gilt` is the gold trim. */
  const EMBLEMS = {
    // Plumed bicorne with a star: the commander in chief.
    marshal: `
      <path class="gilt" d="M32 3c7 5 10 12 7 20-2-5-6-8-10-9 4-3 5-7 3-11z"/>
      <path class="ink" d="M4 45C7 25 17 15 32 15s25 10 28 30c-2 4-7 5-10 3-5-4-11-6-18-6s-13 2-18 6c-3 2-8 1-10-3z"/>
      <path class="ink" style="opacity:.5" d="M4 45c8 7 17 11 28 11s20-4 28-11c-1 6-3 9-7 12-6 4-13 6-21 6s-15-2-21-6c-4-3-6-6-7-12z"/>
      <circle class="gilt" cx="32" cy="34" r="5"/>
      <circle class="ink" cx="32" cy="34" r="2.2"/>`,

    // Plain bicorne worn athwart.
    general: `
      <path class="ink" d="M3 43C8 24 18 16 32 16s24 8 29 27c-3 4-8 4-11 2-5-3-11-5-18-5s-13 2-18 5c-3 2-8 2-11-2z"/>
      <path class="ink" style="opacity:.5" d="M3 43c9 8 18 12 29 12s20-4 29-12c-1 6-4 10-8 13-6 4-13 6-21 6s-15-2-21-6c-4-3-7-7-8-13z"/>
      <circle class="gilt" cx="32" cy="35" r="4.5"/>`,

    // Shako with a tall plume.
    colonel: `
      <path class="gilt" d="M32 2c5 6 6 13 3 19h-6c-3-6-2-13 3-19z"/>
      <path class="ink" d="M21 22h22l3 26H18z"/>
      <rect class="ink" x="14" y="46" width="36" height="8" rx="3"/>
      <path class="gilt" d="M24 28h16v4H24zm0 9h16v3H24z"/>`,

    // Shako, no plume.
    major: `
      <path class="ink" d="M21 18h22l3 30H18z"/>
      <rect class="ink" x="14" y="46" width="36" height="8" rx="3"/>
      <path class="gilt" d="M23 26h18v4H23z"/>
      <circle class="gilt" cx="32" cy="38" r="4"/>`,

    // Peaked campaign cap.
    captain: `
      <path class="ink" d="M12 40c2-15 10-23 20-23s18 8 20 23z"/>
      <path class="ink" d="M8 41h48c0 5-3 8-8 8H16c-5 0-8-3-8-8z"/>
      <path class="gilt" d="M12 40h40v-4H12z"/>
      <circle class="gilt" cx="32" cy="28" r="4"/>`,

    // Crossed sabres.
    lieutenant: `
      <path class="ink" d="M13 12c12 6 27 21 37 37l-4 3C36 36 22 22 10 16z"/>
      <path class="ink" d="M51 12c-12 6-27 21-37 37l4 3c10-16 24-30 36-36z"/>
      <rect class="gilt" x="8" y="44" width="13" height="5" rx="2.5" transform="rotate(-45 14 46)"/>
      <rect class="gilt" x="43" y="44" width="13" height="5" rx="2.5" transform="rotate(45 50 46)"/>`,

    // Three chevrons.
    sergeant: `
      <path class="ink" d="M32 14 55 36h-9L32 24 18 36H9z"/>
      <path class="ink" d="M32 28 55 50h-9L32 38 18 50H9z"/>
      <path class="gilt" d="M32 42 51 58H43L32 49 21 58h-8z"/>`,

    // Pickaxe: the only piece that clears a bomb.
    miner: `
      <path class="ink" d="M6 26c9-11 21-16 26-16s17 5 26 16l-4 5c-8-9-17-13-22-13s-14 4-22 13z"/>
      <rect class="gilt" x="29" y="18" width="6" height="40" rx="3"/>
      <circle class="ink" cx="32" cy="22" r="5"/>`,

    // Spyglass.
    scout: `
      <rect class="ink" x="6" y="34" width="26" height="13" rx="5" transform="rotate(-28 19 40)"/>
      <rect class="ink" x="28" y="20" width="30" height="16" rx="6" transform="rotate(-28 43 28)"/>
      <circle class="gilt" cx="53" cy="21" r="6"/>
      <circle class="gilt" cx="11" cy="45" r="4"/>`,

    // Cloaked figure with a domino mask.
    spy: `
      <path class="ink" d="M32 10c8 0 13 6 13 14 0 6-3 11-7 13l9 4c6 3 9 8 9 14H8c0-6 3-11 9-14l9-4c-4-2-7-7-7-13 0-8 5-14 13-14z"/>
      <path class="gilt" d="M21 22h22v6a5 5 0 0 1-5 5h-3l-3-3-3 3h-3a5 5 0 0 1-5-5z"/>`,

    // Bomb with a lit fuse.
    bomb: `
      <circle class="ink" cx="30" cy="38" r="20"/>
      <path class="ink" d="M36 19h9v7h-9z"/>
      <path class="gilt" d="M45 21c7-2 12 1 13 7-4-3-8-3-11 0z" fill="none" stroke-width="4" stroke-linecap="round"/>
      <path class="gilt" d="M56 6l2 6 6 2-6 2-2 6-2-6-6-2 6-2z"/>
      <ellipse cx="23" cy="31" rx="6" ry="4" fill="#fff" opacity=".25" transform="rotate(-30 23 31)"/>`,

    // Standard on a staff.
    flag: `
      <rect class="gilt" x="14" y="4" width="5" height="56" rx="2.5"/>
      <path class="ink" d="M19 8h36l-8 12 8 12H19z"/>
      <circle class="gilt" cx="16.5" cy="4" r="4"/>`,
  };

  const emblem = (name) =>
    svg("0 0 64 64", EMBLEMS[name] || "", 'class="emblem" aria-hidden="true"');

  // -------------------------------------------------------- piece backs

  /* What the opponent's pieces show you: a plain regimental back. No rank
     information exists in this markup, because the server never sent any. */
  const back = () =>
    svg(
      "0 0 64 90",
      `<rect x="3" y="3" width="58" height="84" rx="6" class="back-plate"/>
       <rect x="8" y="8" width="48" height="74" rx="4" class="back-inner"/>
       <path class="back-mark" d="M32 24c9 0 16 7 16 16v14c0 5-7 11-16 14-9-3-16-9-16-14V40c0-9 7-16 16-16z"/>
       <path class="back-mark" style="opacity:.55" d="M32 33l3.4 8.2 8.9.7-6.8 5.8 2.1 8.6L32 51.7l-7.6 4.6 2.1-8.6-6.8-5.8 8.9-.7z"/>`,
      'class="back-art" aria-hidden="true"'
    );

  // ------------------------------------------------------------ terrain

  /* Deterministic scatter so the field looks organic but never reshuffles
     between renders. */
  function rng(seed) {
    let state = seed >>> 0;
    return () => {
      state = (state * 1664525 + 1013904223) >>> 0;
      return state / 4294967296;
    };
  }

  const LAKE_ZONES = [
    { x: 200, y: 400 },
    { x: 600, y: 400 },
  ];

  function bushes() {
    const random = rng(20260818);
    const clumps = [];
    for (let i = 0; i < 34; i++) {
      const x = random() * 1000;
      const y = random() * 1000;
      // keep the water and the two lake pans clear
      if (y > 370 && y < 630) continue;
      const scale = 0.55 + random() * 0.9;
      let blobs = "";
      const count = 4 + Math.floor(random() * 5);
      for (let b = 0; b < count; b++) {
        const bx = (random() - 0.5) * 52 * scale;
        const by = (random() - 0.5) * 34 * scale;
        const br = (9 + random() * 11) * scale;
        blobs += `<circle cx="${bx.toFixed(1)}" cy="${by.toFixed(1)}" r="${br.toFixed(1)}"/>`;
      }
      let petals = "";
      for (let p = 0; p < 3; p++) {
        petals += `<circle class="bloom" cx="${((random() - 0.5) * 44 * scale).toFixed(1)}" cy="${(
          (random() - 0.5) * 28 * scale
        ).toFixed(1)}" r="${(2.4 * scale).toFixed(1)}"/>`;
      }
      clumps.push(
        `<g class="bush" transform="translate(${x.toFixed(1)} ${y.toFixed(1)})">${blobs}${petals}</g>`
      );
    }
    return clumps.join("");
  }

  function lakes(tag) {
    return LAKE_ZONES.map(({ x, y }) => `
      <g transform="translate(${x} ${y})">
        <path class="lake-rock" fill="#8a6a3f" d="M6 30C24 8 60 -2 104 2c42 4 78 16 92 34-10 12-30 16-58 16-40 0-92-6-132-22z"/>
        <path class="lake" fill="url(#riverPaint-${tag})" d="M10 40C26 18 62 8 104 12c40 4 76 16 88 34 8 26-6 60-32 82-26 22-64 36-100 34-32-2-52-18-56-46-4-30 0-58 6-76z"/>
        <path class="lake-shine" d="M40 52c16-12 42-18 68-14-22 4-44 12-58 24-10 8-14 16-12 24-8-12-6-26 2-34z"/>
      </g>`).join("");
  }

  /* Two terrains exist at once (the setup preview and the game board). Paint
     servers are referenced by id, so the ids have to be unique per instance -
     otherwise both `url(#riverPaint)` references resolve to the first one,
     which sits inside a `display:none` screen and paints nothing. */
  let terrainSerial = 0;

  function terrain(viewBox) {
    const tag = `t${++terrainSerial}`;
    return svg(
      viewBox || "0 0 1000 1000",
      `<defs>
        <linearGradient id="field-${tag}" x1="0" y1="0" x2="0.2" y2="1">
          <stop offset="0" stop-color="#c3bd63"/>
          <stop offset=".38" stop-color="#cdc76c"/>
          <stop offset=".62" stop-color="#c0bb60"/>
          <stop offset="1" stop-color="#b3ae57"/>
        </linearGradient>
        <linearGradient id="riverPaint-${tag}" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stop-color="#3ea0d4"/>
          <stop offset="1" stop-color="#1f6f9f"/>
        </linearGradient>
        <radialGradient id="vignette-${tag}" cx=".5" cy=".5" r=".72">
          <stop offset=".55" stop-color="#000" stop-opacity="0"/>
          <stop offset="1" stop-color="#000" stop-opacity=".3"/>
        </radialGradient>
      </defs>

      <rect width="1000" height="1000" fill="url(#field-${tag})"/>

      <g class="ground">
        <ellipse cx="180" cy="180" rx="220" ry="150"/>
        <ellipse cx="820" cy="300" rx="260" ry="160"/>
        <ellipse cx="300" cy="800" rx="280" ry="170"/>
        <ellipse cx="760" cy="880" rx="240" ry="140"/>
        <ellipse cx="520" cy="520" rx="300" ry="120"/>
      </g>

      <path class="river" fill="none" stroke="url(#riverPaint-${tag})" d="M-20 486C90 452 170 520 300 500S560 438 700 496s190 42 320 8"/>
      <path class="river-shine" d="M-20 478C90 444 170 512 300 492S560 430 700 488s190 42 320 8"/>

      ${lakes(tag)}
      ${bushes()}

      <rect width="1000" height="1000" fill="url(#vignette-${tag})"/>`,
      'class="terrain-art" preserveAspectRatio="none" aria-hidden="true"'
    );
  }

  // ------------------------------------------------------- border strip

  /* The rank reference printed along each player's edge of the board, as on
     the retail board. Decorative, and doubles as a legend. */
  function rankStrip(pieces) {
    return pieces
      .filter((piece) => piece.rank !== null)
      .map(
        (piece) => `
        <div class="oval" title="${piece.label} - rank ${piece.rank}">
          <div class="oval-art">${emblem(piece.name)}</div>
          <div class="oval-name">${piece.label}</div>
          <div class="oval-rank">${piece.glyph}</div>
        </div>`
      )
      .join("");
  }

  window.StrategoArt = { emblem, back, terrain, rankStrip };
})();
