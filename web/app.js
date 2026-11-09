/* Will He Play? - React front end (React 18 UMD + htm, no build step). Data: GET /api/board */
const { useState, useEffect, useMemo } = React;
const html = htm.bind(React.createElement);

const HEADSHOT = id => `https://cdn.nba.com/headshots/nba/latest/260x190/${id}.png`;
const HEADSHOT_FALLBACK = "https://cdn.nba.com/headshots/nba/latest/260x190/fallback.png";
const LOGO = id => `https://cdn.nba.com/logos/nba/${id}/global/L/logo.svg`;
const SHORT = { Questionable: "Q", Doubtful: "D", Out: "OUT", Probable: "P", Available: "AVAIL", Cleared: "CLEARED" };
const POLL_MS = 5000;   // the server rescores as soon as each 15-minute report is published; this just picks it up

const clock = iso => iso ? new Date(iso).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }) : "";
const pct = p => p == null ? "" : p < 0.01 ? "<1%" : p > 0.99 ? ">99%" : `${Math.round(p * 100)}%`;
const tone = p => p == null ? "none" : p >= 0.7 ? "high" : p >= 0.35 ? "mid" : p >= 0.08 ? "low" : "min";

function Headshot({ id, name }) {
  const [src, setSrc] = useState(HEADSHOT(id));
  return html`<div class="headshot"><img src=${src} alt=${name} loading="lazy"
    onError=${() => src !== HEADSHOT_FALLBACK && setSrc(HEADSHOT_FALLBACK)} /></div>`;
}

function StatusChip({ status, path }) {
  const trail = path && path.length > 1 ? path.slice(0, -1).map(s => SHORT[s] || s).join(" → ") + " → " : "";
  return html`<span class="chip chip-${status.toLowerCase()}" title=${(path || [status]).join(" → ")}>
    ${trail ? html`<span class="chip-trail">${trail}</span>` : null}${SHORT[status] || status}</span>`;
}

function Why({ text }) {
  if (!text) return null;
  return html`<span class="why" tabIndex="0" role="button" aria-label=${"Why: " + text}>?
    <span class="why-tip" role="tooltip">${text}</span></span>`;
}

function Meter({ p, why }) {
  return html`<div class="meter meter-${tone(p)}" role="meter" aria-valuemin="0" aria-valuemax="100"
      aria-valuenow=${Math.round(p * 100)} aria-label="Chance to play">
    <div class="meter-value">${pct(p)}<${Why} text=${why} /></div>
    <div class="meter-track"><div class="meter-fill" style=${{ width: `${Math.max(2, p * 100)}%` }}></div></div>
  </div>`;
}

function Result({ result, minutes }) {
  if (!result) return null;
  return result === "played"
    ? html`<span class="result result-played">Played ${Math.round(minutes)} min</span>`
    : html`<span class="result result-dnp">Did not play</span>`;
}

function PlayerRow({ pl }) {
  return html`<li class=${"player" + (pl.upgraded ? " player-upgraded" : "")}>
    <${Headshot} id=${pl.person_id} name=${pl.name} />
    <div class="player-main">
      <div class="player-name">${pl.name}</div>
      <div class="player-reason">${pl.reason || "—"}</div>
      <div class="player-tags"><${StatusChip} status=${pl.status} path=${pl.path} /><${Result} result=${pl.result} minutes=${pl.minutes} /></div>
    </div>
    <div class="player-chance">
      ${pl.upgraded
        ? html`<div class="upgraded-note">${pl.status === "Cleared" ? "Off the report" : "Upgraded to Available"}</div>`
        : html`<${Meter} p=${pl.p_play} why=${pl.why} />`}
    </div>
  </li>`;
}

function TeamColumn({ team }) {
  if (!team.players.length) return html`<section class="team"></section>`;
  return html`<section class="team">
    <div class="team-label"><img src=${LOGO(team.team_id)} alt="" />${team.name}</div>
    <ul class="players">${team.players.map(pl => html`<${PlayerRow} key=${pl.person_id} pl=${pl} />`)}</ul>
  </section>`;
}

function TeamHead({ team }) {
  return html`<div class="side">
    <img src=${LOGO(team.team_id)} alt="" />
    <span class="nick">${team.name}</span>
    ${team.score != null ? html`<span class="score">${team.score}</span>` : null}
  </div>`;
}

function GameCard({ game }) {
  const [away, home] = game.teams;
  const live = game.state === "live", final = game.state === "final";
  return html`<article class="game">
    <header class="game-head">
      <${TeamHead} team=${away} />
      <div class="mid">
        <span class="at">at</span>
        <span class=${"state state-" + game.state}>${live ? html`<i class="dot"></i>` : null}
          ${final ? "Final" : live ? game.status_text || "Live" : game.tip_et}</span>
      </div>
      <${TeamHead} team=${home} />
    </header>
    ${away.players.length || home.players.length
      ? html`<div class="teams"><${TeamColumn} team=${away} /><${TeamColumn} team=${home} /></div>` : null}
  </article>`;
}

const STATUS_ORDER = { Doubtful: 0, Questionable: 1, Probable: 2, Available: 3, Cleared: 4 };
const COLUMNS = [
  { key: "team", label: "Team", value: r => r.team.name },
  { key: "name", label: "Player", value: r => r.pl.name },
  { key: "status", label: "Status", value: r => STATUS_ORDER[r.pl.status] ?? 9 },
  { key: "reason", label: "Injury", value: r => (r.pl.reason || "").toLowerCase() },
  { key: "time", label: "Game", value: r => r.game.tip_utc + r.game.game_id },
  { key: "p", label: "Play %", value: r => r.pl.p_play },
];

function ListView({ games }) {
  const [sort, setSort] = useState({ key: "p", dir: 1 });     // default: least likely to play first
  const rows = useMemo(() => {
    const out = games.flatMap(game => game.teams.flatMap(team => team.players.map(pl => ({
      game, team, pl, opp: game.teams.find(t => t !== team) }))));
    const col = COLUMNS.find(c => c.key === sort.key);
    return out.sort((a, b) => {
      const x = col.value(a), y = col.value(b);
      if (x == null || y == null) return x == null ? (y == null ? 0 : 1) : -1;   // no % (upgraded) always last
      return (x < y ? -1 : x > y ? 1 : 0) * sort.dir || a.pl.name.localeCompare(b.pl.name);
    });
  }, [games, sort]);
  const click = key => setSort(s => ({ key, dir: s.key === key ? -s.dir : 1 }));
  return html`<div class="table-wrap"><table class="list">
    <thead><tr>${COLUMNS.map(c => html`<th key=${c.key} class=${"col-" + c.key + (sort.key === c.key ? " sorted" : "")}
        aria-sort=${sort.key === c.key ? (sort.dir > 0 ? "ascending" : "descending") : "none"}>
      <button onClick=${() => click(c.key)}>${c.label}<span class="arrow">${sort.key === c.key ? (sort.dir > 0 ? "▲" : "▼") : ""}</span></button>
    </th>`)}</tr></thead>
    <tbody>${rows.map(({ game, team, pl, opp }) => html`<tr key=${game.game_id + pl.person_id} class=${pl.upgraded ? "row-upgraded" : ""}>
      <td class="col-team"><span class="cell-team"><img src=${LOGO(team.team_id)} alt="" />${team.name}</span></td>
      <td class="col-name"><span class="cell-player"><${Headshot} id=${pl.person_id} name=${pl.name} />${pl.name}</span></td>
      <td class="col-status"><${StatusChip} status=${pl.status} path=${pl.path} /></td>
      <td class="col-reason">${pl.reason || "—"}</td>
      <td class="col-time"><div>${team.side === "away" ? "at" : "vs"} ${opp.name}</div>
        <div class="sub">${game.state === "final" ? "Final" : game.state === "live" ? "Live" : game.tip_et}</div></td>
      <td class="col-p">${pl.upgraded ? html`<span class="sub">${pl.status === "Cleared" ? "Off report" : "Available"}</span>`
        : html`<span class=${"pval meter-" + tone(pl.p_play)}><span class="meter-value">${pct(pl.p_play)}</span><${Why} text=${pl.why} /></span>`}
        <${Result} result=${pl.result} minutes=${pl.minutes} /></td>
    </tr>`)}</tbody>
  </table></div>`;
}

function StatusBar({ status, board }) {
  if (status.finished && !status.ok && !status.running)
    return html`<span class="pill pill-error" title=${status.error}>Update failed at ${clock(status.finished)}</span>`;
  if (!board.updated_et) return html`<span class="pill"><i class="dot dot-busy"></i>Loading today's reports…</span>`;
  return html`<span class="pill"><i class=${"dot" + (status.running ? " dot-busy" : "")}></i>
    ${board.latest_report_et ? `Injury report ${clock(board.latest_report_et)}` : `Updated ${clock(board.updated_et)}`}</span>`;
}

function App() {
  const [data, setData] = useState(null);
  const [query, setQuery] = useState("");
  const [view, setView] = useState(() => { try { return localStorage.getItem("view") || "schedule"; } catch { return "schedule"; } });
  useEffect(() => { try { localStorage.setItem("view", view); } catch {} }, [view]);

  useEffect(() => {
    let stop = false;
    const load = () => fetch("/api/board").then(r => r.json()).then(d => !stop && setData(d)).catch(() => {});
    load();
    const t = setInterval(load, POLL_MS);
    return () => { stop = true; clearInterval(t); };
  }, []);

  const games = useMemo(() => {
    if (!data) return [];
    const q = query.trim().toLowerCase();
    if (!q) return data.board.games;
    return data.board.games.map(g => ({
      ...g, teams: g.teams.map(t => ({
        ...t, players: t.players.filter(pl => pl.name.toLowerCase().includes(q) || t.name.toLowerCase().includes(q)
          || t.code.toLowerCase() === q)
      }))
    })).filter(g => g.teams.some(t => t.players.length));
  }, [data, query]);

  const date = data ? new Date(data.today + "T12:00:00").toLocaleDateString([], { weekday: "long", month: "long", day: "numeric" }) : "";
  return html`<div class="page">
    <header class="top">
      <div class="brand"><span class="ball">🏀</span><div><h1>Will He Play?</h1><div class="date">${date}</div></div></div>
      ${data ? html`<${StatusBar} status=${data.status} board=${data.board} />` : null}
    </header>
    <div class="controls">
      <input class="search" type="search" placeholder="Search player or team" value=${query}
        onInput=${e => setQuery(e.target.value)} />
      <div class="switch" role="tablist">${["schedule", "list"].map(v => html`<button key=${v} role="tab"
        aria-selected=${view === v} class=${view === v ? "on" : ""} onClick=${() => setView(v)}>${v === "schedule" ? "Schedule" : "List"}</button>`)}</div>
    </div>
    ${!data ? html`<p class="empty big">Loading…</p>`
      : !data.board.games.length ? html`<p class="empty big">${data.board.updated_et ? "No games today." : "Fetching today's schedule and injury reports…"}</p>`
      : !games.length ? html`<p class="empty big">No matches.</p>`
      : view === "list" ? html`<main><${ListView} games=${games} /></main>`
      : html`<main class="games">${games.map(g => html`<${GameCard} key=${g.game_id} game=${g} />`)}</main>`}
  </div>`;
}

ReactDOM.createRoot(document.getElementById("root")).render(html`<${App} />`);
