// List view: every listed player in one sortable table.
import { useMemo, useState } from "react"
import { cn } from "@/lib/utils"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Headshot, LOGO, Result, StatusTag, TONE_TEXT, Why, pct, tone } from "@/components/board"
import type { Game, Player, Team } from "@/types"

interface Row { game: Game; team: Team; opp: Team; pl: Player }

const STATUS_ORDER: Record<string, number> = { Out: -1, Doubtful: 0, Questionable: 1, Probable: 2, Available: 3, Cleared: 4 }
const COLUMNS: { key: string; label: string; value: (r: Row) => string | number | null; className?: string }[] = [
  { key: "team", label: "team", value: r => r.team.name, className: "max-md:hidden" },
  { key: "name", label: "player", value: r => r.pl.name },
  { key: "status", label: "status", value: r => STATUS_ORDER[r.pl.status] ?? 9 },
  { key: "reason", label: "injury", value: r => (r.pl.reason || "").toLowerCase(), className: "max-lg:hidden" },
  { key: "time", label: "game", value: r => r.game.tip_utc + r.game.game_id, className: "max-sm:hidden" },
  // ruled out today counts as below any chance, so those players lead the default (least likely first) order
  { key: "p", label: "chance", value: r => r.pl.downgraded ? -1 : r.pl.p_play, className: "text-right" },
]

export function ListView({ games }: { games: Game[] }) {
  const [sort, setSort] = useState({ key: "p", dir: 1 })    // default: least likely to play first
  const rows = useMemo(() => {
    const out: Row[] = games.flatMap(game => game.teams.flatMap(team => team.players.map(pl => ({
      game, team, pl, opp: game.teams.find(t => t !== team)!,
    }))))
    const col = COLUMNS.find(c => c.key === sort.key)!
    return out.sort((a, b) => {
      const x = col.value(a), y = col.value(b)
      if (x == null || y == null) return x == null ? (y == null ? 0 : 1) : -1   // no % (upgraded) always last
      return (x < y ? -1 : x > y ? 1 : 0) * sort.dir || a.pl.name.localeCompare(b.pl.name)
    })
  }, [games, sort])
  const click = (key: string) => setSort(s => ({ key, dir: s.key === key ? -s.dir : 1 }))

  return (
    <div className="overflow-hidden rounded-lg border border-border bg-card">
      <Table>
        <TableHeader>
          <TableRow className="hover:bg-transparent">
            {COLUMNS.map(c => (
              <TableHead key={c.key} className={cn("h-9 px-0", c.className)}
                aria-sort={sort.key === c.key ? (sort.dir > 0 ? "ascending" : "descending") : "none"}>
                <button onClick={() => click(c.key)}
                  className={cn("flex h-full w-full items-center gap-1 px-2 text-xs font-normal outline-none focus-visible:text-foreground sm:px-3",
                    c.key === "p" && "justify-end",
                    sort.key === c.key ? "text-foreground" : "text-muted-foreground hover:text-foreground")}>
                  {c.label}<span className="w-2 text-[9px]">{sort.key === c.key ? (sort.dir > 0 ? "↑" : "↓") : ""}</span>
                </button>
              </TableHead>
            ))}
          </TableRow>
        </TableHeader>
        <TableBody>
          {rows.map(({ game, team, pl, opp }) => (
            <TableRow key={game.game_id + pl.person_id} className={cn("hover:bg-muted/50", (pl.upgraded || pl.downgraded) && "opacity-50")}>
              <TableCell className="px-2 sm:px-3 max-md:hidden">
                <span className="flex items-center gap-2"><img src={LOGO(team.team_id)} alt="" className="size-4" /><span className="text-purple">{team.code.toLowerCase()}</span></span>
              </TableCell>
              <TableCell className="px-2 sm:px-3">
                <span className="flex items-center gap-2.5 font-semibold">
                  <Headshot id={pl.person_id} className="size-7" />
                  <span className="whitespace-normal">{pl.name}</span>
                </span>
              </TableCell>
              <TableCell className="px-2 sm:px-3"><StatusTag status={pl.status} path={pl.path} /></TableCell>
              <TableCell className="px-2 sm:px-3 text-xs text-muted-foreground max-lg:hidden">{pl.reason || "—"}</TableCell>
              <TableCell className="px-2 sm:px-3 text-xs max-sm:hidden">
                <span className="text-muted-foreground">{team.side === "away" ? "@" : "vs"}</span> {opp.code}
                <span className="ml-2 text-accent">{game.state === "final" ? "final" : game.state === "live" ? "live" : game.tip_et}</span>
              </TableCell>
              <TableCell className="px-2 sm:px-3 text-right">
                {pl.upgraded || pl.downgraded || pl.p_play == null
                  ? <span className="text-xs text-muted-foreground">{pl.downgraded ? "ruled out" : pl.status === "Cleared" ? "off report" : "available"}</span>
                  : <span className={cn("inline-flex items-center gap-1.5 font-semibold tabular-nums", TONE_TEXT[tone(pl.p_play)])}>
                      {pct(pl.p_play)}<Why text={pl.why} />
                    </span>}
                {pl.result && <div className="mt-1"><Result result={pl.result} minutes={pl.minutes} /></div>}
              </TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
      <div className="border-t border-border px-3 py-2 text-xs text-muted-foreground">{rows.length} players · sorted by {COLUMNS.find(c => c.key === sort.key)!.label} {sort.dir > 0 ? "↑" : "↓"}</div>
    </div>
  )
}
