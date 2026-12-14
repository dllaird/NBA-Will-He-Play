/* Will He Play? - the board. Data: GET /api/board, polled every few seconds. */
import { useEffect, useMemo, useState } from "react"
import { Search } from "lucide-react"
import { cn } from "@/lib/utils"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { TooltipProvider } from "@/components/ui/tooltip"
import { GameCard } from "@/components/board"
import { ListView } from "@/components/list-view"
import type { BoardResponse, Game, ModelInfo } from "@/types"

// The board comes from server.py (/api/board). The hosted build (GitHub Pages, VITE_BOARD_URL=board.json) has no
// server: it reads a file with the same JSON, which publish.py replaces after every injury report.
const BOARD_URL: string = import.meta.env.VITE_BOARD_URL || "/api/board"
const HOSTED = BOARD_URL !== "/api/board"
const POLL_MS = HOSTED ? 20000 : 5000   // the board is rescored as each 15-minute report is published; this picks it up
// the hosted file is cached by GitHub for 10 minutes unless each poll asks for a new address
const boardUrl = () => HOSTED ? `${BOARD_URL}?t=${Math.floor(Date.now() / POLL_MS)}` : BOARD_URL
const clock = (iso?: string) => iso ? new Date(iso).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }) : ""

/** Which injury report the board reflects (or whether it is still loading / failed), shown in the top bar. */
function ReportStatus({ data }: { data: BoardResponse | null }) {
  const s = data?.status, b = data?.board
  let label = "", dot = "bg-p-high", busy = false
  if (!data) { label = "Connecting"; dot = "bg-p-mid"; busy = true }
  else if (s?.finished && !s.ok && !s.running) { label = `Update failed at ${clock(s.finished)}`; dot = "bg-p-min" }
  else if (!b?.updated_et) { label = "Loading today's reports"; dot = "bg-p-mid"; busy = true }
  else { label = b.latest_report_et ? `Injury report ${clock(b.latest_report_et)}` : `Updated ${clock(b.updated_et)}`; busy = !!s?.running }
  return (
    <span className="ml-auto flex min-w-0 items-center gap-2 pb-2 text-xs text-muted-foreground" title={s?.error}>
      <i className={cn("size-1.5 shrink-0 rounded-full", dot, busy && "animate-pulse")} />
      <span className="truncate">{busy ? "Updating · " : ""}{label}</span>
    </span>
  )
}

const MODEL_NAMES: Record<string, string> = { spline: "Spline", glm: "GLM", status: "Status only" }
const modelName = (n: string) => MODEL_NAMES[n] ?? n[0].toUpperCase() + n.slice(1)

/** Dropdown of the fitted models; switching it re-reads every player's chance from that model. */
function ModelPicker({ models, value, onChange }: { models: ModelInfo[]; value: string; onChange: (m: string) => void }) {
  return (
    <div className="flex items-center gap-2">
      <span className="text-xs text-muted-foreground">Model</span>
      <Select value={value} onValueChange={onChange}>
        <SelectTrigger aria-label="Model" className="h-10 min-w-40 rounded-lg border-border bg-card font-mono text-[13px]">
          <SelectValue />
        </SelectTrigger>
        <SelectContent className="rounded-lg border-border bg-popover font-mono">
          {models.map(m => (
            <SelectItem key={m.name} value={m.name} className="font-mono text-[13px]">
              <span>{modelName(m.name)}</span>
              {m.auc != null && <span className="ml-2 text-xs text-muted-foreground">AUC {m.auc.toFixed(3)} · log loss {m.log_loss?.toFixed(3)}</span>}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  )
}

function StatCard({ label, value, className }: { label: string; value: number; className?: string }) {
  return (
    <div className="rounded-lg border border-border bg-card px-4 py-3">
      <div className="text-xs text-muted-foreground">{label}</div>
      <div className={cn("mt-1 text-3xl font-semibold tabular-nums", className)}>{value}</div>
    </div>
  )
}

export default function App() {
  const [data, setData] = useState<BoardResponse | null>(null)
  const [query, setQuery] = useState("")
  // "tab" rather than the old "view" key, so everyone starts on the new default (list) once
  const [view, setView] = useState(() => { try { return localStorage.getItem("tab") || "list" } catch { return "list" } })
  useEffect(() => { try { localStorage.setItem("tab", view) } catch { /* private mode */ } }, [view])

  const [picked, setPicked] = useState(() => { try { return localStorage.getItem("model") || "" } catch { return "" } })
  useEffect(() => { try { if (picked) localStorage.setItem("model", picked) } catch { /* private mode */ } }, [picked])
  const models = data?.board.models ?? []
  // the picked model if this board has it, else the server's default
  const model = models.some(m => m.name === picked) ? picked : (data?.board.default_model ?? models[0]?.name ?? "")

  useEffect(() => {
    let stop = false
    const load = () => fetch(boardUrl(), { cache: "no-store" }).then(r => r.json()).then((d: BoardResponse) => { if (!stop) setData(d) }).catch(() => {})
    load()
    const t = setInterval(load, POLL_MS)
    return () => { stop = true; clearInterval(t) }
  }, [])

  const games: Game[] = useMemo(() => {
    if (!data) return []
    // show the selected model's chance and explanation
    const scored = data.board.games.map(g => ({
      ...g, teams: g.teams.map(t => ({
        ...t, players: t.players.map(pl => pl.models?.[model] ? { ...pl, ...pl.models[model] } : pl),
      })) as Game["teams"],
    }))
    const q = query.trim().toLowerCase()
    if (!q) return scored
    return scored.map(g => ({
      ...g, teams: g.teams.map(t => ({
        ...t, players: t.players.filter(pl => pl.name.toLowerCase().includes(q) || t.name.toLowerCase().includes(q)
          || t.code.toLowerCase() === q),
      })) as Game["teams"],
    })).filter(g => g.teams.some(t => t.players.length))
  }, [data, query, model])

  const stats = useMemo(() => {
    const all = (data?.board.games ?? []).flatMap(g => g.teams.flatMap(t => t.players))
    const live = all.filter(p => !p.upgraded)
    return {
      games: data?.board.games.length ?? 0, listed: all.length,
      q: live.filter(p => p.status === "Questionable").length,
      d: live.filter(p => p.status === "Doubtful").length,
    }
  }, [data])

  const date = data ? new Date(data.today + "T12:00:00").toLocaleDateString([], { weekday: "long", month: "long", day: "numeric", year: "numeric" }) : ""

  return (
    <TooltipProvider delayDuration={150}>
      <div className="flex min-h-dvh flex-col">
        {/* tabs */}
        <nav className="sticky top-0 z-20 border-b border-border bg-secondary/95 backdrop-blur">
          <div className="mx-auto flex max-w-6xl items-end gap-3 px-4 pt-2 sm:px-6">
            <Tabs value={view} onValueChange={setView}>
              <TabsList className="h-auto gap-1 rounded-none bg-transparent p-0">
                {["list", "schedule"].map(v => (
                  <TabsTrigger key={v} value={v}
                    className="h-8 rounded-b-none rounded-t-md border border-b-0 border-transparent px-4 font-mono text-xs capitalize text-muted-foreground shadow-none data-[state=active]:border-border data-[state=active]:bg-background data-[state=active]:text-foreground data-[state=active]:shadow-none">
                    {v}
                  </TabsTrigger>
                ))}
              </TabsList>
            </Tabs>
            <ReportStatus data={data} />
          </div>
        </nav>

        <main className="mx-auto w-full max-w-6xl flex-1 space-y-6 px-4 py-8 sm:px-6">
          {/* title */}
          <header className="space-y-2">
            <div className="text-xs text-accent">{date}</div>
            <h1 className="text-4xl font-bold tracking-tight text-foreground sm:text-5xl">Will He Play?</h1>
            <p className="max-w-2xl text-muted-foreground">
              The chance each player on today's NBA injury report plays. Hover <span className="text-foreground">?</span> for the model's reasoning.
            </p>
          </header>

          {/* status counts */}
          <section className="grid grid-cols-2 gap-3 sm:grid-cols-4" aria-label="Summary">
            <StatCard label="Games" value={stats.games} />
            <StatCard label="Players listed" value={stats.listed} className="text-accent" />
            <StatCard label="Questionable" value={stats.q} className="text-p-mid" />
            <StatCard label="Doubtful" value={stats.d} className="text-p-low" />
          </section>

          {/* search */}
          <div className="flex flex-wrap items-center gap-3">
            <label className="flex items-center gap-2 rounded-lg border border-border bg-card px-3 focus-within:border-ring min-w-0 flex-1 basis-56 sm:max-w-md">
              <Search className="size-4 shrink-0 text-muted-foreground" aria-hidden />
              <Input type="search" value={query} onChange={e => setQuery(e.target.value)} placeholder="Search player or team"
                aria-label="Search player or team"
                className="h-10 border-0 bg-transparent px-1 font-mono text-[13px] shadow-none placeholder:text-muted-foreground/60 focus-visible:ring-0 dark:bg-transparent" />
            </label>
            {models.length > 1 && <div className="ml-auto"><ModelPicker models={models} value={model} onChange={setPicked} /></div>}
          </div>

          {/* board */}
          {!data ? (
            <div className="space-y-3">{[0, 1, 2].map(i => <Skeleton key={i} className="h-36 rounded-lg bg-card" />)}</div>
          ) : !data.board.games.length ? (
            <Empty>{data.board.updated_et ? "No games today." : "Fetching today's schedule and injury reports…"}</Empty>
          ) : !games.length ? (
            <Empty>No matches for "{query}".</Empty>
          ) : view === "list" ? (
            <ListView games={games} />
          ) : (
            <div className="grid gap-4">{games.map(g => <GameCard key={g.game_id} game={g} />)}</div>
          )}
        </main>
      </div>
    </TooltipProvider>
  )
}

function Empty({ children }: { children: React.ReactNode }) {
  return <p className="rounded-lg border border-dashed border-border px-4 py-10 text-center text-muted-foreground">{children}</p>
}
